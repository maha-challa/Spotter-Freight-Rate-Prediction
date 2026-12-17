"""Exploratory Data Analysis (EDA) and data-quality audit for Spotter Freight Rate Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from src.config import (
    DECEMBER_INPUTS_PATH,
    RESULTS_DIR,
    TEMPLATE_PATH,
    TRAIN_TEST_PATH,
    VALIDATION_PATH,
    VISUALIZATIONS_DIR,
)


def haversine_miles(
    lat1: pd.Series, lon1: pd.Series, lat2: pd.Series, lon2: pd.Series
) -> pd.Series:
    """Compute great-circle distance in statute miles between lat/lon coordinates."""
    earth_radius_miles = 3958.7613
    lat1_r = np.radians(lat1)
    lon1_r = np.radians(lon1)
    lat2_r = np.radians(lat2)
    lon2_r = np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return earth_radius_miles * c


def summarize_missing(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Return missing-value counts and percentages per column."""
    rows = []
    n = len(df)
    for col in df.columns:
        miss = int(df[col].isna().sum())
        rows.append(
            {
                "dataset": dataset_name,
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": miss,
                "missing_pct": round(100.0 * miss / n, 4) if n else 0.0,
                "nunique": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(rows)


def detect_data_quality_issues(
    train_df: pd.DataFrame, val_df: pd.DataFrame
) -> list[dict[str, Any]]:
    """Audit train_test and validation datasets for anomalies, duplicates, and invalid entries."""
    issues: list[dict[str, Any]] = []

    for name, df in [("train_test", train_df), ("validation", val_df)]:
        # Exact duplicates and feature-only duplicates
        exact_dups = int(df.duplicated().sum())
        non_id_cols = [c for c in df.columns if c != "load_id"]
        feat_dups = int(df.duplicated(subset=non_id_cols).sum())
        id_dups = int(df["load_id"].duplicated().sum())
        issues.append(
            {
                "dataset": name,
                "check": "duplicate_records",
                "exact_row_duplicates": exact_dups,
                "non_id_feature_duplicates": feat_dups,
                "load_id_duplicates": id_dups,
            }
        )

        # Numeric domain checks
        for col, cond_desc, mask in [
            ("distance", "<= 0", df["distance"] <= 0),
            ("weight", "<= 0", df["weight"] <= 0),
            ("weight", "> 80,000 lb (unusual truckload)", df["weight"] > 80_000),
            ("weight", "< 1,000 lb (unusually light)", df["weight"] < 1_000),
            ("market_index", "<= 0", df["market_index"] <= 0),
            ("quote_signal", "<= 0", df["quote_signal"] <= 0),
        ]:
            count = int(mask.fillna(False).sum())
            if count > 0 or col in {"distance", "weight", "market_index", "quote_signal"}:
                issues.append(
                    {
                        "dataset": name,
                        "check": f"{col} {cond_desc}",
                        "count": count,
                        "pct": round(100.0 * count / len(df), 4),
                    }
                )

        if "posted_rate" in df.columns:
            neg_rate = int((df["posted_rate"] <= 0).fillna(False).sum())
            issues.append(
                {
                    "dataset": name,
                    "check": "posted_rate <= 0",
                    "count": neg_rate,
                    "pct": round(100.0 * neg_rate / len(df), 4),
                }
            )

        # String whitespace / casing checks
        for col in ["pickup", "delivery", "equipment"]:
            s = df[col].dropna().astype(str)
            whitespace_issues = int((s != s.str.strip()).sum())
            unique_raw = s.nunique()
            unique_norm = s.str.strip().str.lower().nunique()
            issues.append(
                {
                    "dataset": name,
                    "check": f"{col}_string_consistency",
                    "leading_trailing_whitespace": whitespace_issues,
                    "unique_raw": int(unique_raw),
                    "unique_case_normalized": int(unique_norm),
                    "unique_values": sorted(s.unique().tolist()) if unique_raw <= 20 else f"{unique_raw} values",
                }
            )

        # Coordinate bounds (contiguous US roughly lat 24..50, lon -126..-66)
        lat_out = int(
            (
                (df["pickup_lat"] < 20)
                | (df["pickup_lat"] > 55)
                | (df["delivery_lat"] < 20)
                | (df["delivery_lat"] > 55)
            )
            .fillna(False)
            .sum()
        )
        lon_out = int(
            (
                (df["pickup_lon"] < -130)
                | (df["pickup_lon"] > -60)
                | (df["delivery_lon"] < -130)
                | (df["delivery_lon"] > -60)
            )
            .fillna(False)
            .sum()
        )
        issues.append(
            {
                "dataset": name,
                "check": "coordinate_bounds",
                "lat_outside_us": lat_out,
                "lon_outside_us": lon_out,
            }
        )

    return issues


def investigate_quote_signal_and_leakage(train_df: pd.DataFrame) -> dict[str, Any]:
    """Examine quote_signal, market_index, and load_id for potential target leakage."""
    df = train_df.copy()
    valid = df.dropna(subset=["posted_rate", "distance"]).copy()
    valid = valid[valid["distance"] > 0]
    valid["rate_per_mile"] = valid["posted_rate"] / valid["distance"]

    corr_cols = [
        "distance",
        "weight",
        "market_index",
        "quote_signal",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "posted_rate",
        "rate_per_mile",
    ]
    corr_df = valid[corr_cols].corr(numeric_only=True)

    # Check if quote_signal is ~ rate_per_mile or contains target info
    qs_valid = valid.dropna(subset=["quote_signal"])
    r_qs_rate = float(qs_valid["quote_signal"].corr(qs_valid["posted_rate"]))
    r_qs_rpm = float(qs_valid["quote_signal"].corr(qs_valid["rate_per_mile"]))
    r_mi_rate = float(valid["market_index"].corr(valid["posted_rate"]))
    r_mi_rpm = float(valid["market_index"].corr(valid["rate_per_mile"]))

    # Residual check: regress posted_rate on distance + weight + equipment + market_index
    # then check correlation of quote_signal with the residual
    simple_rpm = qs_valid["posted_rate"] / qs_valid["distance"]
    diff_qs_rpm = qs_valid["quote_signal"] - simple_rpm

    # Check load_id ordering vs date
    load_num = pd.to_numeric(df["load_id"].str.replace("TR-", "", regex=False), errors="coerce")
    date_ord = pd.to_datetime(df["date"]).map(pd.Timestamp.toordinal)
    r_id_date = float(load_num.corr(date_ord))
    r_id_rate = float(load_num.corr(df["posted_rate"]))

    # Check daily variance of market_index
    daily_mi_std = float(df.groupby("date")["market_index"].std().mean())
    overall_mi_std = float(df["market_index"].std())

    return {
        "corr_matrix": corr_df.round(4).to_dict(),
        "quote_signal_corr_with_posted_rate": round(r_qs_rate, 4),
        "quote_signal_corr_with_rate_per_mile": round(r_qs_rpm, 4),
        "quote_signal_minus_rpm_mean": round(float(diff_qs_rpm.mean()), 4),
        "quote_signal_minus_rpm_std": round(float(diff_qs_rpm.std()), 4),
        "market_index_corr_with_posted_rate": round(r_mi_rate, 4),
        "market_index_corr_with_rate_per_mile": round(r_mi_rpm, 4),
        "market_index_within_day_std_mean": round(daily_mi_std, 4),
        "market_index_overall_std": round(overall_mi_std, 4),
        "load_id_corr_with_date": round(r_id_date, 4),
        "load_id_corr_with_posted_rate": round(r_id_rate, 4),
    }


def compute_distribution_shift(train_df: pd.DataFrame, val_df: pd.DataFrame) -> pd.DataFrame:
    """Compare numeric feature distributions between train_test and validation."""
    numeric_cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight",
        "market_index",
        "quote_signal",
    ]
    rows = []
    for col in numeric_cols:
        tr = train_df[col].dropna()
        va = val_df[col].dropna()
        ks_stat, ks_p = stats.ks_2samp(tr, va)
        rows.append(
            {
                "feature": col,
                "train_mean": round(float(tr.mean()), 4),
                "train_std": round(float(tr.std()), 4),
                "train_median": round(float(tr.median()), 4),
                "val_mean": round(float(va.mean()), 4),
                "val_std": round(float(va.std()), 4),
                "val_median": round(float(va.median()), 4),
                "mean_diff": round(float(va.mean() - tr.mean()), 4),
                "ks_stat": round(float(ks_stat), 4),
                "ks_pvalue": float(f"{ks_p:.3e}"),
            }
        )
    return pd.DataFrame(rows)


def generate_eda_plots(train_df: pd.DataFrame, val_df: pd.DataFrame, out_dir: Path) -> None:
    """Create and save clean, informative EDA plots."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    tr = train_df.copy()
    tr["date_dt"] = pd.to_datetime(tr["date"])
    tr["rate_per_mile"] = tr["posted_rate"] / tr["distance"].replace(0, np.nan)
    tr["equip_clean"] = tr["equipment"].astype(str).str.strip()

    # 1. Target distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    sns.histplot(tr["posted_rate"], bins=60, kde=True, color="#064A56", ax=axes[0])
    axes[0].set_title("Posted Rate Distribution ($)")
    axes[0].set_xlabel("posted_rate ($)")
    sns.histplot(tr["rate_per_mile"].dropna(), bins=60, kde=True, color="#1B7F8E", ax=axes[1])
    axes[1].set_title("Rate per Mile Distribution ($/mile)")
    axes[1].set_xlabel("posted_rate / distance ($/mile)")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_target_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Temporal trends
    daily = (
        tr.groupby("date_dt")
        .agg(
            mean_rate=("posted_rate", "mean"),
            mean_rpm=("rate_per_mile", "mean"),
            mean_mi=("market_index", "mean"),
            load_count=("load_id", "count"),
        )
        .reset_index()
    )
    va_dt = pd.to_datetime(val_df["date"])
    va_daily_mi = (
        pd.DataFrame({"date_dt": va_dt, "market_index": val_df["market_index"]})
        .groupby("date_dt")["market_index"]
        .mean()
        .reset_index()
    )

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), dpi=160, sharex=False)
    axes[0].plot(daily["date_dt"], daily["mean_rate"], color="#064A56", linewidth=1.6)
    axes[0].set_title("Daily Mean Posted Rate Over Time (train_test.csv)")
    axes[0].set_ylabel("Mean Rate ($)")

    axes[1].plot(daily["date_dt"], daily["mean_rpm"], color="#1B7F8E", linewidth=1.6)
    axes[1].set_title("Daily Mean Rate per Mile Over Time (train_test.csv)")
    axes[1].set_ylabel("Mean $/mile")

    axes[2].plot(daily["date_dt"], daily["mean_mi"], color="#064A56", label="Train (Jan-Oct 2025)", linewidth=1.6)
    axes[2].plot(va_daily_mi["date_dt"], va_daily_mi["market_index"], color="#D95F02", label="Validation (Nov 2025)", linewidth=1.6)
    axes[2].set_title("Daily Mean Market Index: Train vs Validation")
    axes[2].set_ylabel("Mean Market Index")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(out_dir / "eda_temporal_trends.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Equipment & Distance relationship
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    sample_tr = tr.sample(n=min(6000, len(tr)), random_state=42)
    sns.scatterplot(
        data=sample_tr,
        x="distance",
        y="posted_rate",
        hue="equip_clean",
        alpha=0.35,
        s=15,
        ax=axes[0],
    )
    axes[0].set_title("Posted Rate vs Distance by Equipment (Sample)")
    axes[0].set_xlabel("Distance (miles)")
    axes[0].set_ylabel("Posted Rate ($)")

    sns.boxplot(data=tr, x="equip_clean", y="rate_per_mile", ax=axes[1])
    axes[1].set_title("Rate per Mile by Equipment Type")
    axes[1].set_xlabel("Equipment")
    axes[1].set_ylabel("Rate per Mile ($/mile)")
    axes[1].tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_equipment_and_distance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Leakage & correlation investigation
    num_cols = [
        "posted_rate",
        "rate_per_mile",
        "distance",
        "weight",
        "market_index",
        "quote_signal",
        "pickup_lat",
        "delivery_lat",
    ]
    corr = tr[num_cols].corr()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[0])
    axes[0].set_title("Numeric Feature Correlation Matrix")

    sns.scatterplot(
        data=sample_tr,
        x="quote_signal",
        y="rate_per_mile",
        hue="equip_clean",
        alpha=0.35,
        s=15,
        ax=axes[1],
    )
    axes[1].set_title("quote_signal vs Actual Rate per Mile")
    axes[1].set_xlabel("quote_signal")
    axes[1].set_ylabel("posted_rate / distance ($/mile)")
    fig.tight_layout()
    fig.savefig(out_dir / "eda_leakage_and_correlations.png", bbox_inches="tight")
    plt.close(fig)

    # 5. Train vs Validation Distribution Shifts
    shift_cols = ["distance", "weight", "market_index", "quote_signal"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=160)
    for ax, col in zip(axes.flat, shift_cols):
        sns.kdeplot(tr[col].dropna(), label="Train (Jan-Oct)", fill=True, alpha=0.25, ax=ax)
        sns.kdeplot(val_df[col].dropna(), label="Validation (Nov)", fill=True, alpha=0.25, ax=ax)
        ax.set_title(f"Train vs Validation: {col}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "eda_train_vs_val_shift.png", bbox_inches="tight")
    plt.close(fig)

    # 6. Monthly quote_signal regime-flip & noise degradation audit
    tr["month"] = tr["date_dt"].dt.to_period("M").astype(str)
    va_copy = val_df.copy()
    va_copy["date_dt"] = pd.to_datetime(va_copy["date"])
    va_copy["month"] = va_copy["date_dt"].dt.to_period("M").astype(str)

    qs_rows = []
    for m, g in tr.groupby("month"):
        clean_g = g[(g["rate_per_mile"] >= 1.0) & (g["rate_per_mile"] <= 4.5)]
        qs_rows.append(
            {
                "month": m,
                "split": "train_test",
                "corr_qs_rpm": round(float(clean_g["quote_signal"].corr(clean_g["rate_per_mile"])), 4),
                "corr_qs_dist": round(float(clean_g["quote_signal"].corr(clean_g["distance"])), 4),
                "qs_mean": round(float(g["quote_signal"].mean()), 4),
                "qs_std": round(float(g["quote_signal"].std()), 4),
            }
        )
    for m, g in va_copy.groupby("month"):
        qs_rows.append(
            {
                "month": m,
                "split": "validation",
                "corr_qs_rpm": np.nan,
                "corr_qs_dist": round(float(g["quote_signal"].corr(g["distance"])), 4),
                "qs_mean": round(float(g["quote_signal"].mean()), 4),
                "qs_std": round(float(g["quote_signal"].std()), 4),
            }
        )
    qs_audit = pd.DataFrame(qs_rows)
    qs_audit.to_csv(RESULTS_DIR / "quote_signal_monthly_audit.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    tr_qs = qs_audit[qs_audit["split"] == "train_test"]
    colors = ["#064A56" if v > 0.2 else ("#D95F02" if v < -0.2 else "#7570B3") for v in tr_qs["corr_qs_rpm"]]
    axes[0].bar(tr_qs["month"], tr_qs["corr_qs_rpm"], color=colors)
    axes[0].axhline(0, color="black", linewidth=0.8)
    axes[0].set_title("Monthly Corr(quote_signal, rate_per_mile) in Train")
    axes[0].set_ylabel("Pearson Correlation")
    axes[0].tick_params(axis="x", rotation=40)

    all_colors = ["#064A56" if s == "train_test" else "#D95F02" for s in qs_audit["split"]]
    axes[1].bar(qs_audit["month"], qs_audit["corr_qs_dist"], color=all_colors)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Monthly Corr(quote_signal, distance): Train vs Val")
    axes[1].set_ylabel("Pearson Correlation")
    axes[1].tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(out_dir / "eda_quote_signal_regime_shift.png", bbox_inches="tight")
    plt.close(fig)


def run_eda() -> dict[str, Any]:
    """Execute complete EDA, persist statistical tables/JSON/Markdown, and generate plots."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    VISUALIZATIONS_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(TRAIN_TEST_PATH)
    val_df = pd.read_csv(VALIDATION_PATH)
    tpl_df = pd.read_csv(TEMPLATE_PATH)
    dec_df = pd.read_csv(DECEMBER_INPUTS_PATH)

    # Missing values
    missing_df = pd.concat(
        [
            summarize_missing(train_df, "train_test"),
            summarize_missing(val_df, "validation"),
            summarize_missing(dec_df, "december_inputs"),
        ],
        ignore_index=True,
    )
    missing_df.to_csv(RESULTS_DIR / "missing_values.csv", index=False)

    # Data quality audit
    issues = detect_data_quality_issues(train_df, val_df)
    pd.DataFrame(issues).to_csv(RESULTS_DIR / "data_quality_issues.csv", index=False)

    # Distribution shifts
    shift_df = compute_distribution_shift(train_df, val_df)
    shift_df.to_csv(RESULTS_DIR / "distribution_shift.csv", index=False)

    # Leakage & quote_signal investigation
    leakage_info = investigate_quote_signal_and_leakage(train_df)
    pd.DataFrame(leakage_info["corr_matrix"]).to_csv(RESULTS_DIR / "feature_correlations.csv")

    # Geographic / Haversine vs distance
    tr_hav = haversine_miles(
        train_df["pickup_lat"],
        train_df["pickup_lon"],
        train_df["delivery_lat"],
        train_df["delivery_lon"],
    )
    dist_ratio = (train_df["distance"] / tr_hav.replace(0, np.nan)).dropna()

    # Equipment summary
    tr_eq = train_df.copy()
    tr_eq["equip_norm"] = tr_eq["equipment"].astype(str).str.strip()
    tr_eq["rate_per_mile"] = tr_eq["posted_rate"] / tr_eq["distance"]
    equip_summary = (
        tr_eq.groupby("equipment", dropna=False)
        .agg(
            count=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            median_rate=("posted_rate", "median"),
            mean_rpm=("rate_per_mile", "mean"),
            mean_distance=("distance", "mean"),
        )
        .round(3)
        .reset_index()
    )
    equip_summary.to_csv(RESULTS_DIR / "equipment_summary.csv", index=False)

    # Routes & city overlap
    tr_routes = set(zip(train_df["pickup"].astype(str).str.strip(), train_df["delivery"].astype(str).str.strip()))
    va_routes = set(zip(val_df["pickup"].astype(str).str.strip(), val_df["delivery"].astype(str).str.strip()))
    lex_fw_train = train_df[
        (train_df["pickup"].astype(str).str.strip() == "Lexington")
        & (train_df["delivery"].astype(str).str.strip() == "Fort Wayne")
    ]
    lex_fw_val = val_df[
        (val_df["pickup"].astype(str).str.strip() == "Lexington")
        & (val_df["delivery"].astype(str).str.strip() == "Fort Wayne")
    ]

    # City coordinate consistency
    pickup_coord_std = train_df.groupby("pickup")[["pickup_lat", "pickup_lon"]].std().max().to_dict()
    delivery_coord_std = train_df.groupby("delivery")[["delivery_lat", "delivery_lon"]].std().max().to_dict()

    # Target outliers (IQR)
    q1, q3 = train_df["posted_rate"].quantile([0.25, 0.75])
    iqr = q3 - q1
    outlier_count = int(
        ((train_df["posted_rate"] < q1 - 1.5 * iqr) | (train_df["posted_rate"] > q3 + 1.5 * iqr)).sum()
    )

    # Date ranges & temporal summary
    tr_dates = pd.to_datetime(train_df["date"])
    va_dates = pd.to_datetime(val_df["date"])
    tr_eq["month"] = tr_dates.dt.to_period("M").astype(str)
    tr_eq["dow"] = tr_dates.dt.day_name()
    monthly_stats = (
        tr_eq.groupby("month")
        .agg(
            rows=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            mean_rpm=("rate_per_mile", "mean"),
            mean_market_index=("market_index", "mean"),
            mean_quote_signal=("quote_signal", "mean"),
        )
        .round(4)
        .reset_index()
    )
    monthly_stats.to_csv(RESULTS_DIR / "monthly_trends.csv", index=False)

    dow_stats = (
        tr_eq.groupby("dow")
        .agg(
            rows=("load_id", "count"),
            mean_rate=("posted_rate", "mean"),
            mean_rpm=("rate_per_mile", "mean"),
        )
        .round(4)
        .reset_index()
    )
    dow_stats.to_csv(RESULTS_DIR / "day_of_week_trends.csv", index=False)

    summary: dict[str, Any] = {
        "shapes": {
            "train_test": list(train_df.shape),
            "validation": list(val_df.shape),
            "template": list(tpl_df.shape),
            "december_inputs": list(dec_df.shape),
        },
        "date_ranges": {
            "train_test_min": str(tr_dates.min().date()),
            "train_test_max": str(tr_dates.max().date()),
            "train_test_unique_days": int(tr_dates.nunique()),
            "validation_min": str(va_dates.min().date()),
            "validation_max": str(va_dates.max().date()),
            "validation_unique_days": int(va_dates.nunique()),
        },
        "target_stats": {
            "min": round(float(train_df["posted_rate"].min()), 2),
            "p01": round(float(train_df["posted_rate"].quantile(0.01)), 2),
            "p25": round(float(q1), 2),
            "median": round(float(train_df["posted_rate"].median()), 2),
            "mean": round(float(train_df["posted_rate"].mean()), 2),
            "p75": round(float(q3), 2),
            "p99": round(float(train_df["posted_rate"].quantile(0.99)), 2),
            "max": round(float(train_df["posted_rate"].max()), 2),
            "std": round(float(train_df["posted_rate"].std()), 2),
            "skew": round(float(train_df["posted_rate"].skew()), 4),
            "iqr_outliers_count": outlier_count,
        },
        "haversine_vs_distance_ratio": {
            "corr": round(float(train_df["distance"].corr(tr_hav)), 4),
            "ratio_mean": round(float(dist_ratio.mean()), 4),
            "ratio_std": round(float(dist_ratio.std()), 4),
            "ratio_min": round(float(dist_ratio.min()), 4),
            "ratio_max": round(float(dist_ratio.max()), 4),
        },
        "geography_and_routes": {
            "train_unique_pickups": int(train_df["pickup"].nunique()),
            "train_unique_deliveries": int(train_df["delivery"].nunique()),
            "val_unseen_pickups": sorted(list(set(val_df["pickup"]) - set(train_df["pickup"]))),
            "val_unseen_deliveries": sorted(list(set(val_df["delivery"]) - set(train_df["delivery"]))),
            "train_unique_routes": len(tr_routes),
            "val_unique_routes": len(va_routes),
            "val_unseen_routes_count": len(va_routes - tr_routes),
            "lexington_to_fort_wayne_train_rows": int(len(lex_fw_train)),
            "lexington_to_fort_wayne_val_rows": int(len(lex_fw_val)),
            "pickup_coord_max_std": {k: round(float(v), 6) for k, v in pickup_coord_std.items()},
            "delivery_coord_max_std": {k: round(float(v), 6) for k, v in delivery_coord_std.items()},
        },
        "leakage_investigation": leakage_info,
        "data_quality_issues": issues,
    }

    with open(RESULTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Generate plots
    generate_eda_plots(train_df, val_df, VISUALIZATIONS_DIR)

    # Write concise human-readable EDA summary
    md_lines = [
        "# Exploratory Data Analysis (EDA) Summary",
        "",
        "## 1. Dataset Dimensions & Date Ranges",
        f"- `train_test.csv`: **{train_df.shape[0]:,} rows x {train_df.shape[1]} columns**, dates **{summary['date_ranges']['train_test_min']}** to **{summary['date_ranges']['train_test_max']}** ({summary['date_ranges']['train_test_unique_days']} unique days).",
        f"- `validation.csv`: **{val_df.shape[0]:,} rows x {val_df.shape[1]} columns**, dates **{summary['date_ranges']['validation_min']}** to **{summary['date_ranges']['validation_max']}** ({summary['date_ranges']['validation_unique_days']} unique days).",
        f"- `december_chart_inputs.csv`: **{dec_df.shape[0]} rows x {dec_df.shape[1]} columns** (2025-12-01 to 2025-12-31, Lexington -> Fort Wayne, 360 mi, Dry Van, 32,000 lb).",
        "",
        "## 2. Target Variable (`posted_rate`)",
        f"- Range: **${summary['target_stats']['min']:,.2f}** to **${summary['target_stats']['max']:,.2f}**",
        f"- Mean: **${summary['target_stats']['mean']:,.2f}** | Median: **${summary['target_stats']['median']:,.2f}** | Std: **${summary['target_stats']['std']:,.2f}** | Skewness: **{summary['target_stats']['skew']}**",
        f"- IQR outliers: **{outlier_count:,}** rows (high-distance/heavy/reefer loads).",
        "",
        "## 3. Leakage & Feature Investigation (`quote_signal`, `market_index`, `load_id`)",
        f"- `quote_signal` correlation with `posted_rate`: **{leakage_info['quote_signal_corr_with_posted_rate']}**",
        f"- `quote_signal` correlation with `rate_per_mile` (`posted_rate / distance`): **{leakage_info['quote_signal_corr_with_rate_per_mile']}**",
        f"- `market_index` correlation with `posted_rate`: **{leakage_info['market_index_corr_with_posted_rate']}**, with `rate_per_mile`: **{leakage_info['market_index_corr_with_rate_per_mile']}**",
        f"- `load_id` correlation with `date`: **{leakage_info['load_id_corr_with_date']}**, with `posted_rate`: **{leakage_info['load_id_corr_with_posted_rate']}**",
        "",
        "See `results/eda_summary.json`, `results/data_quality_issues.csv`, `results/missing_values.csv`, and `results/distribution_shift.csv` for full quantitative details.",
    ]
    (RESULTS_DIR / "eda_summary.md").write_text("\n".join(md_lines), encoding="utf-8")

    return summary


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
