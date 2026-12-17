"""Chronological splitting, regression metrics, subgroup diagnostics, and evaluation plots."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


@dataclass(frozen=True)
class TemporalSplit:
    """Represents a chronological train/validation date split."""

    name: str
    train_end: str
    val_start: str
    val_end: str


EXPANDING_CV_SPLITS: list[TemporalSplit] = [
    TemporalSplit("cv_fold_1_jun", "2025-05-31", "2025-06-01", "2025-06-30"),
    TemporalSplit("cv_fold_2_jul", "2025-06-30", "2025-07-01", "2025-07-31"),
    TemporalSplit("cv_fold_3_aug", "2025-07-31", "2025-08-01", "2025-08-31"),
]

PRIMARY_HOLDOUT_SPLIT = TemporalSplit(
    name="holdout_sep_oct",
    train_end="2025-08-31",
    val_start="2025-09-01",
    val_end="2025-10-31",
)


def slice_by_split(df: pd.DataFrame, split: TemporalSplit) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Slice DataFrame chronologically into train and validation frames without leakage."""
    dt = pd.to_datetime(df["date"])
    train_mask = dt <= pd.Timestamp(split.train_end)
    val_mask = (dt >= pd.Timestamp(split.val_start)) & (dt <= pd.Timestamp(split.val_end))
    return df.loc[train_mask].copy(), df.loc[val_mask].copy()


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, zero_threshold: float = 1e-6
) -> dict[str, Any]:
    """Compute MAE, RMSE, guarded MAPE (%), and R-squared."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    nonzero_mask = np.abs(y_t) > zero_threshold
    near_zero_count = int((~nonzero_mask).sum())
    if nonzero_mask.any():
        mape = float(
            np.mean(np.abs((y_t[nonzero_mask] - y_p[nonzero_mask]) / y_t[nonzero_mask])) * 100.0
        )
    else:
        mape = 0.0

    return {
        "mae": round(float(mean_absolute_error(y_t, y_p)), 2),
        "rmse": round(float(root_mean_squared_error(y_t, y_p)), 2),
        "mape_pct": round(mape, 3),
        "r2": round(float(r2_score(y_t, y_p)), 4),
        "n_samples": int(len(y_t)),
        "near_zero_targets": near_zero_count,
    }


def compute_subgroup_metrics(
    val_df: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray
) -> pd.DataFrame:
    """Evaluate holdout performance across equipment types, distance bands, and months."""
    eval_df = val_df.copy()
    eval_df["y_true"] = np.asarray(y_true, dtype=float)
    eval_df["y_pred"] = np.asarray(y_pred, dtype=float)
    eval_df["equip_clean"] = eval_df["equipment"].astype(str).str.strip()
    eval_df["month"] = pd.to_datetime(eval_df["date"]).dt.to_period("M").astype(str)
    eval_df["distance_band"] = pd.cut(
        eval_df["distance"],
        bins=[0, 400, 1000, 1800, 10000],
        labels=["Short (<400 mi)", "Medium (400-1000 mi)", "Long (1000-1800 mi)", "Ultra-Long (>1800 mi)"],
    )

    rows = []
    for group_col in ["equip_clean", "distance_band", "month"]:
        for val_name, grp in eval_df.groupby(group_col, observed=False):
            if len(grp) == 0:
                continue
            m = compute_regression_metrics(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy())
            rows.append({"group_type": group_col, "group": str(val_name), **m})
    return pd.DataFrame(rows)


def generate_evaluation_plots(
    comparison_df: pd.DataFrame,
    holdout_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    best_model_name: str,
    subgroup_df: pd.DataFrame,
    feature_importance_df: pd.DataFrame | None,
    out_dir: Path,
) -> None:
    """Save model comparison, residual diagnostics, subgroup, and feature importance charts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Model Comparison Bar Chart
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), dpi=160)
    ordered = comparison_df.sort_values("mae")
    sns.barplot(data=ordered, x="mae", y="model", color="#064A56", ax=axes[0])
    axes[0].set_title("Holdout MAE ($) by Model (Lower is Better)")
    axes[0].set_xlabel("MAE ($)")
    axes[0].set_ylabel("")

    sns.barplot(data=ordered, x="rmse", y="model", color="#1B7F8E", ax=axes[1])
    axes[1].set_title("Holdout RMSE ($) by Model (Lower is Better)")
    axes[1].set_xlabel("RMSE ($)")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(out_dir / "model_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Residual Diagnostics for Best Model
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=160)

    # Predicted vs Actual (clipped axis view for clean readability, noting extreme points)
    axes[0].scatter(y_true, y_pred, alpha=0.2, s=10, color="#064A56")
    lim_max = float(np.percentile(y_true, 99.5)) * 1.15
    axes[0].plot([0, lim_max], [0, lim_max], "--", color="#D95F02", linewidth=1.5, label="Ideal y = x")
    axes[0].set_xlim(0, lim_max)
    axes[0].set_ylim(0, lim_max)
    axes[0].set_title(f"{best_model_name}: Actual vs Predicted")
    axes[0].set_xlabel("Actual posted_rate ($)")
    axes[0].set_ylabel("Predicted posted_rate ($)")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, alpha=0.2, s=10, color="#1B7F8E")
    axes[1].axhline(0, color="#D95F02", linestyle="--", linewidth=1.5)
    axes[1].set_ylim(-1500, 1500)
    axes[1].set_title("Residuals vs Predicted (Zoomed +/-$1,500)")
    axes[1].set_xlabel("Predicted posted_rate ($)")
    axes[1].set_ylabel("Residual (Actual - Predicted) ($)")

    clipped_res = np.clip(residuals, -1000, 1000)
    sns.histplot(clipped_res, bins=60, kde=True, color="#064A56", ax=axes[2])
    axes[2].axvline(0, color="#D95F02", linestyle="--", linewidth=1.5)
    axes[2].set_title("Residual Distribution (Clipped to +/-$1,000)")
    axes[2].set_xlabel("Residual ($)")
    fig.tight_layout()
    fig.savefig(out_dir / "residual_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Subgroup Performance
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    eq_sub = subgroup_df[subgroup_df["group_type"] == "equip_clean"]
    sns.barplot(data=eq_sub, x="group", y="mae", color="#064A56", ax=axes[0])
    axes[0].set_title(f"{best_model_name}: Holdout MAE by Equipment")
    axes[0].set_xlabel("Equipment")
    axes[0].set_ylabel("MAE ($)")

    dist_sub = subgroup_df[subgroup_df["group_type"] == "distance_band"]
    sns.barplot(data=dist_sub, x="group", y="mape_pct", color="#1B7F8E", ax=axes[1])
    axes[1].set_title(f"{best_model_name}: Holdout MAPE (%) by Distance Band")
    axes[1].set_xlabel("Distance Band")
    axes[1].set_ylabel("MAPE (%)")
    axes[1].tick_params(axis="x", rotation=18)
    fig.tight_layout()
    fig.savefig(out_dir / "subgroup_performance.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Feature Importance
    if feature_importance_df is not None and not feature_importance_df.empty:
        top_fi = feature_importance_df.sort_values("importance", ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(9.5, 5.5), dpi=160)
        sns.barplot(data=top_fi, x="importance", y="feature", color="#064A56", ax=ax)
        ax.set_title(f"{best_model_name}: Top 15 Feature Importances")
        ax.set_xlabel("Importance")
        ax.set_ylabel("")
        fig.tight_layout()
        fig.savefig(out_dir / "feature_importance.png", bbox_inches="tight")
        plt.close(fig)
