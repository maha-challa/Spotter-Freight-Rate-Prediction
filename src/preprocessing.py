"""Reusable, leakage-free data cleaning and imputation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from src.config import DATE_COL, TARGET_COL


def clean_base_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, row-wise cleaning without fitting on any statistics.

    - Strips leading/trailing whitespace from categorical text columns.
    - Parses the date column to pandas datetime (`date_dt`).
    - Flags and corrects sign-flipped negative weights (`abs(weight)`).
    """
    out = df.copy()
    for col in ("pickup", "delivery", "equipment"):
        if col in out.columns:
            out[col] = out[col].astype(str).str.strip()

    out["date_dt"] = pd.to_datetime(out[DATE_COL], errors="raise")

    weight_num = pd.to_numeric(out["weight"], errors="coerce")
    out["weight_was_negative"] = (weight_num < 0).fillna(False).astype(int)
    out["weight_missing"] = weight_num.isna().astype(int)
    out["weight_clean"] = weight_num.abs()

    out["distance"] = pd.to_numeric(out["distance"], errors="raise").astype(float)

    if "market_index" in out.columns:
        mi_num = pd.to_numeric(out["market_index"], errors="coerce")
        out["market_index_missing"] = mi_num.isna().astype(int)
        out["market_index_clean"] = mi_num
    return out


def identify_extreme_target_outliers(
    df: pd.DataFrame,
    low_rpm: float = 0.8,
    high_rpm: float = 5.0,
) -> pd.Series:
    """Return boolean mask of training rows with suspected extreme rate-per-mile anomalies.

    In `train_test.csv` (48,000 rows), this identifies 583 rows (266 below $0.80/mi and
    317 above $5.00/mi), leaving 47,417 eligible training rows. Intended strictly for
    training-fold robustness filtering; never apply to validation or holdout evaluation sets.
    """
    rpm = df[TARGET_COL] / df["distance"].clip(lower=1.0)
    return (rpm < low_rpm) | (rpm > high_rpm)


@dataclass
class FreightPreprocessor:
    """Stateful preprocessor fitted strictly on training data to prevent leakage."""

    equipment_weight_medians: dict[str, float] = field(default_factory=dict)
    global_weight_median: float = 31_000.0
    global_market_index_median: float = 1.0

    def fit(self, train_df: pd.DataFrame) -> "FreightPreprocessor":
        """Learn imputation statistics solely from the training split."""
        cleaned = clean_base_dataframe(train_df)
        valid_w = cleaned["weight_clean"].dropna()
        if len(valid_w) > 0:
            self.global_weight_median = float(valid_w.median())

        self.equipment_weight_medians = {}
        for equip, grp in cleaned.groupby("equipment"):
            w = grp["weight_clean"].dropna()
            self.equipment_weight_medians[str(equip)] = (
                float(w.median()) if len(w) > 0 else self.global_weight_median
            )

        if "market_index_clean" in cleaned.columns:
            valid_mi = cleaned["market_index_clean"].dropna()
            if len(valid_mi) > 0:
                self.global_market_index_median = float(valid_mi.median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and impute missing values using fitted training statistics and same-day exogenous peers."""
        out = clean_base_dataframe(df)

        # Impute missing weight by equipment-level training median, then global training median
        equip_fill = out["equipment"].map(self.equipment_weight_medians).fillna(
            self.global_weight_median
        )
        out["weight_clean"] = out["weight_clean"].fillna(equip_fill)

        # Impute missing market_index using same-date median of the exogenous daily market_index
        # (never target-derived), falling back to the training global median if an entire date is missing.
        # Assumption: batch inference provides multiple loads per date (e.g. validation.csv ~197 loads/day).
        # For single-row real-time inference without same-date peers, this falls back to training median
        # unless supplied by an external daily market-index lookup.
        if "market_index_clean" in out.columns:
            same_day_median = out.groupby("date_dt")["market_index_clean"].transform("median")
            out["market_index_clean"] = (
                out["market_index_clean"]
                .fillna(same_day_median)
                .fillna(self.global_market_index_median)
            )
        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on training data and return transformed training DataFrame."""
        return self.fit(train_df).transform(train_df)
