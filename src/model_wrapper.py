"""Model wrapper classes kept in an importable module for reliable joblib serialization."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.config import TARGET_COL
from src.features import FreightFeatureBuilder
from src.preprocessing import FreightPreprocessor, identify_extreme_target_outliers


@dataclass
class RatePerMileModelWrapper:
    """Wraps a regression estimator trained to predict rate-per-mile, outputting posted_rate."""

    estimator: Any
    preprocessor: FreightPreprocessor
    feature_builder: FreightFeatureBuilder
    min_rate: float = 1.0

    def fit(
        self, train_df: pd.DataFrame, filter_extreme_train_targets: bool = True
    ) -> "RatePerMileModelWrapper":
        """Fit preprocessor, feature builder, and estimator strictly on train_df."""
        clean_tr = self.preprocessor.fit_transform(train_df)
        if filter_extreme_train_targets:
            keep_mask = ~identify_extreme_target_outliers(clean_tr)
            clean_tr = clean_tr.loc[keep_mask].copy()

        X_tr = self.feature_builder.fit_transform(clean_tr)
        y_rpm = (clean_tr[TARGET_COL] / clean_tr["distance"].clip(lower=1.0)).to_numpy(dtype=float)
        self.estimator.fit(X_tr, y_rpm)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Transform df without refitting and return positive posted_rate predictions."""
        clean_df = self.preprocessor.transform(df)
        X = self.feature_builder.transform(clean_df)
        pred_rpm = np.asarray(self.estimator.predict(X), dtype=float)
        pred_rate = pred_rpm * clean_df["distance"].to_numpy(dtype=float)
        return np.clip(pred_rate, self.min_rate, None)


class EquipmentMedianRpmBaseline:
    """Simple baseline predicting equipment-level training median rate-per-mile * distance."""

    def __init__(self) -> None:
        self.equip_rpm_: dict[str, float] = {}
        self.global_rpm_: float = 2.15

    def fit(self, train_df: pd.DataFrame) -> "EquipmentMedianRpmBaseline":
        clean = FreightPreprocessor().fit_transform(train_df)
        rpm = clean[TARGET_COL] / clean["distance"].clip(lower=1.0)
        self.global_rpm_ = float(rpm.median())
        self.equip_rpm_ = rpm.groupby(clean["equipment"]).median().to_dict()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        equip = df["equipment"].astype(str).str.strip()
        rpm = equip.map(self.equip_rpm_).fillna(self.global_rpm_).to_numpy(dtype=float)
        dist = pd.to_numeric(df["distance"], errors="coerce").to_numpy(dtype=float)
        return np.clip(rpm * dist, 1.0, None)
