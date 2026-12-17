"""Feature engineering module with strict leakage prevention and full/reduced feature modes."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.config import RANDOM_SEED, TARGET_COL


EQUIPMENT_CATEGORIES: list[str] = ["Dry Van", "Flatbed", "Reefer"]


def compute_haversine_miles(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> np.ndarray:
    """Great-circle distance in statute miles."""
    r = 3958.7613
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return r * 2.0 * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def compute_bearing_sin_cos(
    lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Sine and cosine of initial bearing between pickup and delivery coordinates."""
    lat1_r, lon1_r = np.radians(lat1), np.radians(lon1)
    lat2_r, lon2_r = np.radians(lat2), np.radians(lon2)
    dlon = lon2_r - lon1_r
    x = np.sin(dlon) * np.cos(lat2_r)
    y = np.cos(lat1_r) * np.sin(lat2_r) - np.sin(lat1_r) * np.cos(lat2_r) * np.cos(dlon)
    bearing = np.arctan2(x, y)
    return np.sin(bearing), np.cos(bearing)


@dataclass
class SmoothedRatePerMileEncoder:
    """Out-of-fold & Bayesian-smoothed target encoder for pickup, delivery, and route.

    Encodes residual rate-per-mile relative to the equipment-level mean rate-per-mile
    learned strictly on training rows, so equipment effects are not double-counted
    and unseen cities/routes smoothly fall back to 0.0.
    """

    city_smoothing: float = 30.0
    route_smoothing: float = 20.0
    n_oof_splits: int = 5
    equip_means_: dict[str, float] = field(default_factory=dict)
    global_rpm_: float = 2.18
    pickup_enc_: dict[str, float] = field(default_factory=dict)
    delivery_enc_: dict[str, float] = field(default_factory=dict)
    route_enc_: dict[str, float] = field(default_factory=dict)

    @staticmethod
    def _smoothed_map(
        keys: pd.Series, residuals: pd.Series, smoothing: float
    ) -> dict[str, float]:
        stats_df = pd.DataFrame({"k": keys, "r": residuals}).groupby("k")["r"].agg(["count", "sum"])
        # Prior mean of residual is 0.0
        smoothed = stats_df["sum"] / (stats_df["count"] + smoothing)
        return smoothed.to_dict()

    def _fit_maps(self, df: pd.DataFrame) -> tuple[dict[str, float], float, dict[str, float], dict[str, float], dict[str, float]]:
        rpm = df[TARGET_COL] / df["distance"].clip(lower=1.0)
        global_rpm = float(rpm.mean())
        equip_means = rpm.groupby(df["equipment"]).mean().to_dict()
        base_rpm = df["equipment"].map(equip_means).fillna(global_rpm)
        residual = rpm - base_rpm
        route = df["pickup"] + " -> " + df["delivery"]
        p_map = self._smoothed_map(df["pickup"], residual, self.city_smoothing)
        d_map = self._smoothed_map(df["delivery"], residual, self.city_smoothing)
        r_map = self._smoothed_map(route, residual, self.route_smoothing)
        return equip_means, global_rpm, p_map, d_map, r_map

    def fit(self, train_df: pd.DataFrame) -> "SmoothedRatePerMileEncoder":
        """Fit encodings on the full training DataFrame (for validation/test transform)."""
        (
            self.equip_means_,
            self.global_rpm_,
            self.pickup_enc_,
            self.delivery_enc_,
            self.route_enc_,
        ) = self._fit_maps(train_df)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform any split using training-learned encodings (unseen -> 0.0)."""
        route = df["pickup"] + " -> " + df["delivery"]
        return pd.DataFrame(
            {
                "pickup_rpm_enc": df["pickup"].map(self.pickup_enc_).fillna(0.0).astype(float),
                "delivery_rpm_enc": df["delivery"].map(self.delivery_enc_).fillna(0.0).astype(float),
                "route_rpm_enc": route.map(self.route_enc_).fillna(0.0).astype(float),
            },
            index=df.index,
        )

    def fit_transform_oof(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit on train_df and return leak-free out-of-fold encodings for train_df rows."""
        self.fit(train_df)
        oof = pd.DataFrame(
            0.0,
            index=train_df.index,
            columns=["pickup_rpm_enc", "delivery_rpm_enc", "route_rpm_enc"],
        )
        kf = KFold(n_splits=self.n_oof_splits, shuffle=True, random_state=RANDOM_SEED)
        for tr_idx, hold_idx in kf.split(train_df):
            tr_sub = train_df.iloc[tr_idx]
            ho_sub = train_df.iloc[hold_idx]
            _, _, p_map, d_map, r_map = self._fit_maps(tr_sub)
            route_ho = ho_sub["pickup"] + " -> " + ho_sub["delivery"]
            oof.iloc[hold_idx, 0] = ho_sub["pickup"].map(p_map).fillna(0.0).to_numpy()
            oof.iloc[hold_idx, 1] = ho_sub["delivery"].map(d_map).fillna(0.0).to_numpy()
            oof.iloc[hold_idx, 2] = route_ho.map(r_map).fillna(0.0).to_numpy()
        return oof


@dataclass
class FreightFeatureBuilder:
    """Build deterministic features with optional full (market + geo) or reduced (December) mode.

    Explicitly excludes `load_id` and `quote_signal` to prevent target leakage and
    regime-collapse on November/December 2025.
    """

    mode: str = "full"  # "full" or "reduced"
    include_cyclical_year: bool = True
    include_target_enc: bool = True
    city_encoder: SmoothedRatePerMileEncoder = field(default_factory=SmoothedRatePerMileEncoder)
    feature_names_: list[str] = field(default_factory=list)

    def _build_deterministic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        dt = df["date_dt"]
        dow = dt.dt.dayofweek.astype(float)
        dom = dt.dt.day.astype(float)
        doy = dt.dt.dayofyear.astype(float)

        feats: dict[str, np.ndarray | pd.Series] = {
            "distance": df["distance"].to_numpy(dtype=float),
            "log_distance": np.log1p(df["distance"].to_numpy(dtype=float)),
            "sqrt_distance": np.sqrt(np.clip(df["distance"].to_numpy(dtype=float), 0.0, None)),
            "inv_distance": 1.0 / np.clip(df["distance"].to_numpy(dtype=float), 1.0, None),
            "weight_clean": df["weight_clean"].to_numpy(dtype=float),
            "log_weight": np.log1p(df["weight_clean"].to_numpy(dtype=float)),
            "weight_per_mile": df["weight_clean"].to_numpy(dtype=float)
            / np.clip(df["distance"].to_numpy(dtype=float), 1.0, None),
            "weight_was_negative": df["weight_was_negative"].to_numpy(dtype=float),
            "weight_missing": df["weight_missing"].to_numpy(dtype=float),
            "day_of_week": dow.to_numpy(),
            "day_of_month": dom.to_numpy(),
            "is_weekend": (dow >= 5).astype(float).to_numpy(),
            "is_month_start": dt.dt.is_month_start.astype(float).to_numpy(),
            "is_month_end": dt.dt.is_month_end.astype(float).to_numpy(),
            "dow_sin": np.sin(2.0 * np.pi * dow.to_numpy() / 7.0),
            "dow_cos": np.cos(2.0 * np.pi * dow.to_numpy() / 7.0),
            "dom_sin": np.sin(2.0 * np.pi * (dom.to_numpy() - 1.0) / 31.0),
            "dom_cos": np.cos(2.0 * np.pi * (dom.to_numpy() - 1.0) / 31.0),
        }

        if self.include_cyclical_year:
            feats["doy_sin"] = np.sin(2.0 * np.pi * doy.to_numpy() / 365.25)
            feats["doy_cos"] = np.cos(2.0 * np.pi * doy.to_numpy() / 365.25)

        for eq in EQUIPMENT_CATEGORIES:
            col_key = f"equip_{eq.lower().replace(' ', '_')}"
            is_eq = (df["equipment"] == eq).astype(float).to_numpy()
            feats[col_key] = is_eq
            feats[f"dist_x_{col_key}"] = is_eq * feats["distance"]

        if self.mode == "full":
            p_lat = df["pickup_lat"].to_numpy(dtype=float)
            p_lon = df["pickup_lon"].to_numpy(dtype=float)
            d_lat = df["delivery_lat"].to_numpy(dtype=float)
            d_lon = df["delivery_lon"].to_numpy(dtype=float)
            hav = compute_haversine_miles(p_lat, p_lon, d_lat, d_lon)
            b_sin, b_cos = compute_bearing_sin_cos(p_lat, p_lon, d_lat, d_lon)
            mi = df["market_index_clean"].to_numpy(dtype=float)

            feats.update(
                {
                    "pickup_lat": p_lat,
                    "pickup_lon": p_lon,
                    "delivery_lat": d_lat,
                    "delivery_lon": d_lon,
                    "haversine_miles": hav,
                    "circuity_ratio": feats["distance"] / np.clip(hav, 1.0, None),
                    "lat_diff": d_lat - p_lat,
                    "lon_diff": d_lon - p_lon,
                    "abs_lat_diff": np.abs(d_lat - p_lat),
                    "abs_lon_diff": np.abs(d_lon - p_lon),
                    "mid_lat": 0.5 * (p_lat + d_lat),
                    "mid_lon": 0.5 * (p_lon + d_lon),
                    "bearing_sin": b_sin,
                    "bearing_cos": b_cos,
                    "market_index_clean": mi,
                    "market_index_missing": df["market_index_missing"].to_numpy(dtype=float),
                    "distance_x_market_index": feats["distance"] * mi,
                    "log_dist_x_market_index": feats["log_distance"] * mi,
                }
            )
        elif self.mode != "reduced":
            raise ValueError(f"Unsupported feature mode: {self.mode}")

        return pd.DataFrame(feats, index=df.index)

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit encoders strictly on train_df (with OOF encoding) and return feature matrix."""
        base = self._build_deterministic_features(train_df)
        if self.include_target_enc:
            enc_df = self.city_encoder.fit_transform_oof(train_df)
            base = pd.concat([base, enc_df], axis=1)
        self.feature_names_ = list(base.columns)
        return base

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform validation/test/December DataFrame using fitted training encoders."""
        base = self._build_deterministic_features(df)
        if self.include_target_enc:
            enc_df = self.city_encoder.transform(df)
            base = pd.concat([base, enc_df], axis=1)
        return base[self.feature_names_]
