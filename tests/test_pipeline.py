"""Automated verification suite for preprocessing, splitting, features, and outputs."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_FIXED_COLS,
    DECEMBER_INPUTS_PATH,
    DECEMBER_OUTPUT_COLS,
    FINAL_PREDICTIONS_PATH,
    ORIGINAL_DECEMBER_INPUTS_PATH,
    SCORER_RESULTS_DIR,
    TEMPLATE_PATH,
    TRAIN_TEST_PATH,
    VALIDATION_PATH,
)
from src.evaluate import EXPANDING_CV_SPLITS, PRIMARY_HOLDOUT_SPLIT, slice_by_split
from src.features import FreightFeatureBuilder
from src.preprocessing import FreightPreprocessor, clean_base_dataframe


def test_input_datasets_present_and_valid() -> None:
    tr = pd.read_csv(TRAIN_TEST_PATH)
    va = pd.read_csv(VALIDATION_PATH)
    tpl = pd.read_csv(TEMPLATE_PATH)
    dec = pd.read_csv(DECEMBER_INPUTS_PATH)

    assert len(tr) == 48_000
    assert len(va) == 12_000
    assert len(tpl) == 12_000
    assert len(dec) == 31
    assert "posted_rate" in tr.columns
    assert "posted_rate" not in va.columns


def test_negative_weight_and_missing_imputation_leakage_free() -> None:
    train_sample = pd.DataFrame(
        {
            "load_id": ["TR-1", "TR-2", "TR-3", "TR-4"],
            "pickup": ["Lexington", "Lexington", "Dallas", "Dallas"],
            "delivery": ["Fort Wayne", "Fort Wayne", "Atlanta", "Atlanta"],
            "pickup_lat": [37.0, 37.0, 32.0, 32.0],
            "pickup_lon": [-85.0, -85.0, -95.0, -95.0],
            "delivery_lat": [41.0, 41.0, 34.0, 34.0],
            "delivery_lon": [-85.0, -85.0, -86.0, -86.0],
            "distance": [360.0, 360.0, 800.0, 800.0],
            "equipment": ["Dry Van", "Dry Van", "Reefer", "Reefer"],
            "weight": [-32000.0, 30000.0, np.nan, 40000.0],
            "date": ["2025-01-01", "2025-01-01", "2025-01-02", "2025-01-02"],
            "market_index": [1.0, 1.0, 1.2, 1.2],
            "quote_signal": [2.0, 2.0, 2.2, 2.2],
            "posted_rate": [750.0, 740.0, 1900.0, 1950.0],
        }
    )
    val_sample = pd.DataFrame(
        {
            "load_id": ["TE-1", "TE-2"],
            "pickup": ["Lexington", "Lexington"],
            "delivery": ["Fort Wayne", "Fort Wayne"],
            "pickup_lat": [37.0, 37.0],
            "pickup_lon": [-85.0, -85.0],
            "delivery_lat": [41.0, 41.0],
            "delivery_lon": [-85.0, -85.0],
            "distance": [360.0, 360.0],
            "equipment": ["Dry Van", "Reefer"],
            "weight": [np.nan, -25000.0],
            "date": ["2025-11-01", "2025-11-01"],
            "market_index": [0.90, np.nan],
            "quote_signal": [2.0, 2.1],
        }
    )

    prep = FreightPreprocessor().fit(train_sample)
    tr_out = prep.transform(train_sample)
    va_out = prep.transform(val_sample)

    assert (tr_out["weight_clean"] > 0).all()
    assert tr_out.loc[0, "weight_was_negative"] == 1
    assert tr_out.loc[0, "weight_clean"] == 32000.0
    assert va_out.loc[0, "weight_clean"] == 31000.0  # Dry Van training median
    assert va_out.loc[1, "weight_clean"] == 25000.0
    assert np.isclose(va_out.loc[1, "market_index_clean"], 0.90)  # Same-day exogenous imputation


def test_feature_builder_excludes_leakage_and_matches_columns() -> None:
    tr = clean_base_dataframe(pd.read_csv(TRAIN_TEST_PATH).head(200))
    tr["market_index_clean"] = tr["market_index"].fillna(1.0)
    tr["weight_clean"] = tr["weight_clean"].fillna(31000.0)

    fb_full = FreightFeatureBuilder(mode="full", include_cyclical_year=True, include_target_enc=False)
    X_full = fb_full.fit_transform(tr)
    assert "load_id" not in X_full.columns
    assert "quote_signal" not in X_full.columns
    assert "posted_rate" not in X_full.columns
    assert not X_full.isna().any().any()

    fb_red = FreightFeatureBuilder(mode="reduced", include_cyclical_year=True, include_target_enc=True)
    X_red = fb_red.fit_transform(tr)
    assert "market_index_clean" not in X_red.columns
    assert "pickup_lat" not in X_red.columns
    assert "quote_signal" not in X_red.columns
    assert not X_red.isna().any().any()


def test_chronological_splits_have_no_future_leakage() -> None:
    tr = pd.read_csv(TRAIN_TEST_PATH)
    for split in [*EXPANDING_CV_SPLITS, PRIMARY_HOLDOUT_SPLIT]:
        tr_s, va_s = slice_by_split(tr, split)
        tr_max = pd.to_datetime(tr_s["date"]).max()
        va_min = pd.to_datetime(va_s["date"]).min()
        assert tr_max < va_min
        assert len(set(tr_s["load_id"]) & set(va_s["load_id"])) == 0


def test_final_validation_predictions_structure_and_ids() -> None:
    assert FINAL_PREDICTIONS_PATH.is_file()
    preds = pd.read_csv(FINAL_PREDICTIONS_PATH)
    tpl = pd.read_csv(TEMPLATE_PATH)

    assert list(preds.columns) == ["load_id", "predicted_rate"]
    assert len(preds) == 12_000
    assert (preds["load_id"].astype(str) == tpl["load_id"].astype(str)).all()
    assert preds["predicted_rate"].notna().all()
    assert np.isfinite(preds["predicted_rate"]).all()
    assert (preds["predicted_rate"] > 0).all()


def test_december_predictions_and_original_preserved() -> None:
    dec = pd.read_csv(DECEMBER_INPUTS_PATH)
    assert list(dec.columns) == DECEMBER_OUTPUT_COLS
    assert len(dec) == 31
    assert dec["predicted_rate"].notna().all()
    assert np.isfinite(dec["predicted_rate"]).all()
    assert (dec["predicted_rate"] > 0).all()
    assert (SCORER_RESULTS_DIR / "candidate_december.png").is_file()

    if ORIGINAL_DECEMBER_INPUTS_PATH.is_file():
        orig = pd.read_csv(ORIGINAL_DECEMBER_INPUTS_PATH)
        assert orig["predicted_rate"].isna().all()
        for col in DECEMBER_FIXED_COLS:
            assert (dec[col].astype(str) == orig[col].astype(str)).all()
