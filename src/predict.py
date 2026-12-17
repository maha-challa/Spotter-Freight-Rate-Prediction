"""Generate final validation predictions and December 2025 chart inputs."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    DECEMBER_FIXED_COLS,
    DECEMBER_INPUTS_PATH,
    DECEMBER_OUTPUT_COLS,
    FINAL_PREDICTIONS_PATH,
    ID_COL,
    MODELS_DIR,
    ORIGINAL_DECEMBER_INPUTS_PATH,
    RESULTS_DIR,
    TEMPLATE_PATH,
    VALIDATION_PATH,
)


def generate_validation_predictions() -> pd.DataFrame:
    """Predict all 12,000 validation loads and save validation_predictions.csv matching template order."""
    full_model = joblib.load(MODELS_DIR / "full_model_bundle.joblib")
    val_df = pd.read_csv(VALIDATION_PATH)
    template_df = pd.read_csv(TEMPLATE_PATH)

    preds = np.round(np.asarray(full_model.predict(val_df), dtype=float), 2)
    pred_lookup = pd.DataFrame({ID_COL: val_df[ID_COL].astype(str), "predicted_rate": preds})

    merged = template_df[[ID_COL]].copy()
    merged[ID_COL] = merged[ID_COL].astype(str)
    merged = merged.merge(pred_lookup, on=ID_COL, how="left", validate="one_to_one")

    if list(merged.columns) != ["load_id", "predicted_rate"]:
        raise ValueError("Invalid prediction columns")
    if len(merged) != len(template_df):
        raise ValueError(f"Expected {len(template_df)} rows, got {len(merged)}")
    if merged["predicted_rate"].isna().any() or not np.isfinite(merged["predicted_rate"]).all():
        raise ValueError("Validation predictions contain missing or non-finite values")
    if (merged["predicted_rate"] <= 0).any():
        raise ValueError("Validation predictions contain non-positive values")

    merged.to_csv(FINAL_PREDICTIONS_PATH, index=False)
    return merged


def generate_december_predictions() -> pd.DataFrame:
    """Predict all 31 days of December 2025 without modifying fixed inputs or original_assessment."""
    dec_model = joblib.load(MODELS_DIR / "december_model_bundle.joblib")
    source_path = (
        ORIGINAL_DECEMBER_INPUTS_PATH
        if ORIGINAL_DECEMBER_INPUTS_PATH.is_file()
        else DECEMBER_INPUTS_PATH
    )
    dec_df = pd.read_csv(source_path)

    preds = np.round(np.asarray(dec_model.predict(dec_df), dtype=float), 2)
    if len(preds) != 31 or not np.isfinite(preds).all() or (preds <= 0).any():
        raise ValueError("December predictions failed validity checks")

    out_df = dec_df[DECEMBER_FIXED_COLS].copy()
    out_df["predicted_rate"] = preds
    out_df = out_df[DECEMBER_OUTPUT_COLS]
    out_df.to_csv(DECEMBER_INPUTS_PATH, index=False)
    return out_df


def run_prediction_pipeline() -> dict[str, Any]:
    """Generate both required prediction CSVs and record summary statistics."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    val_preds = generate_validation_predictions()
    dec_preds = generate_december_predictions()

    summary = {
        "validation_predictions": {
            "path": str(FINAL_PREDICTIONS_PATH),
            "rows": int(len(val_preds)),
            "min": round(float(val_preds["predicted_rate"].min()), 2),
            "p25": round(float(val_preds["predicted_rate"].quantile(0.25)), 2),
            "median": round(float(val_preds["predicted_rate"].median()), 2),
            "mean": round(float(val_preds["predicted_rate"].mean()), 2),
            "p75": round(float(val_preds["predicted_rate"].quantile(0.75)), 2),
            "max": round(float(val_preds["predicted_rate"].max()), 2),
        },
        "december_predictions": {
            "path": str(DECEMBER_INPUTS_PATH),
            "rows": int(len(dec_preds)),
            "min": round(float(dec_preds["predicted_rate"].min()), 2),
            "median": round(float(dec_preds["predicted_rate"].median()), 2),
            "mean": round(float(dec_preds["predicted_rate"].mean()), 2),
            "max": round(float(dec_preds["predicted_rate"].max()), 2),
        },
    }
    with open(RESULTS_DIR / "prediction_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    info = run_prediction_pipeline()
    print(json.dumps(info, indent=2))
