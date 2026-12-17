"""Reproducible end-to-end pipeline for Spotter Freight Rate Prediction."""

from __future__ import annotations

import subprocess
import sys

from src.explore import run_eda
from src.predict import run_prediction_pipeline
from src.train import run_training_pipeline


def main() -> None:
    """Execute EDA, training/validation, prediction generation, and official scorer."""
    print("[1/4] Running Exploratory Data Analysis...")
    run_eda()

    print("[2/4] Running Temporal Validation, Model Comparison, and Final Training...")
    train_summary = run_training_pipeline()
    print(f"Selected Full Model: {train_summary['best_full_model']}")
    print(f"Selected December Model: {train_summary['best_december_model']}")

    print("[3/4] Generating Final Validation and December Predictions...")
    pred_summary = run_prediction_pipeline()
    print(
        f"Validation predictions: {pred_summary['validation_predictions']['rows']} rows | "
        f"December predictions: {pred_summary['december_predictions']['rows']} rows"
    )

    print("[4/4] Executing Official Scorer (score.py)...")
    subprocess.run(
        [
            sys.executable,
            "score.py",
            "--predictions",
            "validation_predictions.csv",
            "--december-predictions",
            "data/december_chart_inputs.csv",
        ],
        check=True,
    )
    print("Pipeline completed successfully.")


if __name__ == "__main__":
    main()
