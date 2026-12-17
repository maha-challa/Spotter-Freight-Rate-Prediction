"""Central configuration for the Spotter Freight Rate Prediction project."""

from pathlib import Path

RANDOM_SEED: int = 42

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
ORIGINAL_ASSESSMENT_DIR: Path = PROJECT_ROOT / "original_assessment"
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
VISUALIZATIONS_DIR: Path = PROJECT_ROOT / "visualizations"
RESULTS_DIR: Path = PROJECT_ROOT / "results"
SCORER_RESULTS_DIR: Path = PROJECT_ROOT / "scorer_results"
TESTS_DIR: Path = PROJECT_ROOT / "tests"

TRAIN_TEST_PATH: Path = DATA_DIR / "train_test.csv"
VALIDATION_PATH: Path = DATA_DIR / "validation.csv"
TEMPLATE_PATH: Path = DATA_DIR / "validation_predictions_template.csv"
DECEMBER_INPUTS_PATH: Path = DATA_DIR / "december_chart_inputs.csv"
ORIGINAL_DECEMBER_INPUTS_PATH: Path = ORIGINAL_ASSESSMENT_DIR / "december-chart-inputs.csv"

FINAL_PREDICTIONS_PATH: Path = PROJECT_ROOT / "validation_predictions.csv"

TARGET_COL: str = "posted_rate"
ID_COL: str = "load_id"
DATE_COL: str = "date"

DECEMBER_FIXED_COLS: list[str] = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "date",
]
DECEMBER_OUTPUT_COLS: list[str] = DECEMBER_FIXED_COLS + ["predicted_rate"]

CATEGORICAL_COLS: list[str] = ["pickup", "delivery", "equipment"]
BASE_NUMERIC_COLS: list[str] = [
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]
