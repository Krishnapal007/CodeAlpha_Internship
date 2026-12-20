"""Central configuration: paths, column names and constants."""
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "dataset" / "Advertising.csv"
MODELS_DIR = ROOT_DIR / "models"
IMAGES_DIR = ROOT_DIR / "images"

MODEL_PATH = MODELS_DIR / "best_model.joblib"
METADATA_PATH = MODELS_DIR / "metadata.json"
METRICS_PATH = MODELS_DIR / "model_comparison.csv"
PREDICTIONS_PATH = MODELS_DIR / "test_predictions.csv"
IMPACT_PATH = MODELS_DIR / "impact_analysis.json"
CURVES_PATH = MODELS_DIR / "response_curves.csv"
INSIGHTS_PATH = MODELS_DIR / "insights.json"
EDA_PATH = MODELS_DIR / "eda_summary.json"
CLEAN_DATA_PATH = MODELS_DIR / "clean_data.csv"

# In this dataset each advertising platform is one column of spend.
FEATURES = ["TV", "Radio", "Newspaper"]
TARGET = "Sales"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Units as documented for this dataset (ISLR book, "Advertising" data):
# advertising budgets are in thousands of dollars, sales in thousands of units.
SPEND_UNIT = "thousand USD"
SALES_UNIT = "thousand units"


def ensure_dirs() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
