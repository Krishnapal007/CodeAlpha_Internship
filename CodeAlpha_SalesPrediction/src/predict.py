"""Helpers used by the Streamlit app to load the model and predict."""
import json

import joblib
import pandas as pd

from src.config import FEATURES, METADATA_PATH, MODEL_PATH


def load_model(path=MODEL_PATH):
    try:
        return joblib.load(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "Trained model not found. Run 'python run_pipeline.py' first."
        ) from exc


def load_metadata(path=METADATA_PATH) -> dict:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            "metadata.json not found. Run 'python run_pipeline.py' first."
        ) from exc


def predict_sales(model, tv: float, radio: float, newspaper: float) -> float:
    """Predict sales (thousand units) for the given budgets (thousand USD)."""
    values = {"TV": tv, "Radio": radio, "Newspaper": newspaper}
    for name, v in values.items():
        if v is None or v < 0:
            raise ValueError(f"{name} budget must be zero or positive.")
    X = pd.DataFrame([values], columns=FEATURES)
    return float(model.predict(X)[0])


def out_of_range_warnings(values: dict, feature_ranges: dict) -> list:
    msgs = []
    for f, v in values.items():
        lo, hi = feature_ranges[f]["min"], feature_ranges[f]["max"]
        if v < lo or v > hi:
            msgs.append(
                f"{f} budget {v:.1f} is outside the range seen in the training data "
                f"({lo:.1f} - {hi:.1f}); the prediction may be unreliable."
            )
    return msgs
