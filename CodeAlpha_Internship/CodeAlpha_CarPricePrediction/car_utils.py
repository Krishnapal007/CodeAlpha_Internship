
"""
car_utils.py
Car Price Prediction - CodeAlpha Internship

Dataset: CarDekho Car Data
Features: Car name, Year, Present Price, Driven Kms,
          Fuel Type, Selling Type, Transmission, Owner.

Shared code for data loading, cleaning, feature engineering,
machine learning pipeline and prediction.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestRegressor
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "dataset" / "car_data.csv"
MODEL_PATH = ROOT / "models" / "car_price_model.pkl"
INFO_PATH = ROOT / "models" / "model_info.json"
VIS_DIR = ROOT / "images" / "visualizations"

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# DATASET CONFIGURATION
# --------------------------------------------------

TARGET = "selling_price"

NUMERIC_FEATURES = [
    "car_age",
    "present_price",
    "driven_kms"
]

CATEGORICAL_FEATURES = [
    "brand",
    "fuel_type",
    "selling_type",
    "transmission",
    "owner"
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

RANDOM_STATE = 42

REQUIRED_COLUMNS = {
    "car_name",
    "year",
    "selling_price",
    "present_price",
    "driven_kms",
    "fuel_type",
    "selling_type",
    "transmission",
    "owner"
}


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_raw(path=DATA_PATH):
    """Load original CSV dataset."""

    if not Path(path).exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    return pd.read_csv(path)


# --------------------------------------------------
# CLEAN DATA
# --------------------------------------------------

def clean_data(df_raw):
    """Clean CarDekho dataset and create features."""

    report = {
        "raw_rows": int(len(df_raw))
    }

    df = df_raw.copy()

    # Normalize column names
    df.columns = [
        str(col).strip().lower()
        for col in df.columns
    ]

    # Check required columns
    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}. "
            f"Available columns: {list(df.columns)}"
        )

    # Remove extra spaces
    for col in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        df[col] = (
            df[col]
            .astype("string")
            .str.strip()
        )

    # Convert numeric columns
    numeric_columns = [
        "year",
        "selling_price",
        "present_price",
        "driven_kms",
        "owner"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remove duplicate records
    before = len(df)

    df = df.drop_duplicates()

    report["duplicates_removed"] = int(
        before - len(df)
    )

    # Remove missing essential values
    before = len(df)

    df = df.dropna(
        subset=[
            "car_name",
            "year",
            "selling_price",
            "present_price",
            "driven_kms",
            "fuel_type",
            "selling_type",
            "transmission",
            "owner"
        ]
    )

    report["missing_rows_removed"] = int(
        before - len(df)
    )

    # Remove invalid values
    before = len(df)

    df = df[
        (df["selling_price"] > 0) &
        (df["present_price"] > 0) &
        (df["driven_kms"] >= 0) &
        (df["year"] >= 1980)
    ]

    report["invalid_rows_removed"] = int(
        before - len(df)
    )

    # Feature engineering: Extract brand
    df["brand"] = (
        df["car_name"]
        .astype("string")
        .str.split()
        .str[0]
    )

    # Convert owner into categorical feature
    df["owner"] = df["owner"].astype(str)

    # Calculate car age
    reference_year = int(df["year"].max()) + 1

    df["car_age"] = (
        reference_year - df["year"]
    )

    report["reference_year"] = reference_year

    # Reset index
    df = df.reset_index(drop=True)

    report["clean_rows"] = int(len(df))

    report["missing_in_features"] = {
        col: int(count)
        for col, count in (
            df[ALL_FEATURES].isnull().sum().items()
        )
        if count > 0
    }

    return df, report


# --------------------------------------------------
# LOAD AND CLEAN
# --------------------------------------------------

def load_clean(path=DATA_PATH):
    """Load and clean dataset."""

    df = load_raw(path)

    return clean_data(df)


# --------------------------------------------------
# BUILD MACHINE LEARNING PIPELINE
# --------------------------------------------------

def build_pipeline(model):
    """
    Preprocessing + ML model.

    Numerical features:
    - Median imputation
    - Standard scaling

    Categorical features:
    - Most frequent imputation
    - One hot encoding

    Target:
    - Log transformation
    """

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    preprocessing = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC_FEATURES
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL_FEATURES
        )
    ])

    pipeline = Pipeline([
        (
            "preprocessing",
            preprocessing
        ),
        (
            "model",
            model
        )
    ])

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1
    )


# --------------------------------------------------
# MACHINE LEARNING MODELS
# --------------------------------------------------

def make_models():
    """Return different regression models."""

    return {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            random_state=RANDOM_STATE
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        )
    }


# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------

def regression_metrics(y_true, y_pred):
    """Calculate regression performance metrics."""

    mse = mean_squared_error(
        y_true,
        y_pred
    )

    return {
        "MAE": float(
            mean_absolute_error(
                y_true,
                y_pred
            )
        ),

        "MSE": float(mse),

        "RMSE": float(
            np.sqrt(mse)
        ),

        "R2": float(
            r2_score(
                y_true,
                y_pred
            )
        )
    }


# --------------------------------------------------
# PREDICTION INPUT HELPER
# --------------------------------------------------

def build_input_row(
    car_name,
    year,
    present_price,
    driven_kms,
    fuel_type,
    selling_type,
    transmission,
    owner,
    reference_year
):
    """Create one-row DataFrame for prediction."""

    brand = str(car_name).strip().split()[0]

    row = {
        "car_age": reference_year - year,
        "present_price": present_price,
        "driven_kms": driven_kms,
        "brand": brand,
        "fuel_type": fuel_type,
        "selling_type": selling_type,
        "transmission": transmission,
        "owner": str(owner)
    }

    return pd.DataFrame(
        [row],
        columns=ALL_FEATURES
    )


# --------------------------------------------------
# PRICE FORMATTER
# --------------------------------------------------

def format_inr(value):
    """Format price in Indian Rupees."""

    number = int(round(value))

    return "₹" + format(
        number,
        ","
    )
