"""Step 2 - Cleaning, encoding, feature selection and train/test split."""
import numpy as np
import pandas as pd
from sklearn.feature_selection import f_regression, mutual_info_regression
from sklearn.model_selection import train_test_split

from src.config import FEATURES, RANDOM_STATE, TARGET, TEST_SIZE


def clean_data(df: pd.DataFrame):
    """Handle missing values, duplicates and invalid values.

    Returns the cleaned DataFrame and a small report (a dict).
    """
    report = {"rows_before": int(len(df))}
    df = df.copy()

    # 1) Make sure numeric columns really are numeric
    for col in FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2) Missing values: drop rows with missing target, fill missing spend with median
    report["missing_before"] = {c: int(v) for c, v in df.isna().sum().items()}
    df = df.dropna(subset=[TARGET])
    for col in FEATURES:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    # 3) Duplicates
    report["duplicates_found"] = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # 4) Invalid values: spend and sales cannot be negative
    invalid = (df[FEATURES + [TARGET]] < 0).any(axis=1)
    report["negative_value_rows_removed"] = int(invalid.sum())
    df = df[~invalid]

    # 5) Outliers are only COUNTED (IQR rule), not removed - they are real markets.
    outliers = {}
    for col in FEATURES + [TARGET]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[col] = int(((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum())
    report["outliers_flagged_not_removed"] = outliers

    df = df.reset_index(drop=True)
    report["rows_after"] = int(len(df))
    return df, report


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode text columns, if any.

    The Advertising dataset has no categorical columns, so nothing changes here.
    The function is kept so the pipeline also works with a dataset that has
    columns such as 'platform' or 'segment'.
    """
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if not cat_cols:
        return df
    return pd.get_dummies(df, columns=cat_cols, drop_first=True)


def feature_selection_table(df: pd.DataFrame) -> pd.DataFrame:
    """Score every feature against Sales with three simple, standard measures."""
    X, y = df[FEATURES], df[TARGET]
    f_scores, p_values = f_regression(X, y)
    mi = mutual_info_regression(X, y, random_state=RANDOM_STATE)
    table = pd.DataFrame(
        {
            "feature": FEATURES,
            "correlation_with_sales": [df[f].corr(df[TARGET]) for f in FEATURES],
            "f_score": f_scores,
            "p_value": p_values,
            "mutual_information": mi,
        }
    )
    return table.sort_values("f_score", ascending=False).reset_index(drop=True)


def split_data(df: pd.DataFrame):
    X, y = df[FEATURES], df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
