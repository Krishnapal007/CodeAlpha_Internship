"""Step 1 - Load the dataset."""
import pandas as pd

from src.config import DATASET_PATH, FEATURES, TARGET

DATASET_INFO = {
    "name": "Advertising dataset (TV, Radio, Newspaper -> Sales)",
    "source": (
        "Introduced in 'An Introduction to Statistical Learning' (James, Witten, "
        "Hastie, Tibshirani). The copy in dataset/Advertising.csv was downloaded "
        "from https://github.com/justmarkham/scikit-learn-videos/tree/master/data"
    ),
    "columns": {
        "TV": "Advertising budget spent on TV in a market (thousand USD)",
        "Radio": "Advertising budget spent on Radio in a market (thousand USD)",
        "Newspaper": "Advertising budget spent on Newspaper in a market (thousand USD)",
        "Sales": "Product sales in that market (thousand units)",
    },
    "unit_note": "Each row is one market (200 markets).",
    "limitations": [
        "There is NO 'target customer segment' column in this dataset.",
        "There is NO separate 'advertising platform' column. The platforms are "
        "represented by the three spend columns: TV, Radio and Newspaper.",
        "There is no date column, so this is a regression problem, not a time series.",
        "Data is observational, so results show association, not proven cause and effect.",
    ],
    "alternative_for_segments": (
        "To analyse customer segments, use a marketing dataset that has columns such "
        "as customer_segment / region / campaign_platform together with spend and "
        "sales (for example a company's own campaign + CRM export, or a public "
        "marketing-mix dataset that contains these columns). The code in src/ would "
        "then only need the new column names in src/config.py and the categorical "
        "encoder in src/preprocessing.py (already implemented)."
    ),
}


def load_raw_data(path=DATASET_PATH) -> pd.DataFrame:
    """Read the CSV file and check that the required columns exist."""
    try:
        df = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Dataset not found at {path}. Make sure dataset/Advertising.csv exists."
        ) from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse the CSV file {path}: {exc}") from exc

    # The file has an unnamed index column in front; drop it.
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed")]
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")
    return df
