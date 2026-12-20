"""
data_utils.py
Shared helper functions: data loading, cleaning and summary tables.
Notebook (analysis.ipynb) aur dashboard (app.py) dono isi file ko import karte hain,
taaki cleaning logic ek hi jagah rahe.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"

# ---- COVID-19 phase definitions (yahan se badal sakte hain) ----
# India mein national lockdown 25 March 2020 ko shuru hua tha.
# Data monthly hai, isliye hum phases ko month ke hisaab se define karte hain.
COVID_START = pd.Timestamp("2020-03-01")   # is date se COVID period
POST_START = pd.Timestamp("2020-07-01")    # is date ke baad Post-lockdown
PHASE_ORDER = ["Pre-COVID", "COVID period", "Post-lockdown"]


def list_csv_files():
    """dataset/ folder ki saari CSV files ki list."""
    return sorted(DATASET_DIR.glob("*.csv"))


def _match_column(name: str):
    """Original column name ko standard (snake_case) naam deta hai."""
    n = name.strip().lower()
    if n == "date":
        return "date"
    if n == "frequency":
        return "frequency"
    if n.startswith("estimated unemployment"):
        return "unemployment_rate"
    if n.startswith("estimated employed"):
        return "employed"
    if n.startswith("estimated labour") or n.startswith("estimated labor"):
        return "labour_participation_rate"
    if n == "area":
        return "area"
    if n in ("longitude", "latitude"):
        return n
    return None


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Column names se extra spaces hatata hai aur unhe standard names deta hai."""
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    lower = [c.lower() for c in df.columns]

    rename = {}
    for col in df.columns:
        std = _match_column(col)
        if std:
            rename[col] = std

    # 'Region' column ka matlab file ke hisaab se alag hota hai:
    #  - agar 'Region.1' bhi hai: Region = State, Region.1 = Zone (North/South...)
    #  - agar 'States' hai: States = State, Region = Zone
    #  - warna: Region = State
    for col in df.columns:
        c = col.lower()
        if c == "region":
            if "region.1" in lower:
                rename[col] = "state"
            elif "states" in lower or "state" in lower:
                rename[col] = "zone"
            else:
                rename[col] = "state"
        elif c == "region.1":
            rename[col] = "zone"
        elif c in ("states", "state"):
            rename[col] = "state"

    return df.rename(columns=rename)


def assign_phase(dates: pd.Series) -> pd.Series:
    conditions = [dates < COVID_START, (dates >= COVID_START) & (dates < POST_START), dates >= POST_START]
    phase = np.select(conditions, PHASE_ORDER, default="")
    phase = pd.Series(phase, index=dates.index).replace("", np.nan)
    return pd.Categorical(phase, categories=PHASE_ORDER, ordered=True)


def clean_data(df_raw: pd.DataFrame):
    """
    Raw DataFrame ko clean karta hai.
    Returns: (clean_df, report_dict)
    """
    report = {"raw_rows": len(df_raw), "raw_columns": list(df_raw.columns)}

    df = standardize_columns(df_raw)

    required = {"state", "date", "unemployment_rate"}
    missing_cols = required - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Zaroori columns nahi mile: {sorted(missing_cols)}. "
            f"Mile hue columns: {list(df.columns)}"
        )

    # 1) Text columns se extra spaces hatao
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype("string").str.strip()

    # 2) Poori khaali rows hatao
    before = len(df)
    df = df.dropna(how="all")
    report["fully_empty_rows_removed"] = before - len(df)

    # 3) Date ko datetime mein convert karo (India mein dd-mm-yyyy format common hai)
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    report["invalid_dates"] = int(df["date"].isna().sum())

    # 4) Numeric columns ko numbers banao
    for col in ["unemployment_rate", "employed", "labour_participation_rate", "longitude", "latitude"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5) Jin rows mein key values nahi hain, unhe hatao
    before = len(df)
    df = df.dropna(subset=["state", "date", "unemployment_rate"])
    report["rows_removed_missing_key_values"] = before - len(df)

    # 6) Duplicate rows hatao
    before = len(df)
    df = df.drop_duplicates()
    report["duplicates_removed"] = before - len(df)

    # 7) Naye time features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b")
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    df["phase"] = assign_phase(df["date"])

    df = df.sort_values(["date", "state"]).reset_index(drop=True)
    report["clean_rows"] = len(df)
    report["remaining_missing_values"] = {k: int(v) for k, v in df.isnull().sum().items() if v > 0}
    return df, report


def load_clean(path):
    """CSV path se seedha clean DataFrame aur report."""
    return clean_data(pd.read_csv(path))


# ---------------- Summary tables ----------------
def monthly_average(df: pd.DataFrame) -> pd.DataFrame:
    """Har month ka average unemployment rate (states ka simple average)."""
    out = df.groupby("date", as_index=False)["unemployment_rate"].mean()
    return out.rename(columns={"unemployment_rate": "avg_unemployment_rate"})


def state_average(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("state", as_index=False)["unemployment_rate"].mean()
    return out.rename(columns={"unemployment_rate": "avg_unemployment_rate"}).sort_values(
        "avg_unemployment_rate", ascending=False
    ).reset_index(drop=True)


def phase_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Phase-wise average unemployment rate, aur data ke months ki ginti."""
    g = df.groupby("phase", observed=True)
    out = g.agg(
        avg_unemployment_rate=("unemployment_rate", "mean"),
        months=("date", "nunique"),
        first_date=("date", "min"),
        last_date=("date", "max"),
    ).reset_index()
    return out


def state_phase_change(df: pd.DataFrame, from_phase="Pre-COVID", to_phase="COVID period") -> pd.DataFrame:
    """Har state ka average rate do phases mein, aur unka antar (percentage points)."""
    pivot = df.pivot_table(index="state", columns="phase", values="unemployment_rate",
                           aggfunc="mean", observed=True)
    if from_phase not in pivot.columns or to_phase not in pivot.columns:
        return pd.DataFrame()
    pivot = pivot[[from_phase, to_phase]].dropna()
    pivot["change_pp"] = pivot[to_phase] - pivot[from_phase]
    return pivot.sort_values("change_pp", ascending=False)


def state_month_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Heatmap ke liye: rows = state, columns = year-month."""
    return df.pivot_table(index="state", columns="year_month", values="unemployment_rate", aggfunc="mean")


def months_covered(df: pd.DataFrame) -> int:
    return int(df["date"].dt.to_period("M").nunique())
