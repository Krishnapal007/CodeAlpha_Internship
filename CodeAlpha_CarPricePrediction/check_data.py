"""Dataset ko pehli baar dekhne ke liye (sirf inspection). Chalaiye: python check_data.py"""
from pathlib import Path
import pandas as pd

csv_path = Path("dataset") / "car_data.csv"

if not csv_path.exists():
    print("File nahi mili:", csv_path)
    print("dataset/ folder mein ye files hain:", [p.name for p in Path("dataset").glob("*")])
else:
    df = pd.read_csv(csv_path)
    print("Shape (rows, columns):", df.shape)
    print("\nColumns:", list(df.columns))
    print("\nData types:")
    print(df.dtypes)
    print("\nFirst 5 rows:")
    print(df.head().to_string())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", int(df.duplicated().sum()))
    print("\nUnique values per column:")
    print(df.nunique())
