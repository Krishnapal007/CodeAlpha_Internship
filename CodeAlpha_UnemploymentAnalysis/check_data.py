"""Dataset ko pehli baar dekhne ke liye (sirf inspection). Chalaiye: python check_data.py"""
from pathlib import Path
import pandas as pd

DATA_DIR = Path("dataset")
files = sorted(DATA_DIR.glob("*.csv"))
if not files:
    print("dataset/ folder mein koi CSV nahi mili. Pehle Kaggle se files download karke yahan rakhiye.")

for csv_file in files:
    print("=" * 70)
    print("FILE:", csv_file.name)
    df = pd.read_csv(csv_file)
    print("Shape (rows, columns):", df.shape)
    print("Columns:", list(df.columns))
    print("\nFirst 3 rows:")
    print(df.head(3).to_string())
    print("\nMissing values per column:")
    print(df.isnull().sum())
    print("\nDuplicate rows:", int(df.duplicated().sum()))
