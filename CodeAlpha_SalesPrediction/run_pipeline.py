"""Run the whole project: load -> clean -> EDA -> train -> evaluate -> impact -> insights.

Usage (Windows or any OS):   python run_pipeline.py
"""
import json
import sys

import pandas as pd

from src import config as C
from src.data_loader import DATASET_INFO, load_raw_data
from src.eda import run_eda
from src.impact import run_impact_analysis
from src.insights import build_insights
from src.preprocessing import (clean_data, encode_categoricals,
                               feature_selection_table, split_data)
from src.train import plot_model_results, save_best_model, train_and_compare


def dump_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    C.ensure_dirs()

    print("[1/7] Loading data ...")
    raw = load_raw_data()
    print(f"      shape: {raw.shape}")

    print("[2/7] Cleaning data ...")
    df, report = clean_data(raw)
    df = encode_categoricals(df)
    print(f"      {report}")
    df.to_csv(C.CLEAN_DATA_PATH, index=False)

    print("[3/7] Feature selection scores ...")
    fs = feature_selection_table(df)
    print(fs.round(4).to_string(index=False))

    print("[4/7] Exploratory data analysis (saving charts to images/) ...")
    eda = run_eda(df)
    eda["feature_selection"] = fs.round(6).to_dict(orient="records")
    eda["cleaning_report"] = report
    dump_json(eda, C.EDA_PATH)

    print("[5/7] Training and comparing models ...")
    X_train, X_test, y_train, y_test = split_data(df)
    results, fitted, preds, best_name = train_and_compare(X_train, X_test, y_train, y_test)
    results.to_csv(C.METRICS_PATH, index=False)
    plot_model_results(results, preds, y_test, best_name)
    save_best_model(fitted[best_name])
    pd.DataFrame({"actual": y_test.values, "predicted": preds[best_name]},
                 index=y_test.index).to_csv(C.PREDICTIONS_PATH, index_label="row")
    print(results.drop(columns="Best_Params").round(4).to_string(index=False))
    print(f"      Best model (lowest cross-validated RMSE): {best_name}")

    print("[6/7] Advertising impact analysis ...")
    impact, curves = run_impact_analysis(fitted[best_name], df, X_test, y_test)
    curves.to_csv(C.CURVES_PATH, index=False)
    dump_json(impact, C.IMPACT_PATH)

    print("[7/7] Business insights + metadata ...")
    insights = build_insights(eda, impact, results, best_name)
    dump_json(insights, C.INSIGHTS_PATH)
    meta = {
        "best_model": best_name,
        "features": C.FEATURES,
        "target": C.TARGET,
        "spend_unit": C.SPEND_UNIT,
        "sales_unit": C.SALES_UNIT,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "feature_ranges": {
            f: {"min": float(df[f].min()), "max": float(df[f].max()), "mean": float(df[f].mean())}
            for f in C.FEATURES
        },
        "sales_mean": float(df[C.TARGET].mean()),
        "best_params": results.loc[results["Model"] == best_name, "Best_Params"].iloc[0],
        "dataset_info": DATASET_INFO,
    }
    dump_json(meta, C.METADATA_PATH)

    print("\nDone. Now start the app with:  streamlit run app.py")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # show a friendly message instead of a long traceback
        print(f"\nERROR: {exc}")
        sys.exit(1)
