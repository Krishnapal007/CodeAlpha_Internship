"""
train_model.py
Run:  python train_model.py
Steps: load -> clean -> split -> 4 models train -> evaluate -> best model save (Joblib).
Saari numbers actual execution se aati hain.
"""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.model_selection import KFold, cross_val_score, train_test_split

import car_utils as cu

sns.set_theme(style="whitegrid")


def main():
    cu.VIS_DIR.mkdir(parents=True, exist_ok=True)
    cu.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1) Load + clean
    df, report = cu.load_clean()
    print("=== Cleaning report ===")
    for k, v in report.items():
        print(f"{k}: {v}")

    X = df[cu.ALL_FEATURES]
    y = df[cu.TARGET]

    # 2) Train/test split (preprocessing pipeline sirf X_train par fit hogi)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=cu.RANDOM_STATE
    )
    print(f"\nTrain rows: {len(X_train)} | Test rows: {len(X_test)}")

    # 3) Train + evaluate
    cv = KFold(n_splits=5, shuffle=True, random_state=cu.RANDOM_STATE)
    rows, fitted, preds = [], {}, {}
    for name, model in cu.make_models().items():
        pipe = cu.build_pipeline(model)
        cv_r2 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="r2").mean()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        m = cu.regression_metrics(y_test, y_pred)
        rows.append({"Model": name, **m, "CV R2 (train, 5-fold)": float(cv_r2)})
        fitted[name], preds[name] = pipe, y_pred
        print(f"Done: {name}")

    res = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    print("\n=== Model comparison (test set, prices in INR) ===")
    print(res.round(4).to_string(index=False))

    best_name = res.loc[0, "Model"]  # sabse kam RMSE
    best_pipe, best_pred = fitted[best_name], preds[best_name]
    print(f"\nBest model (lowest test RMSE): {best_name}")

    res.to_csv(cu.ROOT / "models" / "model_comparison.csv", index=False)

    # 4) Charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = res["Model"].tolist()
    sns.barplot(data=res, y="Model", x="RMSE", order=order, hue="Model", palette="viridis", legend=False, ax=axes[0])
    axes[0].set_title("RMSE (lower is better)")
    sns.barplot(data=res, y="Model", x="R2", order=order, hue="Model", palette="viridis", legend=False, ax=axes[1])
    axes[1].set_title("R2 score (higher is better)")
    axes[1].set_ylabel("")
    plt.tight_layout()
    plt.savefig(cu.VIS_DIR / "model_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6.5, 6))
    plt.scatter(y_test, best_pred, alpha=0.35, s=14)
    lim = [0, max(y_test.max(), best_pred.max())]
    plt.plot(lim, lim, "r--", label="Perfect prediction")
    plt.xlabel("Actual price (INR)")
    plt.ylabel("Predicted price (INR)")
    plt.title(f"Actual vs Predicted - {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(cu.VIS_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 4.5))
    sns.histplot(y_test - best_pred, bins=50, kde=True, color="#4C72B0")
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Error = Actual - Predicted (INR)")
    plt.title(f"Residuals - {best_name}")
    plt.tight_layout()
    plt.savefig(cu.VIS_DIR / "residuals.png", dpi=150)
    plt.close()

    # 5) Save model (poori pipeline: preprocessing + model) aur metadata
    joblib.dump(best_pipe, cu.MODEL_PATH)

    numeric_ranges = {
        c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
            "median": float(X_train[c].median())}
        for c in cu.NUMERIC_FEATURES
    }
    categories = {c: sorted(X_train[c].dropna().astype(str).unique().tolist())
                  for c in cu.CATEGORICAL_FEATURES}
    info = {
        "best_model": best_name,
        "test_metrics": {k: float(res.loc[0, k]) for k in ["MAE", "MSE", "RMSE", "R2"]},
        "comparison": res.to_dict(orient="records"),
        "reference_year": report["reference_year"],
        "numeric_ranges": numeric_ranges,
        "categories": categories,
        "price_range": {"min": float(y_train.min()), "max": float(y_train.max())},
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_state": cu.RANDOM_STATE,
        "cleaning_report": report,
    }
    (cu.INFO_PATH).write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"\nModel saved: {cu.MODEL_PATH}")
    print(f"Metadata saved: {cu.INFO_PATH}")

    # 6) Unseen data par test: test set ki 5 random rows (model ne inhe training mein nahi dekha)
    loaded = joblib.load(cu.MODEL_PATH)
    sample = X_test.sample(5, random_state=cu.RANDOM_STATE)
    pred = loaded.predict(sample)
    print("\n=== Predictions on 5 unseen test rows (saved model se) ===")
    for (idx, row), p in zip(sample.iterrows(), pred):
        print(f"{row['brand']} | age {row['car_age']:.0f} | {row['driven_kms']:.0f} km | "
              f"actual {cu.format_inr(y_test.loc[idx])} | predicted {cu.format_inr(p)}")


if __name__ == "__main__":
    main()
