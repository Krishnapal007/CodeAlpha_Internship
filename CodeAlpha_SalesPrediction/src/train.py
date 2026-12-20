"""Step 4 & 5 - Train, tune and evaluate the four regression models."""
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.config import CV_FOLDS, IMAGES_DIR, MODEL_PATH, RANDOM_STATE


def regression_metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
    }


def get_models() -> dict:
    """Model name -> (estimator, parameter grid for tuning)."""
    return {
        "Linear Regression": (
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            {},
        ),
        "Decision Tree": (
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"max_depth": [2, 3, 4, 5, 6, None], "min_samples_leaf": [1, 3, 5]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE),
            {"n_estimators": [100, 300], "max_depth": [None, 4, 6], "min_samples_leaf": [1, 3]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"n_estimators": [100, 200], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
        ),
    }


def train_and_compare(X_train, X_test, y_train, y_test):
    """Tune each model with cross-validation on the TRAINING data only,
    then score it once on the untouched TEST data.

    The best model is chosen by cross-validated RMSE (training data), not by the
    test score, so the test set stays an honest final check.
    """
    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted, preds = [], {}, {}

    for name, (estimator, grid) in get_models().items():
        print(f"  Training {name} ...")
        search = GridSearchCV(
            estimator, grid or {}, cv=cv, scoring="neg_root_mean_squared_error", n_jobs=1
        )
        search.fit(X_train, y_train)
        best = search.best_estimator_
        y_pred = best.predict(X_test)
        train_pred = best.predict(X_train)
        test_m = regression_metrics(y_test, y_pred)
        train_m = regression_metrics(y_train, train_pred)
        rows.append(
            {
                "Model": name,
                "CV_RMSE": -float(search.best_score_),
                "Train_R2": train_m["R2"],
                "Test_R2": test_m["R2"],
                "Test_MAE": test_m["MAE"],
                "Test_MSE": test_m["MSE"],
                "Test_RMSE": test_m["RMSE"],
                "Best_Params": str(search.best_params_),
            }
        )
        fitted[name] = best
        preds[name] = y_pred

    results = pd.DataFrame(rows).sort_values("CV_RMSE").reset_index(drop=True)
    best_name = results.loc[0, "Model"]
    return results, fitted, preds, best_name


def save_best_model(model) -> None:
    joblib.dump(model, MODEL_PATH)


def plot_model_results(results, preds, y_test, best_name) -> None:
    # Metric comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    order = results["Model"].tolist()
    for ax, col, title in zip(
        axes, ["Test_R2", "Test_RMSE", "CV_RMSE"],
        ["Test R2 (higher is better)", "Test RMSE (lower is better)", "Cross-validated RMSE (lower is better)"],
    ):
        sns.barplot(data=results, x="Model", y=col, order=order, ax=ax, hue="Model", legend=False)
        ax.set_title(title)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "07_model_comparison.png", dpi=130)
    plt.close(fig)

    # Actual vs predicted for every model
    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    lo, hi = float(y_test.min()), float(y_test.max())
    for ax, (name, p) in zip(axes.ravel(), preds.items()):
        ax.scatter(y_test, p, alpha=0.7)
        ax.plot([lo, hi], [lo, hi], "r--")
        ax.set_title(name)
        ax.set_xlabel("Actual sales")
        ax.set_ylabel("Predicted sales")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "08_actual_vs_predicted.png", dpi=130)
    plt.close(fig)

    # Residuals of best model
    resid = y_test.values - preds[best_name]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].scatter(preds[best_name], resid, alpha=0.7)
    axes[0].axhline(0, color="red", ls="--")
    axes[0].set_title(f"Residuals vs predicted ({best_name})")
    axes[0].set_xlabel("Predicted sales")
    axes[0].set_ylabel("Residual (actual - predicted)")
    sns.histplot(resid, kde=True, ax=axes[1])
    axes[1].set_title("Residual distribution")
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "09_residuals_best_model.png", dpi=130)
    plt.close(fig)
