"""Step 7 - Advertising impact analysis (what does the data + model say?)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score

from src.config import FEATURES, IMAGES_DIR, RANDOM_STATE, TARGET


def linear_coefficients_with_ci(df, n_boot=1000):
    """Plain linear regression in original units + 95% bootstrap interval.

    coefficient = extra sales (thousand units) for 1 extra thousand USD on that
    platform, holding the other platforms fixed.
    """
    X, y = df[FEATURES].values, df[TARGET].values
    base = LinearRegression().fit(X, y)
    rng = np.random.default_rng(RANDOM_STATE)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(df), len(df))
        boots.append(LinearRegression().fit(X[idx], y[idx]).coef_)
    boots = np.array(boots)
    out = {}
    for i, f in enumerate(FEATURES):
        lo, hi = np.percentile(boots[:, i], [2.5, 97.5])
        out[f] = {
            "coefficient": float(base.coef_[i]),
            "ci_low": float(lo),
            "ci_high": float(hi),
            "ci_includes_zero": bool(lo <= 0 <= hi),
        }
    out["_intercept"] = float(base.intercept_)
    return out


def synergy_check(df):
    """Does adding a TV x Radio interaction improve a linear model? (5-fold CV R2)"""
    cv = KFold(5, shuffle=True, random_state=RANDOM_STATE)
    X = df[FEATURES].copy()
    y = df[TARGET]
    plain = cross_val_score(LinearRegression(), X, y, cv=cv, scoring="r2").mean()
    X2 = X.copy()
    X2["TV_x_Radio"] = X["TV"] * X["Radio"]
    inter = cross_val_score(LinearRegression(), X2, y, cv=cv, scoring="r2").mean()
    return {"cv_r2_without_interaction": float(plain), "cv_r2_with_tv_radio_interaction": float(inter)}


def permutation_table(model, X_test, y_test):
    res = permutation_importance(
        model, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE, scoring="r2"
    )
    return {
        f: {"mean": float(res.importances_mean[i]), "std": float(res.importances_std[i])}
        for i, f in enumerate(FEATURES)
    }


def scenario_plus_percent(model, df, pct=10):
    """Average predicted change in sales if ONE platform's spend rises by pct%."""
    base = model.predict(df[FEATURES]).mean()
    out = {}
    for f in FEATURES:
        shifted = df[FEATURES].copy()
        shifted[f] = np.minimum(shifted[f] * (1 + pct / 100), df[f].max())
        extra_spend = float((shifted[f] - df[f]).mean())
        change = float(model.predict(shifted).mean() - base)
        out[f] = {
            "avg_extra_spend": extra_spend,
            "avg_sales_change": change,
            "sales_change_per_1k_extra_spend": change / extra_spend if extra_spend > 0 else None,
        }
    return out


def response_curves(model, df, points=40):
    """Partial dependence: average predicted sales as ONE platform varies."""
    rows = []
    for f in FEATURES:
        grid = np.linspace(df[f].min(), df[f].max(), points)
        for v in grid:
            tmp = df[FEATURES].copy()
            tmp[f] = v
            rows.append({"platform": f, "spend": float(v), "avg_predicted_sales": float(model.predict(tmp).mean())})
    return pd.DataFrame(rows)


def simulate_allocation(model, df, step=0.02, top=5):
    """Re-split the AVERAGE total budget across platforms (only inside the spend
    ranges seen in the data) and score each split with the model."""
    total = float(df[FEATURES].sum(axis=1).mean())
    lo, hi = df[FEATURES].min(), df[FEATURES].max()
    shares = np.arange(0, 1 + 1e-9, step)
    cands = []
    for s1 in shares:
        for s2 in shares:
            s3 = 1 - s1 - s2
            if s3 < -1e-9:
                continue
            alloc = np.array([s1, s2, max(s3, 0)]) * total
            if all(lo[f] <= alloc[i] <= hi[f] for i, f in enumerate(FEATURES)):
                cands.append(alloc)
    if not cands:
        return {"total_budget": total, "best": [], "current_mix": None}
    grid = pd.DataFrame(cands, columns=FEATURES)
    grid["predicted_sales"] = model.predict(grid[FEATURES])
    best = grid.sort_values("predicted_sales", ascending=False).head(top)
    current = df[FEATURES].mean().to_frame().T
    return {
        "total_budget": total,
        "current_mix": {
            **{f: float(current[f].iloc[0]) for f in FEATURES},
            "predicted_sales": float(model.predict(current)[0]),
        },
        "best": best.round(3).to_dict(orient="records"),
    }


def plot_impact(coefs, perm, curves):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    # coefficients with CI
    cdf = pd.DataFrame([{"Platform": f, **coefs[f]} for f in FEATURES])
    axes[0].errorbar(
        cdf["coefficient"], range(len(cdf)),
        xerr=[cdf["coefficient"] - cdf["ci_low"], cdf["ci_high"] - cdf["coefficient"]],
        fmt="o", capsize=5,
    )
    axes[0].axvline(0, color="red", ls="--")
    axes[0].set_yticks(range(len(cdf)))
    axes[0].set_yticklabels(cdf["Platform"])
    axes[0].set_title("Linear model: sales per +1k USD (95% bootstrap CI)")
    # permutation importance
    pdf = pd.DataFrame({"Platform": FEATURES, "Importance": [perm[f]["mean"] for f in FEATURES]})
    sns.barplot(data=pdf, x="Platform", y="Importance", ax=axes[1], hue="Platform", legend=False)
    axes[1].set_title("Permutation importance (drop in test R2)")
    # response curves, spend normalised to 0-100% of observed range
    for f in FEATURES:
        c = curves[curves["platform"] == f]
        axes[2].plot(np.linspace(0, 100, len(c)), c["avg_predicted_sales"], label=f)
    axes[2].set_xlabel("Spend as % of observed range")
    axes[2].set_ylabel("Avg predicted sales")
    axes[2].set_title("Response curves (others kept as observed)")
    axes[2].legend()
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / "10_advertising_impact.png", dpi=130)
    plt.close(fig)


def run_impact_analysis(model, df, X_test, y_test):
    coefs = linear_coefficients_with_ci(df)
    perm = permutation_table(model, X_test, y_test)
    scen = scenario_plus_percent(model, df)
    curves = response_curves(model, df)
    alloc = simulate_allocation(model, df)
    syn = synergy_check(df)
    plot_impact(coefs, perm, curves)
    return {
        "linear_coefficients": coefs,
        "permutation_importance": perm,
        "scenario_plus_10_percent": scen,
        "budget_allocation_simulation": alloc,
        "synergy_check": syn,
    }, curves
