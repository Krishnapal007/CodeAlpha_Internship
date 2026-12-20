"""Step 9 - Turn the computed numbers into plain-English business insights.

Every sentence below is built from numbers produced by the pipeline, so nothing
is hard-coded or invented. If the data changes, the insights change too.
"""
from src.config import FEATURES, SALES_UNIT, SPEND_UNIT


def build_insights(eda, impact, results_df, best_name):
    ins = []
    coefs = impact["linear_coefficients"]
    perm = impact["permutation_importance"]
    scen = impact["scenario_plus_10_percent"]
    corr = eda["correlation_with_sales"]

    # Which platform is strongest
    ranked_perm = sorted(FEATURES, key=lambda f: perm[f]["mean"], reverse=True)
    ranked_coef = sorted(FEATURES, key=lambda f: coefs[f]["coefficient"], reverse=True)
    ins.append(
        f"Model-based importance ranking (permutation importance on test data): "
        f"{' > '.join(ranked_perm)}."
    )
    ins.append(
        f"Per extra 1 {SPEND_UNIT.split()[0]} {SPEND_UNIT.split()[1]} on one platform "
        f"(others fixed), the linear model estimates the sales change as: "
        + ", ".join(f"{f} {coefs[f]['coefficient']:+.3f}" for f in ranked_coef)
        + f" ({SALES_UNIT})."
    )
    for f in FEATURES:
        c = coefs[f]
        if c["ci_includes_zero"]:
            ins.append(
                f"{f}: the 95% bootstrap interval ({c['ci_low']:+.3f} to {c['ci_high']:+.3f}) "
                f"includes zero, so once TV and Radio are accounted for, the data gives no "
                f"reliable evidence that {f} spend raises sales."
            )
        else:
            ins.append(
                f"{f}: estimated effect {c['coefficient']:+.3f} {SALES_UNIT} per +1 {SPEND_UNIT}; "
                f"95% interval {c['ci_low']:+.3f} to {c['ci_high']:+.3f} (does not include zero)."
            )

    # Correlation vs. effect (confounding)
    rn = eda["feature_feature_correlation"]["Radio_Newspaper"]
    ins.append(
        f"Newspaper has a raw correlation of {corr['Newspaper']:.2f} with Sales, but it is also "
        f"correlated with Radio ({rn:.2f}). Raw correlation can therefore overstate Newspaper's "
        f"own effect; use the model-based numbers above for budget decisions."
    )

    # +10% scenarios
    sc_sorted = sorted(FEATURES, key=lambda f: scen[f]["avg_sales_change"], reverse=True)
    ins.append(
        f"Using the {best_name} model, a +10% budget on a single platform changes average "
        f"predicted sales by: "
        + ", ".join(f"{f} {scen[f]['avg_sales_change']:+.3f}" for f in sc_sorted)
        + f" ({SALES_UNIT})."
    )
    per1k = {f: scen[f]["sales_change_per_1k_extra_spend"] for f in FEATURES
             if scen[f]["sales_change_per_1k_extra_spend"] is not None}
    if per1k:
        top = max(per1k, key=per1k.get)
        ins.append(
            f"Per extra 1k USD, the model sees the highest average return on {top} "
            f"({per1k[top]:+.3f} {SALES_UNIT}), within the range of spend observed in the data."
        )

    # Synergy
    syn = impact["synergy_check"]
    gain = syn["cv_r2_with_tv_radio_interaction"] - syn["cv_r2_without_interaction"]
    if gain > 0.02:
        ins.append(
            f"TV and Radio appear to work together: adding a TV x Radio term raises linear-model "
            f"cross-validated R2 from {syn['cv_r2_without_interaction']:.3f} to "
            f"{syn['cv_r2_with_tv_radio_interaction']:.3f}. Combined spending may pay off more than "
            f"the sum of separate spends."
        )

    # Model choice
    lin = results_df[results_df["Model"] == "Linear Regression"].iloc[0]
    best = results_df[results_df["Model"] == best_name].iloc[0]
    ins.append(
        f"Best model by cross-validated RMSE: {best_name} (test R2 {best['Test_R2']:.3f}, "
        f"test RMSE {best['Test_RMSE']:.3f} {SALES_UNIT}). Linear Regression scored test R2 "
        f"{lin['Test_R2']:.3f}."
    )

    # Allocation
    alloc = impact["budget_allocation_simulation"]
    if alloc.get("best") and alloc.get("current_mix"):
        b = alloc["best"][0]
        cur = alloc["current_mix"]
        diff = b["predicted_sales"] - cur["predicted_sales"]
        ins.append(
            f"Simulation (same average total budget of {alloc['total_budget']:.0f} {SPEND_UNIT}, "
            f"spend kept inside observed ranges): the best split found was "
            + ", ".join(f"{f} {b[f]:.0f}" for f in FEATURES)
            + f", with predicted sales {b['predicted_sales']:.2f} versus {cur['predicted_sales']:.2f} "
            f"for the average current mix ({diff:+.2f} {SALES_UNIT}). Treat this as a hypothesis to "
            f"test with a small real-world experiment, not as a guaranteed gain."
        )

    limitations = [
        "The dataset has no customer-segment column, so segment performance cannot be analysed.",
        "Platforms are the three spend columns (TV, Radio, Newspaper); there is no other platform data.",
        "Only 200 markets are available, so the test set has 40 rows and scores are somewhat noisy.",
        "Results show association in observational data, not proven cause and effect.",
        "Predictions are only reliable inside the spend ranges seen in the data.",
    ]
    return {"insights": ins, "limitations": limitations}
