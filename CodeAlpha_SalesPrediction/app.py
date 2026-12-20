"""Streamlit app - Sales Prediction (CodeAlpha Internship Task 4).

Run with:   streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

from src import config as C
from src.predict import (load_metadata, load_model, out_of_range_warnings,
                         predict_sales)

st.set_page_config(page_title="Sales Prediction", page_icon=":chart_with_upwards_trend:", layout="wide")


# ----------------------------------------------------------------- loading
@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def read_csv(path):
    return pd.read_csv(path)


def show_image(name, caption=None):
    path = C.IMAGES_DIR / name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Image {name} not found. Run 'python run_pipeline.py'.")


try:
    model = get_model()
    meta = load_metadata()
    comparison = read_csv(C.METRICS_PATH)
    clean_df = read_csv(C.CLEAN_DATA_PATH)
    impact = read_json(C.IMPACT_PATH)
    insights = read_json(C.INSIGHTS_PATH)
    eda = read_json(C.EDA_PATH)
    curves = read_csv(C.CURVES_PATH)
    test_preds = read_csv(C.PREDICTIONS_PATH)
except FileNotFoundError as err:
    st.error(f"{err}\n\nOpen a terminal in the project folder and run:  python run_pipeline.py")
    st.stop()

FEATURES = meta["features"]
RANGES = meta["feature_ranges"]
best_row = comparison[comparison["Model"] == meta["best_model"]].iloc[0]

# ----------------------------------------------------------------- sidebar
st.sidebar.title("Sales Prediction")
page = st.sidebar.radio(
    "Go to",
    ["Predict Sales", "Model Performance", "Data Explorer", "Advertising Impact", "Business Insights"],
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Model in use: **{meta['best_model']}**")
st.sidebar.caption(f"Test R2: {best_row['Test_R2']:.3f} | Test RMSE: {best_row['Test_RMSE']:.3f}")
st.sidebar.caption(f"Spend unit: {meta['spend_unit']}  \nSales unit: {meta['sales_unit']}")

# ----------------------------------------------------------------- pages
if page == "Predict Sales":
    st.title("Predict Sales from Advertising Budgets")
    cols = st.columns(3)
    budgets = {}
    for col, f in zip(cols, FEATURES):
        r = RANGES[f]
        budgets[f] = col.number_input(
            f"{f} budget ({meta['spend_unit']})",
            min_value=0.0,
            max_value=float(round(r["max"] * 2)),
            value=float(round(r["mean"], 1)),
            step=1.0,
            help=f"Range in training data: {r['min']:.1f} to {r['max']:.1f}",
        )

    for msg in out_of_range_warnings(budgets, RANGES):
        st.warning(msg)

    try:
        pred = predict_sales(model, budgets["TV"], budgets["Radio"], budgets["Newspaper"])
    except ValueError as err:
        st.error(str(err))
        st.stop()

    total = sum(budgets.values())
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Predicted sales ({meta['sales_unit']})", f"{pred:.2f}")
    m2.metric(f"Total budget ({meta['spend_unit']})", f"{total:.1f}")
    m3.metric("Vs. average sales in data", f"{pred - meta['sales_mean']:+.2f}",
              help=f"Average sales in the dataset: {meta['sales_mean']:.2f}")
    st.caption(
        f"Typical error on unseen data: about +/- {best_row['Test_RMSE']:.2f} {meta['sales_unit']} (test RMSE). "
        f"Estimated range: {max(pred - best_row['Test_RMSE'], 0):.2f} to {pred + best_row['Test_RMSE']:.2f}."
    )

    st.subheader("What-if: change one platform, keep the others")
    channel = st.selectbox("Platform to vary", FEATURES)
    r = RANGES[channel]
    grid = pd.Series(
        [r["min"] + i * (r["max"] - r["min"]) / 40 for i in range(41)], name=f"{channel} budget"
    )
    sweep = []
    for v in grid:
        vals = dict(budgets)
        vals[channel] = float(v)
        sweep.append(predict_sales(model, vals["TV"], vals["Radio"], vals["Newspaper"]))
    chart_df = pd.DataFrame({f"{channel} budget": grid, "Predicted sales": sweep}).set_index(f"{channel} budget")
    st.line_chart(chart_df)

    st.subheader("What-if: +10% on each platform")
    rows = []
    for f in FEATURES:
        vals = dict(budgets)
        vals[f] = vals[f] * 1.1
        p2 = predict_sales(model, vals["TV"], vals["Radio"], vals["Newspaper"])
        rows.append({"Platform": f, "Extra budget": round(budgets[f] * 0.1, 2),
                     "New predicted sales": round(p2, 3), "Change in sales": round(p2 - pred, 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

elif page == "Model Performance":
    st.title("Model Performance")
    st.write(
        f"Four models were tuned with {C.CV_FOLDS}-fold cross-validation on the training data "
        f"({meta['train_rows']} rows) and scored on a held-out test set ({meta['test_rows']} rows). "
        f"The best model is picked by cross-validated RMSE."
    )
    st.success(f"Best model: **{meta['best_model']}**")
    show = comparison.drop(columns=["Best_Params"]).copy()
    st.dataframe(show.style.format({c: "{:.4f}" for c in show.columns if c != "Model"}),
                 hide_index=True, width="stretch")
    st.caption("Train R2 much higher than Test R2 signals overfitting; with only 200 rows, scores can vary with the split.")
    with st.expander("Best hyper-parameters"):
        st.dataframe(comparison[["Model", "Best_Params"]], hide_index=True, width="stretch")
    c1, c2 = st.columns(2)
    c1.bar_chart(comparison.set_index("Model")[["Test_R2"]])
    c2.bar_chart(comparison.set_index("Model")[["Test_RMSE", "Test_MAE"]])
    show_image("07_model_comparison.png")
    show_image("08_actual_vs_predicted.png")
    show_image("09_residuals_best_model.png")
    st.subheader("Test-set predictions (best model)")
    st.dataframe(test_preds.round(3), hide_index=True, width="stretch")

elif page == "Data Explorer":
    st.title("Data Explorer")
    d = meta["dataset_info"]
    st.markdown(f"**Dataset:** {d['name']}  \n**Source:** {d['source']}  \n{d['unit_note']}")
    st.table(pd.DataFrame({"Column": list(d["columns"].keys()), "Meaning": list(d["columns"].values())}))
    st.subheader("Data limitations")
    for item in d["limitations"]:
        st.write(f"- {item}")
    st.caption(d["alternative_for_segments"])

    st.subheader("Preview and statistics")
    st.dataframe(clean_df.head(20), width="stretch")
    st.dataframe(clean_df.describe().round(3), width="stretch")

    st.subheader("Interactive scatter: spend vs sales")
    x = st.selectbox("Platform (x-axis)", FEATURES)
    st.scatter_chart(clean_df, x=x, y="Sales")

    st.subheader("Average sales by spend level")
    tiers = eda["avg_sales_by_spend_tier"]
    tier_df = pd.DataFrame(tiers).reindex(["Low", "Medium", "High"])
    st.bar_chart(tier_df)

    st.subheader("EDA charts")
    for name in ["01_sales_distribution.png", "03_spend_vs_sales.png",
                 "04_correlation_heatmap.png", "05_platform_spend_levels.png"]:
        show_image(name)

elif page == "Advertising Impact":
    st.title("Advertising Impact Analysis")
    st.warning("These are patterns in observational data, not proof of cause and effect.")
    st.subheader("Linear model: extra sales per +1 thousand USD (others fixed)")
    coefs = impact["linear_coefficients"]
    ctab = pd.DataFrame(
        [{"Platform": f, "Effect": coefs[f]["coefficient"], "95% CI low": coefs[f]["ci_low"],
          "95% CI high": coefs[f]["ci_high"],
          "Reliably above zero?": "No" if coefs[f]["ci_includes_zero"] else "Yes"} for f in FEATURES]
    )
    st.dataframe(ctab.style.format({c: "{:.4f}" for c in ["Effect", "95% CI low", "95% CI high"]}),
                 hide_index=True, width="stretch")

    st.subheader("Permutation importance (best model, test data)")
    perm = impact["permutation_importance"]
    st.bar_chart(pd.DataFrame({"Importance (drop in R2)": {f: perm[f]["mean"] for f in FEATURES}}))

    st.subheader("Response curves (average predicted sales as one platform changes)")
    pivot = curves.pivot(index="spend", columns="platform", values="avg_predicted_sales")
    choice = st.multiselect("Platforms", FEATURES, default=FEATURES)
    if choice:
        for f in choice:
            st.markdown(f"**{f}**")
            st.line_chart(curves[curves["platform"] == f].set_index("spend")["avg_predicted_sales"])

    st.subheader("Scenario: +10% budget on one platform")
    scen = impact["scenario_plus_10_percent"]
    st.dataframe(pd.DataFrame(scen).T.rename(columns={
        "avg_extra_spend": "Avg extra spend", "avg_sales_change": "Avg sales change",
        "sales_change_per_1k_extra_spend": "Sales change per +1k USD"}).round(4), width="stretch")

    st.subheader("Budget re-allocation simulation")
    alloc = impact["budget_allocation_simulation"]
    if alloc.get("best"):
        st.write(f"Same total budget ({alloc['total_budget']:.0f} {meta['spend_unit']}), spend kept inside observed ranges.")
        cur = alloc["current_mix"]
        st.write(f"Average current mix: " + ", ".join(f"{f} {cur[f]:.1f}" for f in FEATURES)
                 + f" -> predicted sales {cur['predicted_sales']:.2f}")
        st.dataframe(pd.DataFrame(alloc["best"]).round(2), hide_index=True, width="stretch")
        st.caption("This is a model-based what-if, not a guarantee. Validate with a small real test.")
    show_image("10_advertising_impact.png")

else:
    st.title("Business Insights")
    st.caption("Generated automatically from the computed results, not written by hand.")
    for line in insights["insights"]:
        st.markdown(f"- {line}")
    st.subheader("Limitations")
    for line in insights["limitations"]:
        st.markdown(f"- {line}")
