
"""
CodeAlpha Data Science Internship
Project: Unemployment Analysis with Python
Analysis: India Unemployment Trends and COVID-19 Impact

Run command:
streamlit run app.py
"""

import pandas as pd
import streamlit as st

import charts

from data_utils import (
    PHASE_ORDER,
    list_csv_files,
    load_clean,
    months_covered,
    monthly_average,
    phase_summary,
    state_average,
    state_phase_change
)


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Unemployment Analysis Dashboard",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# CUSTOM CSS
# ==================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(120,120,120,0.08);
        border: 1px solid rgba(120,120,120,0.25);
        padding: 14px 16px;
        border-radius: 12px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data(show_spinner=False)
def get_data(path_str):
    return load_clean(path_str)


# ==================================================
# HEADER
# ==================================================

st.title("📊 Unemployment Analysis with Python")

st.markdown(
    """
    This dashboard explores unemployment trends across Indian states,
    compares regional unemployment rates, and analyzes the impact
    of COVID-19 on unemployment.
    """
)


# ==================================================
# DATASET SELECTION
# ==================================================

files = list_csv_files()

if not files:
    st.error(
        "No CSV files found in the dataset folder. "
        "Please add your dataset and try again."
    )
    st.stop()


# ==================================================
# SIDEBAR FILTERS
# ==================================================

st.sidebar.header("Dashboard Filters")

file_names = [f.name for f in files]

chosen_name = st.sidebar.selectbox(
    "Select Dataset",
    file_names
)

chosen_path = next(
    f for f in files if f.name == chosen_name
)


# ==================================================
# LOAD DATA
# ==================================================

try:
    df_all, report = get_data(str(chosen_path))

except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()


if df_all.empty:
    st.error("No data available after cleaning.")
    st.stop()


# ==================================================
# DATE FILTER
# ==================================================

dmin = df_all["date"].min().date()
dmax = df_all["date"].max().date()

if dmin < dmax:

    date_range = st.sidebar.slider(
        "Select Date Range",
        min_value=dmin,
        max_value=dmax,
        value=(dmin, dmax)
    )

else:
    date_range = (dmin, dmax)


# ==================================================
# STATE FILTER
# ==================================================

all_states = sorted(
    df_all["state"].dropna().unique()
)

states = st.sidebar.multiselect(
    "Select States",
    all_states,
    default=all_states
)


# ==================================================
# APPLY FILTERS
# ==================================================

df = df_all[
    (df_all["date"].dt.date >= date_range[0]) &
    (df_all["date"].dt.date <= date_range[1])
]

df = df[df["state"].isin(states)]


# ==================================================
# AREA FILTER
# ==================================================

if "area" in df_all.columns:

    areas = sorted(
        df_all["area"].dropna().unique()
    )

    sel_areas = st.sidebar.multiselect(
        "Select Area",
        areas,
        default=areas
    )

    df = df[df["area"].isin(sel_areas)]


st.sidebar.caption(
    f"Total Cleaned Records: {len(df_all):,} | "
    f"Filtered Records: {len(df):,}"
)


if df.empty:
    st.warning(
        "No data available for the selected filters. "
        "Please adjust your selections."
    )
    st.stop()


# ==================================================
# KPI METRICS
# ==================================================

monthly = monthly_average(df)

peak = monthly.loc[
    monthly["avg_unemployment_rate"].idxmax()
]

low = monthly.loc[
    monthly["avg_unemployment_rate"].idxmin()
]

by_state = state_average(df)

k1, k2, k3, k4, k5 = st.columns(5)

k1.metric(
    "Average Unemployment Rate",
    f"{df['unemployment_rate'].mean():.2f}%"
)

k2.metric(
    "Peak Month",
    f"{peak['avg_unemployment_rate']:.2f}%",
    peak["date"].strftime("%b %Y"),
    delta_color="off"
)

k3.metric(
    "Lowest Month",
    f"{low['avg_unemployment_rate']:.2f}%",
    low["date"].strftime("%b %Y"),
    delta_color="off"
)

k4.metric(
    "Highest Unemployment State",
    by_state.iloc[0]["state"],
    f"{by_state.iloc[0]['avg_unemployment_rate']:.2f}%",
    delta_color="off"
)

k5.metric(
    "States | Months",
    f"{df['state'].nunique()} | {months_covered(df)}"
)

st.caption(
    "Average rate represents the simple average across selected "
    "states and months (not population-weighted)."
)


# ==================================================
# DASHBOARD NAVIGATION
# ==================================================

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📈 Trends",
        "🗺️ Regional Analysis",
        "🦠 COVID-19 Impact",
        "🗂️ Dataset"
    ]
)


# ==================================================
# TAB 1: UNEMPLOYMENT TRENDS
# ==================================================

with tab1:

    st.subheader("Unemployment Trends")

    show_states = st.checkbox(
        "Show Individual State Trends",
        value=False
    )

    st.plotly_chart(
        charts.trend_chart(
            df,
            show_states=show_states
        ),
        use_container_width=True,
        key="trends_main_chart"
    )

    st.plotly_chart(
        charts.monthly_bar_chart(df),
        use_container_width=True,
        key="trends_monthly_bar"
    )

    if "area" in df.columns:

        st.plotly_chart(
            charts.area_chart(df),
            use_container_width=True,
            key="trends_area_chart"
        )


# ==================================================
# TAB 2: REGIONAL ANALYSIS
# ==================================================

with tab2:

    st.subheader("State-wise Unemployment Analysis")

    st.plotly_chart(
        charts.state_bar_chart(df),
        use_container_width=True,
        key="regional_state_bar"
    )

    st.plotly_chart(
        charts.heatmap_chart(df),
        use_container_width=True,
        key="regional_heatmap"
    )


# ==================================================
# TAB 3: COVID-19 IMPACT ANALYSIS
# ==================================================

with tab3:

    st.subheader("COVID-19 Impact Analysis")

    st.markdown(
        """
        **Phase Definition**

        - Pre-COVID: Before March 2020
        - COVID Period: March–June 2020
        - Post-Lockdown: From July 2020 onwards

        These phases are defined in `data_utils.py`.
        """
    )

    ph = phase_summary(df)

    if ph.empty:

        st.info(
            "COVID-19 phase data is not available "
            "for the selected date range."
        )

    else:

        present = [
            p for p in PHASE_ORDER
            if p in set(ph["phase"].astype(str))
        ]

        st.write(
            f"Available phases in selected dataset: "
            f"**{', '.join(present)}**"
        )

        c1, c2 = st.columns(2)

        with c1:

            st.plotly_chart(
                charts.phase_bar_chart(ph),
                use_container_width=True,
                key="covid_phase_chart"
            )

        with c2:

            st.dataframe(
                ph.rename(
                    columns={
                        "avg_unemployment_rate": "Average Rate (%)"
                    }
                ).round(2),
                use_container_width=True
            )

        # State-wise COVID impact

        change = state_phase_change(df)

        if not change.empty:

            st.subheader(
                "State-wise Change: Pre-COVID to COVID Period"
            )

            st.plotly_chart(
                charts.state_change_chart(change),
                use_container_width=True,
                key="covid_state_change_chart"
            )

            st.dataframe(
                change.round(2),
                use_container_width=True
            )

        else:

            st.info(
                "Both Pre-COVID and COVID period data are required "
                "to display state-wise changes."
            )

    # Overall unemployment trend

    st.subheader("Overall Unemployment Trend")

    st.plotly_chart(
        charts.trend_chart(df),
        use_container_width=True,
        key="covid_trend_chart"
    )


# ==================================================
# TAB 4: DATASET
# ==================================================

with tab4:

    st.subheader("Filtered Dataset")

    show_cols = [
        c for c in df.columns
        if c not in ("year_month",)
    ]

    st.dataframe(
        df[show_cols],
        use_container_width=True
    )

    # Download CSV

    csv_bytes = df[show_cols].to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Filtered Dataset (CSV)",
        data=csv_bytes,
        file_name="filtered_unemployment_data.csv",
        mime="text/csv"
    )

    # Data Cleaning Report

    with st.expander("📋 View Data Cleaning Report"):

        st.json(report)


