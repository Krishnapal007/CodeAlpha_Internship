"""
charts.py
Plotly charts (interactive). Dashboard aur notebook dono use karte hain.
"""
import pandas as pd
import plotly.express as px

from data_utils import COVID_START, POST_START, PHASE_ORDER, state_average, state_month_matrix, monthly_average

TEMPLATE = "plotly_white"


def _shade_covid(fig, df):
    """Chart par COVID period ko shade karta hai (sirf agar data us range mein hai)."""
    dmin, dmax = df["date"].min(), df["date"].max()
    if dmax >= COVID_START:
        x0 = max(COVID_START, dmin)
        x1 = min(POST_START, dmax) if dmax >= POST_START else dmax
        fig.add_vrect(x0=x0, x1=x1, fillcolor="red", opacity=0.08, line_width=0,
                      annotation_text="COVID period", annotation_position="top left")
    return fig


def trend_chart(df: pd.DataFrame, show_states: bool = False):
    monthly = monthly_average(df)
    if show_states:
        fig = px.line(df, x="date", y="unemployment_rate", color="state", template=TEMPLATE,
                      labels={"unemployment_rate": "Unemployment rate (%)", "date": "Date"})
    else:
        fig = px.line(monthly, x="date", y="avg_unemployment_rate", markers=True, template=TEMPLATE,
                      labels={"avg_unemployment_rate": "Avg unemployment rate (%)", "date": "Date"})
    fig.update_layout(title="Unemployment Rate Trend", hovermode="x unified")
    return _shade_covid(fig, df)


def state_bar_chart(df: pd.DataFrame, top_n: int = 0):
    s = state_average(df)
    if top_n:
        s = s.head(top_n)
    fig = px.bar(s.sort_values("avg_unemployment_rate"), x="avg_unemployment_rate", y="state",
                 orientation="h", template=TEMPLATE, color="avg_unemployment_rate",
                 color_continuous_scale="Reds",
                 labels={"avg_unemployment_rate": "Avg unemployment rate (%)", "state": "State"})
    fig.update_layout(title="Average Unemployment Rate by State", coloraxis_showscale=False,
                      height=max(400, 22 * len(s) + 120))
    return fig


def heatmap_chart(df: pd.DataFrame):
    m = state_month_matrix(df)
    fig = px.imshow(m, aspect="auto", color_continuous_scale="YlOrRd", template=TEMPLATE,
                    labels=dict(x="Month", y="State", color="Rate (%)"))
    fig.update_layout(title="State vs Month Unemployment Rate (%)", height=max(400, 22 * len(m) + 150))
    return fig


def monthly_bar_chart(df: pd.DataFrame):
    monthly = monthly_average(df)
    fig = px.bar(monthly, x="date", y="avg_unemployment_rate", template=TEMPLATE,
                 labels={"avg_unemployment_rate": "Avg unemployment rate (%)", "date": "Month"})
    fig.update_layout(title="Monthly Average Unemployment Rate")
    return fig


def phase_bar_chart(phase_df: pd.DataFrame):
    fig = px.bar(phase_df, x="phase", y="avg_unemployment_rate", template=TEMPLATE, text_auto=".2f",
                 category_orders={"phase": PHASE_ORDER},
                 labels={"avg_unemployment_rate": "Avg unemployment rate (%)", "phase": "Phase"})
    fig.update_layout(title="Average Unemployment Rate by COVID Phase")
    return fig


def state_change_chart(change_df: pd.DataFrame, top_n: int = 10):
    d = change_df.reset_index().head(top_n)
    fig = px.bar(d.sort_values("change_pp"), x="change_pp", y="state", orientation="h", template=TEMPLATE,
                 labels={"change_pp": "Change (percentage points)", "state": "State"})
    fig.update_layout(title=f"Top {top_n} States by Change: Pre-COVID to COVID period")
    return fig


def area_chart(df: pd.DataFrame):
    a = df.groupby(["date", "area"], as_index=False)["unemployment_rate"].mean()
    fig = px.line(a, x="date", y="unemployment_rate", color="area", template=TEMPLATE,
                  labels={"unemployment_rate": "Avg unemployment rate (%)", "date": "Date"})
    fig.update_layout(title="Urban vs Rural Unemployment Rate")
    return _shade_covid(fig, df)
