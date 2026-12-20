"""Step 3 - Exploratory Data Analysis. Saves charts to images/."""
import matplotlib

matplotlib.use("Agg")  # no pop-up windows; works on any machine
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import FEATURES, IMAGES_DIR, TARGET

sns.set_theme(style="whitegrid")


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(IMAGES_DIR / name, dpi=130)
    plt.close(fig)


def run_eda(df: pd.DataFrame) -> dict:
    stats = {}

    # 1) Sales distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df[TARGET], kde=True, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Distribution of Sales")
    axes[0].set_xlabel("Sales (thousand units)")
    sns.boxplot(x=df[TARGET], ax=axes[1], color="#55A868")
    axes[1].set_title("Sales Boxplot")
    axes[1].set_xlabel("Sales (thousand units)")
    _save(fig, "01_sales_distribution.png")
    stats["sales_summary"] = df[TARGET].describe().round(3).to_dict()
    stats["sales_skewness"] = round(float(df[TARGET].skew()), 3)

    # 2) Spend distributions
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, col in zip(axes, FEATURES):
        sns.histplot(df[col], kde=True, ax=ax)
        ax.set_title(f"{col} spend distribution")
        ax.set_xlabel("Spend (thousand USD)")
    _save(fig, "02_spend_distributions.png")
    stats["spend_summary"] = {c: df[c].describe().round(3).to_dict() for c in FEATURES}

    # 3) Spend vs Sales scatter with trend line
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, col in zip(axes, FEATURES):
        sns.regplot(x=df[col], y=df[TARGET], ax=ax,
                    scatter_kws={"alpha": 0.6, "s": 25}, line_kws={"color": "red"})
        r = df[col].corr(df[TARGET])
        ax.set_title(f"{col} vs Sales (r = {r:.2f})")
        ax.set_xlabel(f"{col} spend (thousand USD)")
        ax.set_ylabel("Sales (thousand units)")
    _save(fig, "03_spend_vs_sales.png")

    # 4) Correlation heatmap
    corr = df[FEATURES + [TARGET]].corr()
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Matrix")
    _save(fig, "04_correlation_heatmap.png")
    stats["correlation_with_sales"] = {f: round(float(corr.loc[f, TARGET]), 4) for f in FEATURES}
    stats["feature_feature_correlation"] = {
        "TV_Radio": round(float(corr.loc["TV", "Radio"]), 4),
        "TV_Newspaper": round(float(corr.loc["TV", "Newspaper"]), 4),
        "Radio_Newspaper": round(float(corr.loc["Radio", "Newspaper"]), 4),
    }

    # 5) Compare platforms: average sales in Low / Medium / High spend groups
    tier_means = {}
    rows = []
    for col in FEATURES:
        tiers = pd.qcut(df[col], q=3, labels=["Low", "Medium", "High"])
        means = df.groupby(tiers, observed=True)[TARGET].mean()
        tier_means[col] = {k: round(float(v), 3) for k, v in means.items()}
        for tier, val in means.items():
            rows.append({"Platform": col, "Spend level": str(tier), "Average sales": val})
    tier_df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.barplot(data=tier_df, x="Platform", y="Average sales", hue="Spend level", ax=ax)
    ax.set_title("Average Sales by Platform Spend Level (tertiles)")
    ax.set_ylabel("Average sales (thousand units)")
    _save(fig, "05_platform_spend_levels.png")
    stats["avg_sales_by_spend_tier"] = tier_means

    # 6) Pairplot
    pp = sns.pairplot(df[FEATURES + [TARGET]], diag_kind="kde", plot_kws={"alpha": 0.5, "s": 20})
    pp.figure.suptitle("Pairplot of all variables", y=1.02)
    pp.figure.savefig(IMAGES_DIR / "06_pairplot.png", dpi=110, bbox_inches="tight")
    plt.close(pp.figure)

    return stats
