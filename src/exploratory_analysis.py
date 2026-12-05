"""
Exploratory Data Analysis (EDA) Module
======================================
Generates descriptive statistics, frequency distributions, statistical hypothesis
tests (SciPy), correlation matrices, and publication-ready Matplotlib/Seaborn
visualizations saved to `outputs/figures/` and `outputs/eda_summary.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"

sns.set_theme(style="whitegrid", context="notebook", palette="deep")


def _describe_numeric(df: pd.DataFrame, cols: list[str]) -> Dict[str, Dict[str, float]]:
    """Compute detailed descriptive statistics (mean, std, median, IQR, skew)."""
    out: Dict[str, Dict[str, float]] = {}
    for col in cols:
        s = df[col].dropna()
        out[col] = {
            "count": int(s.count()),
            "mean": round(float(s.mean()), 2),
            "std": round(float(s.std()), 2),
            "min": round(float(s.min()), 2),
            "q25": round(float(s.quantile(0.25)), 2),
            "median": round(float(s.median()), 2),
            "q75": round(float(s.quantile(0.75)), 2),
            "max": round(float(s.max()), 2),
            "skewness": round(float(s.skew()), 3),
        }
    return out


def run_eda(save_outputs: bool = True) -> Dict[str, Any]:
    """Run full EDA on cleaned datasets and export summary JSON + PNG charts."""
    props = pd.read_csv(OUTPUTS_DIR / "properties_cleaned.csv", parse_dates=["transaction_date"])
    sold = pd.read_csv(OUTPUTS_DIR / "sold_transactions_merged.csv", parse_dates=["transaction_date", "date_of_birth"])
    buyers = pd.read_csv(OUTPUTS_DIR / "buyers_aggregated.csv", parse_dates=["date_of_birth", "first_purchase_date", "last_purchase_date"])

    if save_outputs:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Descriptive Statistics
    prop_stats = _describe_numeric(props, ["sale_price_usd", "floor_area_sqft", "price_per_sqft"])
    buyer_stats = _describe_numeric(
        buyers,
        ["age", "units_purchased", "total_spend_usd", "avg_sale_price_usd", "avg_floor_area_sqft", "satisfaction_score"],
    )

    by_unit_cat = (
        props.groupby("unit_category")[["sale_price_usd", "floor_area_sqft", "price_per_sqft"]]
        .agg(["count", "mean", "median", "std"])
        .round(2)
    )
    by_unit_cat_dict = {
        cat: {
            f"{metric}_{stat}": float(by_unit_cat.loc[cat, (metric, stat)])
            for metric in ["sale_price_usd", "floor_area_sqft", "price_per_sqft"]
            for stat in ["count", "mean", "median", "std"]
        }
        for cat in by_unit_cat.index
    }

    by_status = (
        props.groupby("listing_status")[["sale_price_usd", "floor_area_sqft", "price_per_sqft"]]
        .agg(["count", "mean", "median"])
        .round(2)
    )
    by_status_dict = {
        st: {
            f"{metric}_{stat}": float(by_status.loc[st, (metric, stat)])
            for metric in ["sale_price_usd", "floor_area_sqft", "price_per_sqft"]
            for stat in ["count", "mean", "median"]
        }
        for st in by_status.index
    }

    # 2. Frequency Distributions
    freq_distributions = {
        "unit_category": props["unit_category"].value_counts().to_dict(),
        "listing_status": props["listing_status"].value_counts().to_dict(),
        "client_type": buyers["client_type"].value_counts().to_dict(),
        "gender": buyers["gender"].value_counts().to_dict(),
        "acquisition_purpose": buyers["acquisition_purpose"].value_counts().to_dict(),
        "loan_applied": buyers["loan_applied"].value_counts().to_dict(),
        "referral_channel": buyers["referral_channel"].value_counts().to_dict(),
        "country": buyers["country"].value_counts().to_dict(),
        "top_10_regions": buyers["region"].value_counts().head(10).to_dict(),
    }

    # 3. Statistical Hypothesis Tests
    apt_prices = props.loc[props["unit_category"] == "Apartment", "sale_price_usd"]
    off_prices = props.loc[props["unit_category"] == "Office", "sale_price_usd"]
    t_price, p_price = stats.ttest_ind(apt_prices, off_prices, equal_var=False)

    home_spend = buyers.loc[buyers["acquisition_purpose"] == "Home", "total_spend_usd"]
    inv_spend = buyers.loc[buyers["acquisition_purpose"] == "Investment", "total_spend_usd"]
    t_spend, p_spend = stats.ttest_ind(home_spend, inv_spend, equal_var=False)

    r_area_price, p_area_price = stats.pearsonr(props["floor_area_sqft"], props["sale_price_usd"])

    hypothesis_tests = {
        "apartment_vs_office_price_welch_t": {
            "apartment_mean": round(float(apt_prices.mean()), 2),
            "office_mean": round(float(off_prices.mean()), 2),
            "t_statistic": round(float(t_price), 4),
            "p_value": float(p_price),
        },
        "home_vs_investment_spend_welch_t": {
            "home_mean_spend": round(float(home_spend.mean()), 2),
            "investment_mean_spend": round(float(inv_spend.mean()), 2),
            "t_statistic": round(float(t_spend), 4),
            "p_value": float(p_spend),
        },
        "floor_area_vs_sale_price_pearson": {
            "r": round(float(r_area_price), 4),
            "p_value": float(p_area_price),
        },
    }

    # 4. Tower-level absorption summary
    tower_summary = (
        props.groupby("tower_number")
        .agg(
            total_units=("listing_id", "count"),
            sold_units=("listing_status", lambda s: int((s == "Sold").sum())),
            avg_price_usd=("sale_price_usd", "mean"),
            avg_ppsf=("price_per_sqft", "mean"),
        )
        .reset_index()
    )
    tower_summary["absorption_rate_pct"] = (
        tower_summary["sold_units"] / tower_summary["total_units"] * 100
    ).round(2)

    # 5. Correlation matrix on buyer numeric features
    corr_cols = [
        "age",
        "units_purchased",
        "total_spend_usd",
        "avg_sale_price_usd",
        "avg_floor_area_sqft",
        "avg_price_per_sqft",
        "office_unit_ratio",
        "unique_towers_bought",
        "satisfaction_score",
        "has_loan",
        "is_investment_purpose",
        "is_company",
    ]
    corr_matrix = buyers[corr_cols].corr().round(3)

    # 6. Generate Visualizations
    if save_outputs:
        # Chart 1: Price Distribution & Boxplot by Unit Category
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sns.histplot(data=props, x="sale_price_usd", hue="unit_category", bins=35, kde=True, ax=axes[0])
        axes[0].set_title("Distribution of Property Sale Prices by Category")
        axes[0].set_xlabel("Sale Price (USD)")
        axes[0].set_ylabel("Number of Listings")

        sns.boxplot(data=props, x="unit_category", y="sale_price_usd", ax=axes[1])
        axes[1].set_title("Sale Price Comparison: Apartment vs. Office")
        axes[1].set_xlabel("Unit Category")
        axes[1].set_ylabel("Sale Price (USD)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "eda_price_distribution.png", dpi=180)
        plt.close()

        # Chart 2: Scatter of Floor Area vs Sale Price
        fig, ax = plt.subplots(figsize=(9, 5.5))
        sns.scatterplot(
            data=props.sample(min(3000, len(props)), random_state=42),
            x="floor_area_sqft",
            y="sale_price_usd",
            hue="unit_category",
            alpha=0.55,
            s=30,
            ax=ax,
        )
        ax.set_title(f"Floor Area vs. Sale Price (Pearson r = {r_area_price:.3f})")
        ax.set_xlabel("Floor Area (sq. ft.)")
        ax.set_ylabel("Sale Price (USD)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "eda_price_vs_area.png", dpi=180)
        plt.close()

        # Chart 3: Tower Absorption & Average Price per SqFt
        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        sns.barplot(data=tower_summary, x="tower_number", y="absorption_rate_pct", color="#2a9d8f", ax=axes[0])
        axes[0].set_title("Tower-Level Sales Absorption Rate (%) Across Towers 1-20")
        axes[0].set_ylabel("Absorption Rate (%)")
        axes[0].set_ylim(0, 100)

        sns.barplot(data=tower_summary, x="tower_number", y="avg_ppsf", color="#264653", ax=axes[1])
        axes[1].set_title("Average Price per Sq. Ft. (USD) by Tower")
        axes[1].set_xlabel("Tower Number")
        axes[1].set_ylabel("Avg Price / Sq. Ft. (USD)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "eda_tower_performance.png", dpi=180)
        plt.close()

        # Chart 4: Buyer Demographics & Preferences
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        sns.countplot(data=buyers, x="acquisition_purpose", hue="loan_applied", ax=axes[0, 0])
        axes[0, 0].set_title("Acquisition Purpose vs. Loan Application")

        sns.countplot(data=buyers, x="client_type", hue="acquisition_purpose", ax=axes[0, 1])
        axes[0, 1].set_title("Client Type vs. Acquisition Purpose")

        sns.countplot(data=buyers, x="referral_channel", order=buyers["referral_channel"].value_counts().index, ax=axes[1, 0])
        axes[1, 0].set_title("Buyer Referral Channel Distribution")

        top_countries = buyers["country"].value_counts().head(8)
        sns.barplot(x=top_countries.values, y=top_countries.index, color="#457b9d", ax=axes[1, 1])
        axes[1, 1].set_title("Top 8 Buyer Countries")
        axes[1, 1].set_xlabel("Number of Buyers")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "eda_buyer_demographics.png", dpi=180)
        plt.close()

        # Chart 5: Correlation Heatmap
        fig, ax = plt.subplots(figsize=(11, 8.5))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
        ax.set_title("Correlation Heatmap of Buyer-Level Features")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=180)
        plt.close()

        # Chart 6: Monthly Sales Trend
        monthly = (
            sold.assign(year_month=sold["transaction_date"].dt.to_period("M").astype(str))
            .groupby("year_month", as_index=False)
            .agg(units_sold=("listing_id", "count"), total_revenue=("sale_price_usd", "sum"))
        )
        fig, ax1 = plt.subplots(figsize=(12, 5))
        ax1.plot(monthly["year_month"], monthly["units_sold"], marker="o", color="#1d3557", linewidth=2)
        ax1.set_title("Monthly Sold Units Trend (Jan 2024 - Dec 2025)")
        ax1.set_xlabel("Month")
        ax1.set_ylabel("Units Sold")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "eda_monthly_sales_trend.png", dpi=180)
        plt.close()

    eda_summary = {
        "property_descriptive_stats": prop_stats,
        "buyer_descriptive_stats": buyer_stats,
        "by_unit_category": by_unit_cat_dict,
        "by_listing_status": by_status_dict,
        "frequency_distributions": freq_distributions,
        "hypothesis_tests": hypothesis_tests,
        "tower_summary_top5_absorption": tower_summary.sort_values("absorption_rate_pct", ascending=False).head(5).to_dict(orient="records"),
        "correlation_with_total_spend": corr_matrix["total_spend_usd"].to_dict(),
    }

    if save_outputs:
        with open(OUTPUTS_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
            json.dump(eda_summary, f, indent=2)

    return eda_summary


if __name__ == "__main__":
    summary = run_eda(save_outputs=True)
    print("EDA completed successfully.")
    print(json.dumps(summary["hypothesis_tests"], indent=2))
    print("By Unit Category:", json.dumps(summary["by_unit_category"], indent=2))
