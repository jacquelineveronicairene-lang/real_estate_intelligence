"""
Investment Profiling Module
===========================
Computes observed investment-relevant indicators across buyer segments,
towers (1-20), unit categories (Apartment vs. Office), and buyer geographies
using ONLY variables actually present in the dataset.

Also provides a clearly labeled, user-parameterized hypothetical ROI scenario
calculator for interactive exploration in Streamlit, with explicit distinction
between observed historical transaction metrics and hypothetical projections.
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"


def compute_hypothetical_roi_scenario(
    purchase_price_usd: float,
    annual_gross_rental_yield_pct: float = 5.5,
    annual_operating_cost_pct: float = 1.2,
    annual_appreciation_pct: float = 3.5,
    holding_years: int = 5,
    cash_purchase_pct: float = 100.0,
) -> Dict[str, Any]:
    """
    Transparent, user-parameterized HYPOTHETICAL scenario estimator.
    Because `properties.csv` and `clients.csv` do not contain observed rental
    income or resale transactions, this function must NEVER be presented as
    historical fact or guaranteed returns.
    """
    net_yield_pct = max(0.0, annual_gross_rental_yield_pct - annual_operating_cost_pct)
    annual_net_rent = purchase_price_usd * (net_yield_pct / 100.0)
    cumulative_net_rent = annual_net_rent * holding_years

    projected_future_value = purchase_price_usd * ((1.0 + annual_appreciation_pct / 100.0) ** holding_years)
    projected_capital_gain = projected_future_value - purchase_price_usd
    total_projected_gain = cumulative_net_rent + projected_capital_gain

    initial_equity = purchase_price_usd * (cash_purchase_pct / 100.0)
    roi_on_price_pct = (total_projected_gain / purchase_price_usd) * 100.0 if purchase_price_usd > 0 else 0.0
    roi_on_equity_pct = (total_projected_gain / initial_equity) * 100.0 if initial_equity > 0 else 0.0

    return {
        "is_hypothetical_projection": True,
        "disclaimer": (
            "Hypothetical scenario estimate based on user-supplied assumptions. "
            "The source dataset does not record historical rents or resale prices; returns are not guaranteed."
        ),
        "purchase_price_usd": round(purchase_price_usd, 2),
        "holding_years": int(holding_years),
        "net_rental_yield_pct": round(net_yield_pct, 2),
        "annual_net_rent_usd": round(annual_net_rent, 2),
        "cumulative_net_rent_usd": round(cumulative_net_rent, 2),
        "projected_future_value_usd": round(projected_future_value, 2),
        "projected_capital_gain_usd": round(projected_capital_gain, 2),
        "total_projected_gain_usd": round(total_projected_gain, 2),
        "projected_roi_on_price_pct": round(roi_on_price_pct, 2),
        "projected_roi_on_equity_pct": round(roi_on_equity_pct, 2),
    }


def run_investment_profiling(save_outputs: bool = True) -> Dict[str, Any]:
    """Generate observed investment profiles from cleaned & segmented datasets."""
    props = pd.read_csv(OUTPUTS_DIR / "properties_cleaned.csv")
    sold = pd.read_csv(OUTPUTS_DIR / "sold_transactions_merged.csv")
    buyers = pd.read_csv(OUTPUTS_DIR / "buyers_segmented.csv")

    total_realized_revenue = float(sold["sale_price_usd"].sum())

    # 1. Segment-level observed investment profile
    seg_profile = (
        buyers.groupby(["cluster_id", "segment_name"])
        .agg(
            buyer_count=("client_id", "count"),
            total_capital_usd=("total_spend_usd", "sum"),
            avg_capital_per_buyer_usd=("total_spend_usd", "mean"),
            avg_unit_price_usd=("avg_sale_price_usd", "mean"),
            avg_price_per_sqft=("avg_price_per_sqft", "mean"),
            avg_units_per_buyer=("units_purchased", "mean"),
            avg_towers_diversified=("unique_towers_bought", "mean"),
            office_allocation_pct=("office_unit_ratio", lambda s: float(s.mean() * 100)),
            cash_buyer_pct=("has_loan", lambda s: float((1.0 - s.mean()) * 100)),
            investment_intent_pct=("is_investment_purpose", lambda s: float(s.mean() * 100)),
            corporate_buyer_pct=("is_company", lambda s: float(s.mean() * 100)),
            avg_satisfaction=("satisfaction_score", "mean"),
        )
        .reset_index()
    )
    seg_profile["capital_share_pct"] = (seg_profile["total_capital_usd"] / total_realized_revenue * 100).round(2)
    for col in [
        "total_capital_usd",
        "avg_capital_per_buyer_usd",
        "avg_unit_price_usd",
        "avg_price_per_sqft",
        "avg_units_per_buyer",
        "avg_towers_diversified",
        "office_allocation_pct",
        "cash_buyer_pct",
        "investment_intent_pct",
        "corporate_buyer_pct",
        "avg_satisfaction",
    ]:
        seg_profile[col] = seg_profile[col].round(2)

    # 2. Tower-level investment & liquidity profile (Towers 1-20)
    tower_prof = (
        props.groupby("tower_number")
        .agg(
            total_units=("listing_id", "count"),
            sold_units=("listing_status", lambda s: int((s == "Sold").sum())),
            available_units=("listing_status", lambda s: int((s == "Available").sum())),
            realized_revenue_usd=("sale_price_usd", lambda s: float(s[props.loc[s.index, "listing_status"] == "Sold"].sum())),
            available_inventory_usd=("sale_price_usd", lambda s: float(s[props.loc[s.index, "listing_status"] == "Available"].sum())),
            avg_price_usd=("sale_price_usd", "mean"),
            avg_ppsf=("price_per_sqft", "mean"),
            std_ppsf=("price_per_sqft", "std"),
            office_share_pct=("unit_category", lambda s: float((s == "Office").mean() * 100)),
        )
        .reset_index()
    )
    tower_prof["absorption_rate_pct"] = (tower_prof["sold_units"] / tower_prof["total_units"] * 100).round(2)
    tower_prof["ppsf_cv_pct"] = (tower_prof["std_ppsf"] / tower_prof["avg_ppsf"] * 100).round(2)
    for col in ["realized_revenue_usd", "available_inventory_usd", "avg_price_usd", "avg_ppsf", "std_ppsf", "office_share_pct"]:
        tower_prof[col] = tower_prof[col].round(2)

    # 3. Unit category investment profile
    cat_prof = (
        props.groupby("unit_category")
        .agg(
            total_units=("listing_id", "count"),
            sold_units=("listing_status", lambda s: int((s == "Sold").sum())),
            avg_price_usd=("sale_price_usd", "mean"),
            median_price_usd=("sale_price_usd", "median"),
            avg_ppsf=("price_per_sqft", "mean"),
            std_ppsf=("price_per_sqft", "std"),
            realized_revenue_usd=("sale_price_usd", lambda s: float(s[props.loc[s.index, "listing_status"] == "Sold"].sum())),
        )
        .reset_index()
    )
    cat_prof["absorption_rate_pct"] = (cat_prof["sold_units"] / cat_prof["total_units"] * 100).round(2)
    cat_prof["ppsf_cv_pct"] = (cat_prof["std_ppsf"] / cat_prof["avg_ppsf"] * 100).round(2)
    for col in ["avg_price_usd", "median_price_usd", "avg_ppsf", "std_ppsf", "realized_revenue_usd"]:
        cat_prof[col] = cat_prof[col].round(2)

    # 4. Geographic buyer capital deployment (by country)
    geo_prof = (
        buyers.groupby("country")
        .agg(
            buyer_count=("client_id", "count"),
            total_capital_usd=("total_spend_usd", "sum"),
            avg_capital_usd=("total_spend_usd", "mean"),
            loan_pct=("has_loan", lambda s: float(s.mean() * 100)),
            investment_intent_pct=("is_investment_purpose", lambda s: float(s.mean() * 100)),
        )
        .reset_index()
        .sort_values("total_capital_usd", ascending=False)
    )
    geo_prof["capital_share_pct"] = (geo_prof["total_capital_usd"] / total_realized_revenue * 100).round(2)
    for col in ["total_capital_usd", "avg_capital_usd", "loan_pct", "investment_intent_pct"]:
        geo_prof[col] = geo_prof[col].round(2)

    if save_outputs:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        # Plot 1: Capital Share & Avg Ticket Size by Buyer Segment
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 5))
        sns.barplot(data=seg_profile, x="segment_name", y="capital_share_pct", palette="viridis", ax=axes[0])
        axes[0].set_title("Share of Total Realized Capital (%) by Buyer Segment")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("Capital Share (%)")
        axes[0].tick_params(axis="x", rotation=15)

        sns.barplot(data=seg_profile, x="segment_name", y="avg_capital_per_buyer_usd", palette="magma", ax=axes[1])
        axes[1].set_title("Average Total Capital Deployed per Buyer (USD)")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Avg Capital per Buyer (USD)")
        axes[1].tick_params(axis="x", rotation=15)
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "investment_segment_capital.png", dpi=180)
        plt.close()

        # Plot 2: Tower Liquidity (Absorption Rate) vs. Avg Price per SqFt
        fig, ax = plt.subplots(figsize=(9.5, 6))
        sns.scatterplot(
            data=tower_prof,
            x="avg_ppsf",
            y="absorption_rate_pct",
            size="realized_revenue_usd",
            sizes=(80, 420),
            hue="office_share_pct",
            palette="coolwarm",
            ax=ax,
        )
        for _, r in tower_prof.iterrows():
            ax.text(r["avg_ppsf"] + 0.12, r["absorption_rate_pct"] + 0.25, f"T{int(r['tower_number'])}", fontsize=8.5)
        ax.set_title("Tower Investment Matrix: Avg Price/SqFt vs. Sales Absorption Rate")
        ax.set_xlabel("Average Price per Sq. Ft. (USD)")
        ax.set_ylabel("Sales Absorption Rate (%)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "investment_tower_matrix.png", dpi=180)
        plt.close()

    payload = {
        "total_realized_revenue_usd": round(total_realized_revenue, 2),
        "segment_profiles": seg_profile.to_dict(orient="records"),
        "tower_profiles": tower_prof.to_dict(orient="records"),
        "unit_category_profiles": cat_prof.to_dict(orient="records"),
        "country_profiles": geo_prof.to_dict(orient="records"),
        "note": (
            "All metrics above are strictly observed from properties.csv and clients.csv. "
            "Rental yield, appreciation, and ROI are not present in the historical dataset and "
            "are only modeled as transparent hypothetical scenarios in the interactive application."
        ),
    }

    if save_outputs:
        with open(OUTPUTS_DIR / "investment_profiles.json", "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    return payload


if __name__ == "__main__":
    res = run_investment_profiling(save_outputs=True)
    print("Investment profiling completed successfully.")
    print("Total Realized Revenue (USD):", f"${res['total_realized_revenue_usd']:,.2f}")
    print("\nSegment Investment Summary:")
    print(pd.DataFrame(res["segment_profiles"])[["segment_name", "buyer_count", "capital_share_pct", "avg_capital_per_buyer_usd", "cash_buyer_pct", "investment_intent_pct"]].to_string(index=False))
    print("\nUnit Category Summary:")
    print(pd.DataFrame(res["unit_category_profiles"]).to_string(index=False))
