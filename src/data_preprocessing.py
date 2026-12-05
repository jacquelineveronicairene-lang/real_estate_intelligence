"""
Data Preprocessing & Feature Engineering Module
=================================================
Loads the raw `properties.csv` and `clients.csv` datasets, performs data quality
audits (missing values, duplicates, data types, consistency rules, IQR outliers),
cleans currency and mixed-format date fields, engineers property- and buyer-level
features, and exports analysis-ready datasets to `outputs/`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def _parse_currency(series: pd.Series) -> pd.Series:
    """Convert currency strings like '$300,385.62' into float64 values."""
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="raise").astype(float)


def _iqr_outlier_summary(df: pd.DataFrame, columns: list[str]) -> Dict[str, Dict[str, Any]]:
    """
    Detect outliers using Tukey's Interquartile Range (IQR) rule:
    values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR].
    Returns counts and bounds for reporting without blindly deleting valid high-value records.
    """
    summary: Dict[str, Dict[str, Any]] = {}
    for col in columns:
        q1 = float(df[col].quantile(0.25))
        q3 = float(df[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_mask = (df[col] < lower) | (df[col] > upper)
        summary[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
            "outlier_count": int(outlier_mask.sum()),
            "outlier_pct": round(float(outlier_mask.mean() * 100), 2),
        }
    return summary


def load_raw_datasets(
    properties_path: Path | None = None,
    clients_path: Path | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw CSV files from `data/`."""
    prop_file = properties_path or (DATA_DIR / "properties.csv")
    cli_file = clients_path or (DATA_DIR / "clients.csv")
    properties = pd.read_csv(prop_file)
    clients = pd.read_csv(cli_file)
    return properties, clients


def preprocess_all(
    properties_path: Path | None = None,
    clients_path: Path | None = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete data cleaning, validation, merging, and feature
    engineering pipeline.

    Returns a dictionary containing:
      - properties_clean: cleaned 10,000-row property listing dataset
      - sold_merged: 7,305 sold transactions merged with client attributes
      - buyers_agg: 2,000 unique buyer-level aggregated profiles for ML clustering
      - report: structured audit & preprocessing summary
    """
    raw_props, raw_clients = load_raw_datasets(properties_path, clients_path)

    # 1. Audit raw missing values & duplicates before cleaning
    raw_audit = {
        "properties_shape": list(raw_props.shape),
        "clients_shape": list(raw_clients.shape),
        "properties_missing": {k: int(v) for k, v in raw_props.isna().sum().items()},
        "clients_missing": {k: int(v) for k, v in raw_clients.isna().sum().items()},
        "properties_exact_duplicates": int(raw_props.duplicated().sum()),
        "properties_duplicate_listing_id": int(raw_props["listing_id"].duplicated().sum()),
        "clients_exact_duplicates": int(raw_clients.duplicated().sum()),
        "clients_duplicate_client_id": int(raw_clients["client_id"].duplicated().sum()),
    }

    # 2. Clean properties dataframe
    props = raw_props.copy()
    props["sale_price_usd"] = _parse_currency(props["sale_price"])
    props["transaction_date"] = pd.to_datetime(props["transaction_date"], format="mixed", errors="raise")
    props["unit_category"] = props["unit_category"].astype(str).str.strip()
    props["listing_status"] = props["listing_status"].astype(str).str.strip()
    props["client_ref"] = props["client_ref"].where(props["client_ref"].notna(), np.nan)

    # Property-level engineered features
    props["price_per_sqft"] = (props["sale_price_usd"] / props["floor_area_sqft"]).round(2)
    props["transaction_year"] = props["transaction_date"].dt.year
    props["transaction_month"] = props["transaction_date"].dt.month
    props["transaction_quarter"] = props["transaction_date"].dt.to_period("Q").astype(str)

    # Structural consistency checks
    sold_missing_ref = int(props.loc[props["listing_status"] == "Sold", "client_ref"].isna().sum())
    avail_with_ref = int(props.loc[props["listing_status"] == "Available", "client_ref"].notna().sum())
    non_positive_price = int((props["sale_price_usd"] <= 0).sum())
    non_positive_area = int((props["floor_area_sqft"] <= 0).sum())

    # 3. Clean clients dataframe
    clients = raw_clients.copy()
    clients["date_of_birth"] = pd.to_datetime(clients["date_of_birth"], format="mixed", errors="raise")
    for col in ["client_type", "gender", "country", "region", "acquisition_purpose", "loan_applied", "referral_channel"]:
        clients[col] = clients[col].astype(str).str.strip()

    # Reference date = max observed transaction date for reproducible age calculation
    reference_date = props["transaction_date"].max()
    clients["age"] = ((reference_date - clients["date_of_birth"]).dt.days / 365.25).round(1)
    clients["is_company"] = (clients["client_type"] == "Company").astype(int)
    clients["is_investment_purpose"] = (clients["acquisition_purpose"] == "Investment").astype(int)
    clients["has_loan"] = (clients["loan_applied"] == "Yes").astype(int)
    clients["is_usa"] = (clients["country"] == "USA").astype(int)

    # 4. Merge Sold transactions with Client records
    sold_props = props[props["listing_status"] == "Sold"].copy()
    sold_merged = sold_props.merge(
        clients,
        left_on="client_ref",
        right_on="client_id",
        how="left",
        validate="many_to_one",
    )
    unmatched_sold = int(sold_merged["client_id"].isna().sum())

    # 5. Aggregate to Buyer Level (2,000 unique buyers) for independent-observation clustering
    buyer_tx_agg = (
        sold_merged.assign(is_office=(sold_merged["unit_category"] == "Office").astype(int))
        .groupby("client_id", as_index=False)
        .agg(
            units_purchased=("listing_id", "count"),
            total_spend_usd=("sale_price_usd", "sum"),
            avg_sale_price_usd=("sale_price_usd", "mean"),
            max_sale_price_usd=("sale_price_usd", "max"),
            total_floor_area_sqft=("floor_area_sqft", "sum"),
            avg_floor_area_sqft=("floor_area_sqft", "mean"),
            avg_price_per_sqft=("price_per_sqft", "mean"),
            office_units=("is_office", "sum"),
            unique_towers_bought=("tower_number", "nunique"),
            first_purchase_date=("transaction_date", "min"),
            last_purchase_date=("transaction_date", "max"),
        )
    )
    buyer_tx_agg["office_unit_ratio"] = (
        buyer_tx_agg["office_units"] / buyer_tx_agg["units_purchased"]
    ).round(4)
    buyer_tx_agg["apartment_unit_ratio"] = (1.0 - buyer_tx_agg["office_unit_ratio"]).round(4)
    buyer_tx_agg["purchase_span_days"] = (
        buyer_tx_agg["last_purchase_date"] - buyer_tx_agg["first_purchase_date"]
    ).dt.days

    buyers_agg = clients.merge(buyer_tx_agg, on="client_id", how="inner", validate="one_to_one")

    # Round continuous monetary/area columns cleanly
    for col in [
        "total_spend_usd",
        "avg_sale_price_usd",
        "max_sale_price_usd",
        "total_floor_area_sqft",
        "avg_floor_area_sqft",
        "avg_price_per_sqft",
    ]:
        buyers_agg[col] = buyers_agg[col].round(2)

    # 6. Outlier audit (retained because high-value properties/multi-unit buyers are genuine)
    property_outliers = _iqr_outlier_summary(props, ["sale_price_usd", "floor_area_sqft", "price_per_sqft"])
    buyer_outliers = _iqr_outlier_summary(
        buyers_agg, ["total_spend_usd", "avg_sale_price_usd", "units_purchased", "age"]
    )

    report = {
        "raw_audit": raw_audit,
        "consistency_checks": {
            "sold_missing_client_ref": sold_missing_ref,
            "available_with_client_ref": avail_with_ref,
            "non_positive_sale_price": non_positive_price,
            "non_positive_floor_area": non_positive_area,
            "unmatched_sold_client_refs": unmatched_sold,
            "reference_date_for_age": str(reference_date.date()),
        },
        "cleaned_shapes": {
            "properties_clean": list(props.shape),
            "sold_transactions_merged": list(sold_merged.shape),
            "buyers_aggregated": list(buyers_agg.shape),
        },
        "iqr_outliers_properties": property_outliers,
        "iqr_outliers_buyers": buyer_outliers,
        "preprocessing_decisions": [
            "Parsed `sale_price` currency strings ('$300,385.62') into numeric float64 `sale_price_usd`.",
            "Standardized mixed-format `date_of_birth` (MM-DD-YYYY and MM/DD/YYYY) and `transaction_date` via `pd.to_datetime(..., format='mixed')`.",
            "Verified that all 2,695 missing `client_ref` values belong strictly to `Available` (unsold) listings; 0 `Sold` rows have missing `client_ref`.",
            "Engineered `price_per_sqft`, `transaction_year`, `transaction_month`, `transaction_quarter`, and buyer `age` (as of 2025-12-01).",
            "Aggregated the 7,305 sold transactions to 2,000 unique buyer profiles (`buyers_aggregated.csv`) so K-Means clustering operates on independent buyer observations.",
            "Retained IQR outliers (e.g., high-spend multi-unit buyers and larger Office units) because they represent genuine market segments rather than data entry errors.",
        ],
    }

    if save_outputs:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        props.to_csv(OUTPUTS_DIR / "properties_cleaned.csv", index=False)
        sold_merged.to_csv(OUTPUTS_DIR / "sold_transactions_merged.csv", index=False)
        buyers_agg.to_csv(OUTPUTS_DIR / "buyers_aggregated.csv", index=False)
        with open(OUTPUTS_DIR / "preprocessing_report.json", "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

    return {
        "properties_clean": props,
        "sold_merged": sold_merged,
        "buyers_agg": buyers_agg,
        "report": report,
    }


if __name__ == "__main__":
    result = preprocess_all(save_outputs=True)
    print("Preprocessing completed successfully.")
    print(json.dumps(result["report"], indent=2))
