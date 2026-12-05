"""
Real Estate Market Intelligence — Streamlit Web Application
===========================================================
Interactive analytics & machine learning dashboard for Buyer Segmentation
and Investment Profiling based on K-Means clustering and statistical analysis.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.buyer_segmentation import CLUSTERING_FEATURES
from src.investment_profiling import compute_hypothetical_roi_scenario


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

st.set_page_config(
    page_title="Real Estate Market Intelligence",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner="Preparing datasets and ML models...")
def load_all_artifacts():
    """Load preprocessed datasets, clustering results, and JSON reports (auto-building if needed)."""
    required_files = [
        OUTPUTS_DIR / "properties_cleaned.csv",
        OUTPUTS_DIR / "sold_transactions_merged.csv",
        OUTPUTS_DIR / "buyers_segmented.csv",
        OUTPUTS_DIR / "preprocessing_report.json",
        OUTPUTS_DIR / "eda_summary.json",
        OUTPUTS_DIR / "segmentation_metrics.json",
        OUTPUTS_DIR / "model_evaluation.json",
        OUTPUTS_DIR / "investment_profiles.json",
    ]
    if not all(p.exists() for p in required_files):
        from src.buyer_segmentation import run_segmentation
        from src.data_preprocessing import preprocess_all
        from src.exploratory_analysis import run_eda
        from src.investment_profiling import run_investment_profiling
        from src.model_evaluation import evaluate_clustering

        preprocess_all(save_outputs=True)
        run_eda(save_outputs=True)
        run_segmentation(save_outputs=True)
        evaluate_clustering(save_outputs=True)
        run_investment_profiling(save_outputs=True)

    props = pd.read_csv(OUTPUTS_DIR / "properties_cleaned.csv", parse_dates=["transaction_date"])
    sold = pd.read_csv(OUTPUTS_DIR / "sold_transactions_merged.csv", parse_dates=["transaction_date", "date_of_birth"])
    buyers = pd.read_csv(OUTPUTS_DIR / "buyers_segmented.csv", parse_dates=["date_of_birth", "first_purchase_date", "last_purchase_date"])

    # Attach buyer segment_name & cluster_id onto sold transactions for cross-filtering
    sold = sold.merge(buyers[["client_id", "cluster_id", "segment_name"]], on="client_id", how="left")

    with open(OUTPUTS_DIR / "preprocessing_report.json", encoding="utf-8") as f:
        prep_report = json.load(f)
    with open(OUTPUTS_DIR / "eda_summary.json", encoding="utf-8") as f:
        eda_summary = json.load(f)
    with open(OUTPUTS_DIR / "segmentation_metrics.json", encoding="utf-8") as f:
        seg_metrics = json.load(f)
    with open(OUTPUTS_DIR / "model_evaluation.json", encoding="utf-8") as f:
        eval_report = json.load(f)
    with open(OUTPUTS_DIR / "investment_profiles.json", encoding="utf-8") as f:
        inv_profiles = json.load(f)

    return props, sold, buyers, prep_report, eda_summary, seg_metrics, eval_report, inv_profiles


props_df, sold_df, buyers_df, prep_report, eda_summary, seg_metrics, eval_report, inv_profiles = load_all_artifacts()

# ---------------- Sidebar Navigation & Global Filters ----------------
st.sidebar.title("🏢 Real Estate Intelligence")
st.sidebar.caption("Buyer Segmentation & Investment Profiling")

SECTIONS = [
    "1. Home / Project Overview",
    "2. Dataset Overview",
    "3. Data Preprocessing",
    "4. Exploratory Data Analysis",
    "5. Buyer Segmentation",
    "6. Cluster Analysis",
    "7. Investment Profiling",
    "8. Model Evaluation",
    "9. Key Findings and Recommendations",
    "10. Conclusion",
]
selected_section = st.sidebar.radio("Navigate Section", SECTIONS)

st.sidebar.markdown("---")
st.sidebar.subheader("Interactive Filters")

all_categories = sorted(props_df["unit_category"].unique().tolist())
sel_categories = st.sidebar.multiselect("Unit Category", all_categories, default=all_categories)

all_towers = sorted(props_df["tower_number"].unique().tolist())
sel_towers = st.sidebar.multiselect("Tower Number", all_towers, default=all_towers)

all_segments = sorted(buyers_df["segment_name"].unique().tolist())
sel_segments = st.sidebar.multiselect("Buyer Segment", all_segments, default=all_segments)

all_purposes = sorted(buyers_df["acquisition_purpose"].unique().tolist())
sel_purposes = st.sidebar.multiselect("Acquisition Purpose", all_purposes, default=all_purposes)

all_countries = sorted(buyers_df["country"].unique().tolist())
sel_countries = st.sidebar.multiselect("Buyer Country", all_countries, default=all_countries)

# Apply filters safely
filt_props = props_df[
    props_df["unit_category"].isin(sel_categories or all_categories)
    & props_df["tower_number"].isin(sel_towers or all_towers)
]
filt_buyers = buyers_df[
    buyers_df["segment_name"].isin(sel_segments or all_segments)
    & buyers_df["acquisition_purpose"].isin(sel_purposes or all_purposes)
    & buyers_df["country"].isin(sel_countries or all_countries)
]
filt_sold = sold_df[
    sold_df["unit_category"].isin(sel_categories or all_categories)
    & sold_df["tower_number"].isin(sel_towers or all_towers)
    & sold_df["segment_name"].isin(sel_segments or all_segments)
    & sold_df["acquisition_purpose"].isin(sel_purposes or all_purposes)
    & sold_df["country"].isin(sel_countries or all_countries)
]

# ---------------- Helper: Top KPI Row ----------------
def render_top_kpis():
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filtered Listings", f"{len(filt_props):,}", f"{(filt_props['listing_status']=='Sold').mean()*100:.1f}% Sold" if len(filt_props) else "0% Sold")
    c2.metric("Filtered Sold Volume", f"${filt_sold['sale_price_usd'].sum()/1e6:,.2f}M" if len(filt_sold) else "$0.00M", f"{len(filt_sold):,} Sold Units")
    c3.metric("Filtered Buyers", f"{len(filt_buyers):,}", f"Avg {filt_buyers['units_purchased'].mean():.2f} units" if len(filt_buyers) else "0 units")
    c4.metric("Avg Price / Sq. Ft.", f"${filt_props['price_per_sqft'].mean():,.2f}" if len(filt_props) else "$0.00", f"Median ${filt_props['sale_price_usd'].median():,.0f}" if len(filt_props) else "$0")


# ---------------- Sections ----------------
if selected_section == "1. Home / Project Overview":
    st.title("Machine Learning Based Buyer Segmentation and Investment Profiling")
    st.caption("Real Estate Market Intelligence System | Python, Scikit-Learn, SciPy, Plotly & Streamlit")
    render_top_kpis()

    st.markdown(
        """
        ### Project Purpose
        This interactive analytics and machine learning system investigates **10,000 property listings** across
        **20 residential/commercial towers** and **2,000 unique buyers** to uncover distinct buyer segments
        and generate data-driven investment profiles.

        ### Analytical Workflow
        1. **Data Preprocessing**: Currency string parsing, mixed-format date standardization, structural missingness validation, and buyer-level aggregation (`2,000` independent buyer observations).
        2. **Exploratory Data Analysis (EDA)**: Descriptive statistics, Welch's *t*-tests, Pearson correlations, and tower absorption analytics.
        3. **Unsupervised ML Segmentation**: Standardized **K-Means Clustering** ($k=3$ selected via Elbow Method, Silhouette Score = `0.4233`, Davies-Bouldin = `0.8109`), validated against **Hierarchical Clustering (Ward)** and visualized via **2D PCA**.
        4. **Investment Profiling**: Observed capital deployment, tower absorption liquidity, price-per-sqft dispersion, and a transparent hypothetical ROI scenario estimator.
        """
    )

elif selected_section == "2. Dataset Overview":
    st.title("2. Dataset Overview")
    render_top_kpis()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Properties Dataset (`properties.csv`)")
        st.write(f"**Shape:** {prep_report['raw_audit']['properties_shape'][0]:,} rows × {prep_report['raw_audit']['properties_shape'][1]} columns")
        st.dataframe(filt_props.head(50), width="stretch")
    with col2:
        st.subheader("Buyers Dataset (`clients.csv` + Aggregated Features)")
        st.write(f"**Raw Shape:** {prep_report['raw_audit']['clients_shape'][0]:,} rows × {prep_report['raw_audit']['clients_shape'][1]} columns | **Aggregated:** {len(buyers_df):,} × {buyers_df.shape[1]}")
        st.dataframe(filt_buyers.head(50), width="stretch")

    d1, d2 = st.columns(2)
    d1.download_button("Download Filtered Sold Transactions (CSV)", filt_sold.to_csv(index=False), "filtered_sold_transactions.csv", "text/csv")
    d2.download_button("Download Filtered Segmented Buyers (CSV)", filt_buyers.to_csv(index=False), "filtered_segmented_buyers.csv", "text/csv")

elif selected_section == "3. Data Preprocessing":
    st.title("3. Data Preprocessing & Quality Audit")
    c1, c2, c3 = st.columns(3)
    c1.metric("Exact Duplicates (Both Tables)", "0", "100% Unique Keys")
    c2.metric("Sold Rows Missing `client_ref`", str(prep_report["consistency_checks"]["sold_missing_client_ref"]), "100% Referential Integrity")
    c3.metric("Unmatched `client_ref` Joins", str(prep_report["consistency_checks"]["unmatched_sold_client_refs"]), "2,000 / 2,000 Matched")

    st.subheader("Key Preprocessing Decisions")
    for idx, dec in enumerate(prep_report["preprocessing_decisions"], 1):
        st.markdown(f"**{idx}.** {dec}")

    st.subheader("Tukey IQR Outlier Audit (Retained as Genuine Market Behavior)")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Property-Level IQR Summary**")
        st.dataframe(pd.DataFrame(prep_report["iqr_outliers_properties"]).T, width="stretch")
    with col_b:
        st.markdown("**Buyer-Level IQR Summary**")
        st.dataframe(pd.DataFrame(prep_report["iqr_outliers_buyers"]).T, width="stretch")

elif selected_section == "4. Exploratory Data Analysis":
    st.title("4. Exploratory Data Analysis (EDA)")
    render_top_kpis()

    tab1, tab2, tab3, tab4 = st.tabs(["Price & Area", "Tower Performance", "Buyer Demographics", "Statistical Tests & Correlations"])

    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(filt_props, x="sale_price_usd", color="unit_category", nbins=35, marginal="box", title="Sale Price Distribution by Unit Category")
            st.plotly_chart(fig, width="stretch")
        with c2:
            sample_p = filt_props.sample(min(2500, len(filt_props)), random_state=42) if len(filt_props) else filt_props
            fig2 = px.scatter(sample_p, x="floor_area_sqft", y="sale_price_usd", color="unit_category", opacity=0.65, title="Floor Area vs. Sale Price (USD)")
            st.plotly_chart(fig2, width="stretch")

    with tab2:
        t_agg = (
            filt_props.groupby("tower_number", as_index=False)
            .agg(total=("listing_id", "count"), sold=("listing_status", lambda s: int((s == "Sold").sum())), avg_ppsf=("price_per_sqft", "mean"))
        )
        t_agg["absorption_pct"] = (t_agg["sold"] / t_agg["total"] * 100).round(2)
        fig_t = px.bar(t_agg, x="tower_number", y="absorption_pct", color="avg_ppsf", title="Tower Absorption Rate (%) & Avg Price/SqFt", labels={"tower_number": "Tower", "absorption_pct": "Absorption Rate (%)"})
        st.plotly_chart(fig_t, width="stretch")

    with tab3:
        c1, c2 = st.columns(2)
        with c1:
            fig_c = px.bar(filt_buyers["country"].value_counts().reset_index(), x="country", y="count", title="Buyer Count by Country")
            st.plotly_chart(fig_c, width="stretch")
        with c2:
            fig_r = px.histogram(filt_buyers, x="acquisition_purpose", color="loan_applied", barmode="group", title="Acquisition Purpose vs. Loan Application")
            st.plotly_chart(fig_r, width="stretch")

    with tab4:
        st.subheader("SciPy Hypothesis Tests (Full Dataset)")
        st.json(eda_summary["hypothesis_tests"])
        corr_cols = ["age", "units_purchased", "total_spend_usd", "avg_sale_price_usd", "avg_floor_area_sqft", "office_unit_ratio", "has_loan", "is_investment_purpose", "satisfaction_score"]
        corr_df = filt_buyers[corr_cols].corr().round(2) if len(filt_buyers) > 2 else pd.DataFrame()
        if not corr_df.empty:
            fig_hm = px.imshow(corr_df, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Buyer Feature Correlation Heatmap")
            st.plotly_chart(fig_hm, width="stretch")

elif selected_section == "5. Buyer Segmentation":
    st.title("5. Buyer Segmentation (K-Means, Hierarchical & PCA)")
    st.markdown(f"**Clustering Features Used:** `{', '.join(CLUSTERING_FEATURES)}` (standardized via `StandardScaler`).")

    k_df = pd.DataFrame(seg_metrics["k_evaluation"])
    c1, c2 = st.columns(2)
    with c1:
        fig_e = px.line(k_df, x="k", y="inertia", markers=True, title="Elbow Method: Inertia (WCSS) vs. k")
        fig_e.add_vline(x=seg_metrics["optimal_k"], line_dash="dash", line_color="red")
        st.plotly_chart(fig_e, width="stretch")
    with c2:
        fig_s = px.line(k_df, x="k", y="silhouette_score", markers=True, title="Silhouette Score vs. k")
        fig_s.add_vline(x=seg_metrics["optimal_k"], line_dash="dash", line_color="red")
        st.plotly_chart(fig_s, width="stretch")

    var_exp = sum(seg_metrics["pca_explained_variance_ratio"]) * 100
    fig_pca = px.scatter(
        filt_buyers,
        x="pca_1",
        y="pca_2",
        color="segment_name",
        hover_data=["client_id", "units_purchased", "total_spend_usd", "avg_sale_price_usd", "country"],
        title=f"2D PCA Projection of Buyer Segments (Total Variance Explained: {var_exp:.1f}%)",
        opacity=0.75,
    )
    st.plotly_chart(fig_pca, width="stretch")

elif selected_section == "6. Cluster Analysis":
    st.title("6. Cluster Analysis & Segment Profiles")
    render_top_kpis()

    if len(filt_buyers):
        prof = (
            filt_buyers.groupby("segment_name", as_index=False)
            .agg(
                buyers=("client_id", "count"),
                avg_units=("units_purchased", "mean"),
                avg_total_spend_usd=("total_spend_usd", "mean"),
                avg_unit_price_usd=("avg_sale_price_usd", "mean"),
                avg_floor_area_sqft=("avg_floor_area_sqft", "mean"),
                office_share_pct=("office_unit_ratio", lambda s: s.mean() * 100),
                loan_pct=("has_loan", lambda s: s.mean() * 100),
                investment_pct=("is_investment_purpose", lambda s: s.mean() * 100),
                avg_satisfaction=("satisfaction_score", "mean"),
            )
            .round(2)
        )
        st.dataframe(prof, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fig_b1 = px.box(filt_buyers, x="segment_name", y="total_spend_usd", color="segment_name", title="Total Buyer Spend Distribution by Segment")
            st.plotly_chart(fig_b1, width="stretch")
        with c2:
            fig_b2 = px.box(filt_buyers, x="segment_name", y="avg_sale_price_usd", color="segment_name", title="Average Unit Price by Segment")
            st.plotly_chart(fig_b2, width="stretch")

        st.download_button("Download Cluster Profile Summary (CSV)", prof.to_csv(index=False), "cluster_profiles_summary.csv", "text/csv")

elif selected_section == "7. Investment Profiling":
    st.title("7. Investment Profiling")
    st.info(inv_profiles["note"])

    st.subheader("Observed Segment Capital Deployment")
    seg_inv_df = pd.DataFrame(inv_profiles["segment_profiles"])
    st.dataframe(seg_inv_df, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig_cap = px.pie(seg_inv_df, names="segment_name", values="total_capital_usd", title="Realized Capital Share by Buyer Segment")
        st.plotly_chart(fig_cap, width="stretch")
    with c2:
        tower_df = pd.DataFrame(inv_profiles["tower_profiles"])
        fig_tw = px.scatter(
            tower_df,
            x="avg_ppsf",
            y="absorption_rate_pct",
            size="realized_revenue_usd",
            color="office_share_pct",
            text="tower_number",
            title="Tower Investment Matrix: Price/SqFt vs. Absorption Rate (%)",
        )
        st.plotly_chart(fig_tw, width="stretch")

    st.markdown("---")
    st.subheader("Interactive Hypothetical ROI Scenario Estimator (User-Parameterized)")
    st.warning("Disclaimer: The historical dataset does not contain observed rental income or resale prices. Outputs below are purely hypothetical projections based on your slider inputs, NOT guaranteed returns.")

    s1, s2, s3 = st.columns(3)
    default_price = float(filt_props["sale_price_usd"].mean()) if len(filt_props) else 344375.0
    sim_price = s1.number_input("Property Purchase Price (USD)", min_value=50000.0, max_value=5000000.0, value=round(default_price, 2), step=10000.0)
    sim_yield = s2.slider("Assumed Gross Rental Yield (%/yr)", 1.0, 12.0, 5.5, 0.25)
    sim_cost = s3.slider("Assumed Operating Cost (%/yr)", 0.0, 5.0, 1.2, 0.2)

    s4, s5, s6 = st.columns(3)
    sim_apprec = s4.slider("Assumed Price Appreciation (%/yr)", -5.0, 12.0, 3.5, 0.25)
    sim_years = s5.slider("Holding Horizon (Years)", 1, 20, 5, 1)
    sim_cash = s6.slider("Cash Equity Share (%)", 20, 100, 100, 5)

    sim_res = compute_hypothetical_roi_scenario(sim_price, sim_yield, sim_cost, sim_apprec, sim_years, float(sim_cash))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Hypothetical Net Rent / Yr", f"${sim_res['annual_net_rent_usd']:,.2f}")
    m2.metric(f"Projected Value (Yr {sim_years})", f"${sim_res['projected_future_value_usd']:,.2f}")
    m3.metric("Total Projected Gain", f"${sim_res['total_projected_gain_usd']:,.2f}")
    m4.metric("Projected ROI on Equity", f"{sim_res['projected_roi_on_equity_pct']:.2f}%")

elif selected_section == "8. Model Evaluation":
    st.title("8. Model Evaluation & Validation")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Silhouette Score", f"{eval_report['overall_silhouette_score']:.4f}")
    c2.metric("Davies-Bouldin Index", f"{eval_report['davies_bouldin_index']:.4f}")
    c3.metric("Calinski-Harabasz Index", f"{eval_report['calinski_harabasz_index']:,.2f}")
    c4.metric("ARI vs. Hierarchical (Ward)", f"{eval_report['ari_kmeans_vs_hierarchical']:.4f}")

    st.subheader("Per-Cluster Quality Breakdown")
    st.dataframe(pd.DataFrame(eval_report["per_cluster_metrics"]), width="stretch")

    st.subheader("Inter-Centroid Euclidean Distances (Standardized Space)")
    st.dataframe(pd.DataFrame(eval_report["inter_centroid_distances"]), width="stretch")

    sil_img = OUTPUTS_DIR / "figures" / "model_silhouette_plot.png"
    if sil_img.exists():
        st.image(str(sil_img), caption="Sample-Level Silhouette Widths Across Clusters", width="stretch")

    st.subheader("Model Limitations")
    for lim in eval_report["limitations"]:
        st.markdown(f"- {lim}")

elif selected_section == "9. Key Findings and Recommendations":
    st.title("9. Key Findings and Strategic Recommendations")
    st.markdown(
        """
        ### Key Analytical Findings
        1. **Strong Price-Area Linearity ($r = 0.9603, p < 0.0001$)**: Floor area is the dominant driver of property price; **Office** units command a statistically significant premium ($314.07/sq.ft. vs. $300.11/sq.ft. for Apartments, Welch's $t = -5.41, p = 6.99 \\times 10^{-8}$).
        2. **Three Distinct Buyer Segments ($k=3$, Silhouette = `0.4233`)**:
           - **Value-Oriented Standard Buyers** (`55.05%` of buyers, `46.06%` of capital): Avg unit price `$298,758`, ~`3.54` units/buyer.
           - **Premium Unit Buyers** (`42.50%` of buyers, `49.21%` of capital): Avg unit price `$410,426`, ~`3.58` units/buyer — nearly half of all realized revenue.
           - **High-Volume Portfolio Buyers** (`2.45%` of buyers, `4.73%` of capital): Avg `7.35` units/buyer, `$2.44M` avg total spend, `67.35%` cash-backed.
        3. **Broad Tower Absorption (`73.05%` overall)**: Office units show slightly higher absorption (`74.33%`) than Apartments (`72.83%`).

        ### Actionable Recommendations
        - **VIP Portfolio Desk**: Dedicate bulk-pricing and multi-tower allocation packages to the `2.45%` High-Volume Portfolio Buyers who deploy `$2.44M+` per client.
        - **Premium Unit Positioning**: Emphasize larger floor-area inventory and Office spaces for Premium Unit Buyers driving `49.21%` of revenue.
        - **Financing Partnerships**: Since ~`37%` of Value-Oriented and Premium buyers apply for loans, targeted mortgage/financing incentives can accelerate conversion of the `2,695` remaining Available units.
        """
    )

elif selected_section == "10. Conclusion":
    st.title("10. Conclusion")
    st.markdown(
        """
        This project demonstrates an end-to-end, statistically grounded Machine Learning pipeline for real estate
        buyer segmentation and investment profiling. By aggregating 7,305 sold transactions to 2,000 independent
        buyer profiles and applying standardized K-Means clustering ($k=3$), the system uncovers clear, actionable
        segments validated across Silhouette (`0.4233`), Davies-Bouldin (`0.8109`), and Hierarchical clustering
        agreement (`ARI = 0.5376`).

        Future extensions incorporating longitudinal resale prices, actual rental cash flows, and macroeconomic
        interest-rate series would enable supervised predictive modeling of realized ROI.
        """
    )
