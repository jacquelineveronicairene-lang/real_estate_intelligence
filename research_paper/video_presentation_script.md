# Academic Project Presentation Script
**Title:** Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

---

## 1. Project Introduction (0:00 – 0:45)
Hello everyone. Today I am presenting my Data Analytics and Machine Learning project titled *"Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence."* Using Python, Scikit-learn, SciPy, Plotly, and Streamlit, this system analyzes real estate property listings and buyer records to uncover distinct buyer segments and build empirical investment profiles.

## 2. Problem Statement (0:45 – 1:25)
In multi-tower real estate developments, managers often rely on high-level sales totals that hide *who* is buying, *why* they are buying, and *how* capital is distributed across segments. Raw data is also split across separate tables with formatting inconsistencies and repeat multi-unit buyers. Treating every transaction as an independent buyer distorts segmentation, and mixing observed metrics with unverified return claims leads to misleading investment advice.

## 3. Objectives (1:25 – 2:00)
Our four core objectives are:
1. Audit, clean, and merge property and client tables without fabricating data.
2. Conduct statistical Exploratory Data Analysis (EDA) to test pricing and buyer behavior hypotheses.
3. Segment unique buyers using standardized K-Means clustering validated with Silhouette, Davies-Bouldin, and Hierarchical Clustering.
4. Build an interactive Streamlit decision-support application with observed investment profiles and a transparent hypothetical scenario tool.

## 4. Dataset Overview (2:00 – 2:45)
We work with two relational CSV datasets:
- `properties.csv`: 10,000 property listings across 20 towers (`2024-01-01` to `2025-12-01`), covering Apartments (`8,547`) and Offices (`1,453`), with `7,305` Sold and `2,695` Available units.
- `clients.csv`: 2,000 unique clients (`1,897` Individuals, `103` Companies) across 10 countries, recording acquisition purpose (`Home` vs. `Investment`), loan application status, satisfaction score, and referral channel. Every sold listing matches a valid client, with each buyer purchasing between 3 and 13 units.

## 5. Data Preprocessing (2:45 – 3:35)
In `src/data_preprocessing.py`, we:
- Convert currency-formatted `sale_price` strings into numeric `float64` values.
- Standardize mixed-format `date_of_birth` and `transaction_date` columns.
- Verify structural missingness: all `2,695` missing `client_ref` values correspond strictly to unsold `Available` units, with zero duplicate keys.
- Engineer `price_per_sqft` and buyer `age`, and aggregate the `7,305` sold transactions to `2,000` independent buyer profiles so K-Means satisfies observation independence. We retain Tukey IQR outliers because multi-unit high-spend buyers represent a genuine market segment.

## 6. Exploratory Data Analysis (3:35 – 4:25)
Our EDA (`src/exploratory_analysis.py`) reveals:
- Total realized sales across the 7,305 sold units equal **\$2.52 billion** (`$2,520,750,960.84`).
- Floor area and sale price have a strong linear correlation (Pearson $r = 0.9603, p < 0.0001$).
- Office units command a statistically significant price premium (`$314.07/sq.ft.` vs. `$300.11/sq.ft.` for Apartments; Welch's $t = -5.41, p = 6.99 \times 10^{-8}$).
- Overall inventory absorption is `73.05%`.

## 7. K-Means Clustering Methodology (4:25 – 5:10)
We select four continuous purchasing-scale features—`total_spend_usd`, `avg_sale_price_usd`, `units_purchased`, and `avg_floor_area_sqft`—and apply `StandardScaler` so dollar magnitudes do not overpower unit counts. Sweeping $k$ from 2 to 8 using the Elbow Method and Silhouette Score identifies **$k = 3$** as optimal, and we project the clusters onto 2D PCA space for visualization.

## 8. Identified Buyer Segments (5:10 – 6:00)
Three clear segments emerge:
1. **Value-Oriented Standard Buyers** (`55.05%` of buyers): Average unit price `~$298,758`, averaging `3.54` units and contributing `46.06%` of realized capital.
2. **Premium Unit Buyers** (`42.50%` of buyers): Average unit price `~$410,426`, averaging `3.58` units and contributing **49.21%** of total capital.
3. **High-Volume Portfolio Buyers** (`2.45%` of buyers): Average **`7.35` units** and **`$2.44M`** total spend per buyer, `67.35%` cash-backed, contributing `4.73%` of capital.

## 9. Investment Profiling (6:00 – 6:45)
In `src/investment_profiling.py`, we measure observed capital deployment, tower-level absorption rates, and price-per-square-foot dispersion. Because the dataset does not include historical rental cash flows or resale prices, we strictly separate observed metrics from our interactive, user-parameterized **Hypothetical ROI Scenario Estimator**, which carries an explicit disclaimer that returns are not guaranteed.

## 10. Model Evaluation (6:45 – 7:25)
Our $k = 3$ K-Means model achieves an overall **Silhouette Score of `0.4233`** (with 98.2%–100% positive sample silhouettes per cluster), a **Davies-Bouldin Index of `0.8109`**, a **Calinski-Harabasz Index of `1,399.15`**, and an **Adjusted Rand Index of `0.5376`** against Ward Hierarchical Clustering.

## 11. Dashboard Demonstration (7:25 – 8:10)
*(Live screen walkthrough)*: Here in our 10-section Streamlit web application (`app.py`), users can filter dynamically by Unit Category, Tower Number, Buyer Segment, Acquisition Purpose, and Country, inspect KPI cards, explore interactive Plotly charts, test "what-if" ROI assumptions, and download filtered CSV reports.

## 12. Conclusion (8:10 – 8:45)
In summary, combining rigorous statistical preprocessing with buyer-level K-Means clustering transforms raw property and client logs into actionable market intelligence—highlighting the dominance of Premium Unit Buyers in total revenue and the strategic value of High-Volume Portfolio Buyers. Thank you!
