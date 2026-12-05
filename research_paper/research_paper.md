# Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

**Note:** *This academic manuscript is an original research project report prepared for postgraduate coursework and portfolio demonstration. It has not been submitted to, peer-reviewed by, or published in any academic journal.*

---

## Abstract
Real estate markets exhibit substantial heterogeneity in property pricing, unit preferences, financing behavior, and multi-unit capital deployment. Traditional aggregate reporting often obscures distinct buyer archetypes, limiting the precision of inventory allocation and investment profiling. This study develops an end-to-end machine learning and statistical analytics framework applied to a relational real estate dataset comprising 10,000 property listings across 20 towers (`properties.csv`) and 2,000 unique buyers (`clients.csv`), linked via 7,305 completed transactions totaling \$2,520,750,960.84 in realized sales. After currency normalization, mixed-format date parsing, structural missingness verification, and buyer-level aggregation, standardized K-Means clustering ($k = 3$) is selected via the Elbow Method, Silhouette Score (`0.4233`), and Davies-Bouldin Index (`0.8109`), and cross-validated against Ward Hierarchical Clustering (`ARI = 0.5376`). Three actionable buyer segments emerge: *Value-Oriented Standard Buyers* (55.05% of buyers; 46.06% of capital), *Premium Unit Buyers* (42.50% of buyers; 49.21% of capital), and *High-Volume Portfolio Buyers* (2.45% of buyers; 4.73% of capital, averaging 7.35 units and \$2.44M per buyer). Observed investment indicators—including tower absorption rates, price-per-square-foot dispersion, and cash-buyer ratios—are integrated into an interactive Streamlit decision-support system alongside a clearly demarcated hypothetical ROI scenario estimator.

## Keywords
Real Estate Analytics, Buyer Segmentation, K-Means Clustering, Principal Component Analysis, Investment Profiling, Unsupervised Machine Learning, Market Intelligence

---

## 1. Introduction
Urban residential and commercial real estate developments involve large capital commitments, long sales cycles, and diverse buyer motivations ranging from primary residence acquisition to multi-unit portfolio investment. Understanding who buys which units, at what ticket sizes, and with what financing structure enables developers and analysts to align pricing, inventory mix, and investor outreach with empirical demand.

## 2. Background
In multi-tower real estate projects, inventory spans heterogeneous unit types (such as residential apartments and commercial offices) and wide floor-area ranges. Classical real estate pricing theory—notably Rosen's (1974) hedonic pricing framework—models property value as a function of structural attributes such as floor area and unit type. However, hedonic price modeling alone does not group buyers into behaviorally coherent segments. Unsupervised machine learning, particularly centroid-based clustering, complements statistical analysis by uncovering latent buyer archetypes directly from purchasing behavior.

## 3. Problem Statement
Raw real estate transaction logs and client registries are typically stored in separate relational tables with formatting inconsistencies (currency strings, mixed date formats, and structurally missing buyer references on unsold inventory). Without a unified analytical pipeline:
1. Unsold vs. sold inventory absorption across towers and unit categories remains opaque.
2. Repeat multi-unit buyers cannot be distinguished from single-ticket buyers if clustering is performed naively at the transaction row level rather than the unique buyer level.
3. Investment profiling risks conflating observed historical metrics with unverified return projections.

## 4. Research Objectives
1. Audit, clean, and integrate the property listing (`properties.csv`) and client (`clients.csv`) datasets without fabricating or distorting observations.
2. Conduct statistical Exploratory Data Analysis (EDA) using descriptive statistics, Welch's *t*-tests, and Pearson correlation analysis.
3. Segment the 2,000 unique buyers using standardized K-Means clustering, selecting optimal $k$ via Elbow Inertia, Silhouette Score, and Davies-Bouldin Index, and validating against Hierarchical Clustering and 2D PCA.
4. Construct an observed investment profiling framework across segments, towers, unit categories, and buyer geographies, strictly separating historical facts from hypothetical scenario estimates.
5. Deploy an interactive Streamlit web application for dynamic exploration.

## 5. Literature Review
- **Hedonic Pricing in Real Estate:** Rosen (1974) established that differentiated goods such as housing are valued for their utility-bearing attributes (e.g., floor area, unit type, location/tower).
- **K-Means Clustering:** MacQueen (1967) introduced K-Means as a scalable vector-quantization method minimizing within-cluster sum of squares (WCSS).
- **Hierarchical Clustering:** Ward (1963) formulated minimum-variance agglomerative clustering, providing a non-centroid baseline to assess cluster stability.
- **Cluster Validation:** Rousseeuw (1987) introduced the Silhouette coefficient measuring intra-cluster cohesion relative to nearest-cluster separation, while Davies and Bouldin (1979) defined a ratio of within-cluster scatter to between-cluster separation.
- **Dimensionality Reduction:** Pearson (1901) and Jolliffe (2002) formalized Principal Component Analysis (PCA) for orthogonal projection and visualization of multivariate clusters.
- **Software Ecosystem:** Pedregosa et al. (2011) standardized these algorithms in Scikit-learn, enabling reproducible pipelines.

## 6. Dataset Description
The empirical analysis uses two relational CSV files:
- **`properties.csv`** (10,000 rows × 9 columns): `listing_id`, `tower_number` (1–20), `transaction_date` (`2024-01-01` to `2025-12-01`), `unit_category` (`Apartment`: 8,547; `Office`: 1,453), `unit_number`, `floor_area_sqft` (410.71–1,957.16 sq.ft.), `sale_price` (`$97,402.80`–`$736,652.27`), `listing_status` (`Sold`: 7,305; `Available`: 2,695), and `client_ref`.
- **`clients.csv`** (2,000 rows × 12 columns): `client_id` (`C0001`–`C2000`), `client_type` (`Individual`: 1,897; `Company`: 103), `first_name`, `last_name`, `date_of_birth` (`1931-02-13` to `2000-12-19`), `gender` (`M`: 1,012; `F`: 988), `country` (10 countries; USA = 1,538), `region`, `acquisition_purpose` (`Home`: 1,385; `Investment`: 615), `satisfaction_score` (1–5), `loan_applied` (`No`: 1,264; `Yes`: 736), and `referral_channel` (`Website`: 1,103; `Agency`: 705; `Client`: 192).

All 7,305 `Sold` listings matched 100% of the 2,000 clients in `clients.csv` (3 to 13 units purchased per client; mean = 3.65).

## 7. Research Methodology
The pipeline follows five modular stages (`src/`):
1. `data_preprocessing.py`: Cleaning, validation, feature engineering, and buyer-level aggregation.
2. `exploratory_analysis.py`: Descriptive statistics, hypothesis testing, and visualizations.
3. `buyer_segmentation.py`: Feature scaling, $k$-sweep ($k = 2 \dots 8$), K-Means, Ward Hierarchical Clustering, and 2D PCA.
4. `model_evaluation.py`: Silhouette, Davies-Bouldin, Calinski-Harabasz, and ARI validation.
5. `investment_profiling.py`: Observed capital deployment, tower absorption, and hypothetical scenario calculator.

## 8. Data Preprocessing
Key preprocessing actions included:
1. Converting formatted `sale_price` strings into `float64` (`sale_price_usd`).
2. Parsing mixed-format dates (`MM-DD-YYYY` and `MM/DD/YYYY`) using `pd.to_datetime(..., format='mixed')`.
3. Confirming structural missingness: all 2,695 missing `client_ref` values correspond strictly to `Available` listings (0 `Sold` rows missing `client_ref`; 0 duplicate keys).
4. Engineering `price_per_sqft`, `transaction_year`, `transaction_month`, `transaction_quarter`, and buyer `age` (as of `2025-12-01`).
5. Aggregating the 7,305 sold transactions to 2,000 unique buyer rows so K-Means satisfies observation independence.
6. Retaining Tukey IQR outliers (e.g., 43 high-spend buyers above \$2,067,077.70 and 51 high-volume buyers above 5.5 units) because they represent genuine multi-unit portfolio buyers.

## 9. Exploratory Data Analysis
- **Price-Area Relationship:** Floor area and sale price exhibit a strong positive linear correlation (Pearson $r = 0.9603, p < 0.0001$).
- **Unit Category Comparison:** `Office` units average \$362,465.22 (\$314.07/sq.ft.) versus \$341,299.27 (\$300.11/sq.ft.) for `Apartment` units; Welch's *t*-test confirms this difference is statistically significant ($t = -5.4126, p = 6.99 \times 10^{-8}$).
- **Acquisition Purpose Spend:** Welch's *t*-test shows no statistically significant difference in total buyer spend between `Home` (\$1,263,587.55) and `Investment` (\$1,253,141.79) buyers ($t = 0.5939, p = 0.5527$).
- **Market Absorption:** Overall absorption across the 10,000 listings is 73.05% (74.33% for `Office`, 72.83% for `Apartment`).

## 10. Buyer Segmentation Methodology
Four continuous purchasing-scale features were selected for Euclidean K-Means clustering: `total_spend_usd`, `avg_sale_price_usd`, `units_purchased`, and `avg_floor_area_sqft`. Each feature was standardized via `StandardScaler` ($z$-score normalization) so dollar magnitudes do not dominate unit counts. Demographic and categorical attributes (`office_unit_ratio`, `has_loan`, `is_investment_purpose`, `country`, `age`) were reserved for post-hoc profiling to avoid diluting Euclidean geometry with orthogonal binary planes.

## 11. Investment Profiling Methodology
Investment profiling relies exclusively on observed transaction and inventory variables: realized capital deployed, capital share (%), average ticket size, tower absorption rate ($\text{Sold} / \text{Total}$), price-per-sq.ft. dispersion (Coefficient of Variation), cash-buyer share (`1 - has_loan`), and stated investment intent. Because the source datasets do not record historical rental cash flows or resale prices, rental yield and appreciation are excluded from observed metrics and provided solely inside a user-parameterized hypothetical estimator in the dashboard.

## 12. Results and Discussion
Evaluating $k \in \{2, \dots, 8\}$ identified $k = 3$ as the optimal parsimonious solution (Silhouette = `0.4233`, Davies-Bouldin = `0.8109`, Calinski-Harabasz = `1,399.15`):
1. **Cluster 0 — Premium Unit Buyers** ($n = 850$, 42.50% of buyers): Average unit price \$410,425.97, average total spend \$1,459,252.97, averaging 3.58 units. They contribute **49.21%** of total realized capital.
2. **Cluster 1 — Value-Oriented Standard Buyers** ($n = 1,101$, 55.05% of buyers): Average unit price \$298,758.18, average total spend \$1,054,558.98, averaging 3.54 units. They contribute **46.06%** of realized capital.
3. **Cluster 2 — High-Volume Portfolio Buyers** ($n = 49$, 2.45% of buyers): Average **7.35 units** per buyer and **\$2,435,030.64** total spend (avg unit price \$334,389.57), with the highest cash-buyer share (67.35%) and highest investment intent (34.69%), contributing **4.73%** of total capital.

## 13. Model Evaluation
- **Overall Silhouette Score:** `0.4233` (Cluster 0: `0.3829`, 98.24% positive; Cluster 1: `0.4517`, 100.0% positive; Cluster 2: `0.4883`, 100.0% positive).
- **Davies-Bouldin Index:** `0.8109` (< 1.0, indicating compact, well-separated clusters).
- **Cross-Method Agreement:** Adjusted Rand Index against Ward Hierarchical Clustering is `0.5376`.

## 14. Limitations
1. K-Means assumes roughly spherical clusters in standardized Euclidean space.
2. The dataset spans 2024–2025 without observed rental yields, operating expenses, or resale prices, precluding supervised ROI validation.
3. Stated `acquisition_purpose` and `loan_applied` are recorded at the client level rather than per individual unit transaction.

## 15. Conclusion
This study establishes a reproducible, statistically validated framework for real estate buyer segmentation and investment profiling. Aggregating transaction records to the unique buyer level enables K-Means ($k = 3$) to cleanly separate Value-Oriented, Premium, and High-Volume Portfolio buyers, providing actionable intelligence for pricing, inventory allocation, and financing partnerships.

## 16. References
1. Davies, D. L., & Bouldin, D. W. (1979). A cluster separation measure. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-1(2), 224–227.
2. Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
3. MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proceedings of the Fifth Berkeley Symposium on Mathematical Statistics and Probability*, 1(14), 281–297.
4. Pearson, K. (1901). On lines and planes of closest fit to systems of points in space. *The London, Edinburgh, and Dublin Philosophical Magazine and Journal of Science*, 2(11), 559–572.
5. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
6. Rosen, S. (1974). Hedonic prices and implicit markets: Product differentiation in pure competition. *Journal of Political Economy*, 82(1), 34–55.
7. Rousseeuw, P. J. (1987). Silhouettes: A graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics*, 20, 53–65.
8. Ward, J. H., Jr. (1963). Hierarchical grouping to optimize an objective function. *Journal of the American Statistical Association*, 58(301), 236–244.
