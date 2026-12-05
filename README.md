# Machine Learning Based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence

An end-to-end **Data Analytics & Unsupervised Machine Learning** system built in Python to segment real estate buyers, evaluate cluster quality, and generate observed investment profiles across property listings and client transactions.

---

## Project Structure

```text
real_estate_intelligence/
├── app.py                          # Interactive 10-section Streamlit web application
├── requirements.txt                # Python dependencies for local & Streamlit Cloud
├── README.md                       # Documentation, methodology & deployment guide
├── data/
│   ├── properties.csv              # 10,000 property listings (20 towers, Sold & Available)
│   └── clients.csv                 # 2,000 unique buyer records
├── notebooks/
│   └── analysis_walkthrough.ipynb  # Step-by-step academic walkthrough notebook
├── src/
│   ├── data_preprocessing.py       # Cleaning, validation, feature engineering & buyer aggregation
│   ├── exploratory_analysis.py     # Descriptive stats, SciPy hypothesis tests & EDA plots
│   ├── buyer_segmentation.py       # StandardScaler, Elbow/Silhouette, K-Means, Ward HC & PCA
│   ├── model_evaluation.py         # Silhouette, Davies-Bouldin, Calinski-Harabasz & ARI
│   └── investment_profiling.py     # Observed capital/tower metrics & hypothetical ROI estimator
├── models/                         # Saved scaler.joblib, kmeans_model.joblib, pca_model.joblib
├── outputs/                        # Cleaned CSVs, JSON summaries & PNG figures
└── research_paper/
    ├── research_paper.md           # Full academic manuscript (16+ sections)
    ├── generate_pdf.py             # FPDF2 compiler with embedded figures
    ├── Real_Estate_Buyer_Segmentation_Research_Paper.pdf
    └── video_presentation_script.md
```

---

## Dataset Loading Instructions

Place the two relational CSV datasets inside `data/`:
1. `data/properties.csv` — 10,000 rows (`listing_id`, `tower_number`, `transaction_date`, `unit_category`, `unit_number`, `floor_area_sqft`, `sale_price`, `listing_status`, `client_ref`)
2. `data/clients.csv` — 2,000 rows (`client_id`, `client_type`, `first_name`, `last_name`, `date_of_birth`, `gender`, `country`, `region`, `acquisition_purpose`, `satisfaction_score`, `loan_applied`, `referral_channel`)

---

## Installation & Local Execution

### 1. Clone and Set Up Virtual Environment
```bash
git clone <your-github-repo-url>
cd real_estate_intelligence
python -m venv .venv
```

Activate the environment:
- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Run the Analytics & ML Pipeline
```bash
python -m src.data_preprocessing
python -m src.exploratory_analysis
python -m src.buyer_segmentation
python -m src.model_evaluation
python -m src.investment_profiling
```

### 3. Launch the Streamlit Application Locally
```bash
streamlit run app.py
```

---

## Model Methodology & Key Results

- **Observation Unit:** Aggregated 7,305 `Sold` transactions to **2,000 independent buyer profiles** (`3–13` units/buyer, mean `3.65`).
- **Clustering Features:** `total_spend_usd`, `avg_sale_price_usd`, `units_purchased`, `avg_floor_area_sqft` (standardized via `StandardScaler`).
- **Optimal $k = 3$:** Selected via Elbow Method & Silhouette maximization (`Silhouette = 0.4233`, `Davies-Bouldin = 0.8109`, `Calinski-Harabasz = 1399.15`, `ARI vs. Ward Hierarchical = 0.5376`):
  1. **Premium Unit Buyers** (`850` buyers, `42.50%`): Avg unit price `$410,425.97`, `49.21%` of realized capital (`$1,459,252.97`/buyer).
  2. **Value-Oriented Standard Buyers** (`1,101` buyers, `55.05%`): Avg unit price `$298,758.18`, `46.06%` of realized capital (`$1,054,558.98`/buyer).
  3. **High-Volume Portfolio Buyers** (`49` buyers, `2.45%`): Avg `7.35` units/buyer, `$2,435,030.64`/buyer, `67.35%` cash-backed, `4.73%` of realized capital.

### Limitations
- K-Means assumes roughly spherical clusters in standardized Euclidean space.
- The dataset (2024–2025) does not contain observed rental income or resale prices; therefore, the interactive ROI estimator in Section 7 is strictly a user-parameterized hypothetical scenario tool, not a historical guarantee.

---

## Streamlit Community Cloud Deployment Guide

1. Push this repository (including `app.py`, `requirements.txt`, `src/`, and `data/`) to a public or private **GitHub** repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch (e.g., `main`), and set **Main file path** to `app.py`.
4. Click **Deploy**. (`app.py` automatically runs the preprocessing, EDA, and ML pipeline on first boot if `outputs/` is not committed.)

### Troubleshooting
- **`ModuleNotFoundError: No module named 'src'`**: Ensure you run `streamlit run app.py` from the repository root directory (`real_estate_intelligence/`).
- **Matplotlib cache permission warnings**: Set `MPLCONFIGDIR` to a writable folder if needed.
- **Slow first boot on Streamlit Cloud**: Commit the pre-generated `outputs/` and `models/` folders or allow ~20 seconds for initial artifact generation.
