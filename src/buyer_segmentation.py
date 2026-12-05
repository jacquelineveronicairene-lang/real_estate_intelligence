"""
Buyer Segmentation Module (K-Means, Hierarchical Clustering & PCA)
==================================================================
Performs feature selection, StandardScaler normalization, Elbow Method &
Silhouette-based optimal k selection, K-Means clustering, Agglomerative
Hierarchical comparison, and 2D PCA visualization on the 2,000 unique buyers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

# Core continuous purchasing & scale features for Euclidean K-Means clustering
# (Demographic & categorical attributes are used for post-hoc segment profiling)
CLUSTERING_FEATURES: List[str] = [
    "total_spend_usd",
    "avg_sale_price_usd",
    "units_purchased",
    "avg_floor_area_sqft",
]


def _assign_segment_names(profile_df: pd.DataFrame) -> Dict[int, str]:
    """
    Assign descriptive, data-driven segment names by inspecting each cluster's
    actual centroid characteristics relative to the overall buyer population.
    """
    overall = profile_df.attrs["overall_means"]
    labels: Dict[int, str] = {}
    used_names: set[str] = set()

    for cid in profile_df.index:
        row = profile_df.loc[cid]
        high_volume = row["units_purchased"] > overall["units_purchased"] * 1.40
        high_unit_price = row["avg_sale_price_usd"] > overall["avg_sale_price_usd"] * 1.10
        low_unit_price = row["avg_sale_price_usd"] < overall["avg_sale_price_usd"] * 0.92

        if high_volume:
            base = "High-Volume Portfolio Buyers"
        elif high_unit_price:
            base = "Premium Unit Buyers"
        elif low_unit_price:
            base = "Value-Oriented Standard Buyers"
        else:
            base = f"Balanced Mid-Market Buyers ({cid})"

        name = base
        if name in used_names:
            name = f"{base} ({cid})"
        used_names.add(name)
        labels[int(cid)] = name

    return labels


def run_segmentation(
    k_range: range = range(2, 9),
    forced_k: int | None = None,
    save_outputs: bool = True,
) -> Dict[str, Any]:
    """
    Execute the complete buyer segmentation workflow:
      1. Load `buyers_aggregated.csv`
      2. Standardize `CLUSTERING_FEATURES`
      3. Evaluate k in k_range using Inertia (Elbow), Silhouette, Davies-Bouldin, Calinski-Harabasz
      4. Select optimal k (highest Silhouette for k >= 3 unless forced_k is given)
      5. Fit K-Means, Hierarchical (Ward), and 2D PCA
      6. Export models, segmented CSV, metrics JSON, and figures
    """
    buyers = pd.read_csv(OUTPUTS_DIR / "buyers_aggregated.csv")
    X_raw = buyers[CLUSTERING_FEATURES].copy()

    # Handle any unexpected missing values defensively via median imputation
    X_raw = X_raw.fillna(X_raw.median(numeric_only=True))

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Evaluate k across k_range
    k_eval = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        labels = km.fit_predict(X_scaled)
        k_eval.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(float(silhouette_score(X_scaled, labels)), 4),
                "davies_bouldin_index": round(float(davies_bouldin_score(X_scaled, labels)), 4),
                "calinski_harabasz_index": round(float(calinski_harabasz_score(X_scaled, labels)), 2),
            }
        )
    k_eval_df = pd.DataFrame(k_eval)

    # Optimal k selection: choose best Silhouette among k in [3, 5] for parsimonious, actionable segments
    if forced_k is not None:
        optimal_k = int(forced_k)
    else:
        candidates = k_eval_df[(k_eval_df["k"] >= 3) & (k_eval_df["k"] <= 5)]
        optimal_k = int(candidates.loc[candidates["silhouette_score"].idxmax(), "k"])

    # Fit final K-Means
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
    buyers["cluster_id"] = kmeans.fit_predict(X_scaled)

    # Fit Hierarchical Clustering (Ward linkage) for cross-method comparison
    hc = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward")
    buyers["hc_cluster_id"] = hc.fit_predict(X_scaled)

    # Fit 2D PCA for cluster visualization
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(X_scaled)
    buyers["pca_1"] = pca_coords[:, 0].round(4)
    buyers["pca_2"] = pca_coords[:, 1].round(4)

    # Compute cluster profiles in original units (including post-hoc demographic & behavioral attributes)
    profile_cols = CLUSTERING_FEATURES + [
        "office_unit_ratio",
        "unique_towers_bought",
        "age",
        "has_loan",
        "is_investment_purpose",
        "satisfaction_score",
        "is_company",
        "avg_price_per_sqft",
    ]
    cluster_profile = buyers.groupby("cluster_id")[profile_cols].mean().round(3)
    cluster_profile["buyer_count"] = buyers.groupby("cluster_id")["client_id"].count()
    cluster_profile["buyer_share_pct"] = (cluster_profile["buyer_count"] / len(buyers) * 100).round(2)
    cluster_profile.attrs["overall_means"] = buyers[profile_cols].mean().to_dict()

    segment_names = _assign_segment_names(cluster_profile)
    buyers["segment_name"] = buyers["cluster_id"].map(segment_names)
    cluster_profile["segment_name"] = cluster_profile.index.map(segment_names)

    if save_outputs:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)

        joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
        joblib.dump(kmeans, MODELS_DIR / "kmeans_model.joblib")
        joblib.dump(pca, MODELS_DIR / "pca_model.joblib")

        buyers.to_csv(OUTPUTS_DIR / "buyers_segmented.csv", index=False)

        # Plot 1: Elbow & Silhouette Curve
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].plot(k_eval_df["k"], k_eval_df["inertia"], marker="o", linewidth=2, color="#1d3557")
        axes[0].axvline(optimal_k, color="#e63946", linestyle="--", label=f"Selected k={optimal_k}")
        axes[0].set_title("Elbow Method (WCSS / Inertia vs. k)")
        axes[0].set_xlabel("Number of Clusters (k)")
        axes[0].set_ylabel("Inertia (WCSS)")
        axes[0].legend()

        axes[1].plot(k_eval_df["k"], k_eval_df["silhouette_score"], marker="s", linewidth=2, color="#2a9d8f")
        axes[1].axvline(optimal_k, color="#e63946", linestyle="--", label=f"Selected k={optimal_k}")
        axes[1].set_title("Silhouette Score vs. Number of Clusters (k)")
        axes[1].set_xlabel("Number of Clusters (k)")
        axes[1].set_ylabel("Silhouette Score")
        axes[1].legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "clustering_elbow_silhouette.png", dpi=180)
        plt.close()

        # Plot 2: PCA 2D Cluster Scatter
        fig, ax = plt.subplots(figsize=(9.5, 6))
        sns.scatterplot(
            data=buyers,
            x="pca_1",
            y="pca_2",
            hue="segment_name",
            palette="tab10",
            alpha=0.72,
            s=42,
            ax=ax,
        )
        var_exp = pca.explained_variance_ratio_ * 100
        ax.set_title(f"Buyer Segments in 2D PCA Space (k={optimal_k}, Variance Explained={var_exp.sum():.1f}%)")
        ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% variance)")
        ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% variance)")
        ax.legend(title="Buyer Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "clustering_pca_2d.png", dpi=180)
        plt.close()

        # Plot 3: Hierarchical Clustering Dendrogram (truncated to last 30 merges for clarity)
        Z = linkage(X_scaled, method="ward")
        fig, ax = plt.subplots(figsize=(11, 5))
        dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=9, ax=ax)
        ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage, Last 30 Merges)")
        ax.set_xlabel("Cluster Size / Merge Node")
        ax.set_ylabel("Ward Linkage Distance")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "clustering_dendrogram.png", dpi=180)
        plt.close()

    metrics_payload = {
        "features_used": CLUSTERING_FEATURES,
        "optimal_k": optimal_k,
        "k_evaluation": k_eval,
        "pca_explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "segment_names": {str(k): v for k, v in segment_names.items()},
        "cluster_profiles": cluster_profile.reset_index().to_dict(orient="records"),
    }

    if save_outputs:
        with open(OUTPUTS_DIR / "segmentation_metrics.json", "w", encoding="utf-8") as f:
            json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    res = run_segmentation(save_outputs=True)
    print("Segmentation completed successfully. Optimal k =", res["optimal_k"])
    print("K evaluation:")
    print(pd.DataFrame(res["k_evaluation"]).to_string(index=False))
    print("\nCluster profiles:")
    print(pd.DataFrame(res["cluster_profiles"])[["cluster_id", "segment_name", "buyer_count", "buyer_share_pct", "total_spend_usd", "avg_sale_price_usd", "units_purchased", "office_unit_ratio", "has_loan", "is_investment_purpose"]].to_string(index=False))
