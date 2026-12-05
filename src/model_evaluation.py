"""
Model Evaluation Module
=======================
Evaluates the K-Means buyer segmentation model using Silhouette Score (overall
and per-cluster), Davies-Bouldin Index, Calinski-Harabasz Index, cluster size
balance, inter-centroid Euclidean separation, and Adjusted Rand Index (ARI)
agreement against Agglomerative Hierarchical Clustering.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from src.buyer_segmentation import CLUSTERING_FEATURES


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"


def evaluate_clustering(save_outputs: bool = True) -> Dict[str, Any]:
    """Evaluate the fitted K-Means model and export metrics + silhouette plot."""
    buyers = pd.read_csv(OUTPUTS_DIR / "buyers_segmented.csv")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    kmeans = joblib.load(MODELS_DIR / "kmeans_model.joblib")

    X = buyers[CLUSTERING_FEATURES].fillna(buyers[CLUSTERING_FEATURES].median(numeric_only=True))
    X_scaled = scaler.transform(X)
    labels = buyers["cluster_id"].to_numpy()
    hc_labels = buyers["hc_cluster_id"].to_numpy()

    sil_overall = float(silhouette_score(X_scaled, labels))
    db_index = float(davies_bouldin_score(X_scaled, labels))
    ch_index = float(calinski_harabasz_score(X_scaled, labels))
    ari_vs_hc = float(adjusted_rand_score(labels, hc_labels))

    sample_sil = silhouette_samples(X_scaled, labels)
    buyers["silhouette_width"] = sample_sil

    per_cluster = (
        buyers.groupby(["cluster_id", "segment_name"])
        .agg(
            size=("client_id", "count"),
            mean_silhouette=("silhouette_width", "mean"),
            min_silhouette=("silhouette_width", "min"),
            pct_positive_silhouette=("silhouette_width", lambda s: float((s > 0).mean() * 100)),
        )
        .reset_index()
    )
    per_cluster["share_pct"] = (per_cluster["size"] / len(buyers) * 100).round(2)
    per_cluster["mean_silhouette"] = per_cluster["mean_silhouette"].round(4)
    per_cluster["min_silhouette"] = per_cluster["min_silhouette"].round(4)
    per_cluster["pct_positive_silhouette"] = per_cluster["pct_positive_silhouette"].round(2)

    # Inter-centroid distances in standardized space
    centroid_dists = squareform(pdist(kmeans.cluster_centers_, metric="euclidean")).round(3)
    k_n = kmeans.n_clusters
    centroid_df = pd.DataFrame(
        centroid_dists,
        index=[f"Cluster {i}" for i in range(k_n)],
        columns=[f"Cluster {i}" for i in range(k_n)],
    )

    if save_outputs:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        # Silhouette Diagram
        fig, ax = plt.subplots(figsize=(9, 5.5))
        y_lower = 10
        cmap = plt.get_cmap("tab10")
        for cid in sorted(buyers["cluster_id"].unique()):
            ith_vals = np.sort(sample_sil[labels == cid])
            size_i = len(ith_vals)
            y_upper = y_lower + size_i
            color = cmap(cid % 10)
            ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_vals, facecolor=color, edgecolor=color, alpha=0.75)
            ax.text(-0.05, y_lower + 0.5 * size_i, f"C{cid} ({size_i})")
            y_lower = y_upper + 10

        ax.axvline(x=sil_overall, color="red", linestyle="--", linewidth=1.5, label=f"Mean Silhouette = {sil_overall:.3f}")
        ax.set_title("Silhouette Analysis for K-Means Buyer Segmentation")
        ax.set_xlabel("Silhouette Coefficient")
        ax.set_ylabel("Cluster Samples")
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "model_silhouette_plot.png", dpi=180)
        plt.close()

    eval_report = {
        "n_clusters": int(k_n),
        "n_samples": int(len(buyers)),
        "overall_silhouette_score": round(sil_overall, 4),
        "davies_bouldin_index": round(db_index, 4),
        "calinski_harabasz_index": round(ch_index, 2),
        "ari_kmeans_vs_hierarchical": round(ari_vs_hc, 4),
        "per_cluster_metrics": per_cluster.to_dict(orient="records"),
        "inter_centroid_distances": centroid_df.to_dict(),
        "limitations": [
            "K-Means assumes spherical, similarly sized clusters in standardized Euclidean space and can be sensitive to feature scaling.",
            "Binary behavioral indicators (has_loan, is_investment_purpose) create discrete separation planes alongside continuous spend/area features.",
            "The dataset spans 2024-2025 without observed rental income or post-sale resale prices, limiting supervised validation of future investment outcomes.",
        ],
    }

    if save_outputs:
        with open(OUTPUTS_DIR / "model_evaluation.json", "w", encoding="utf-8") as f:
            json.dump(eval_report, f, indent=2)

    return eval_report


if __name__ == "__main__":
    rep = evaluate_clustering(save_outputs=True)
    print("Model Evaluation completed successfully.")
    print(json.dumps({k: v for k, v in rep.items() if k != "inter_centroid_distances"}, indent=2))
