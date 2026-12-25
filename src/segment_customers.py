"""Customer segmentation pipeline using K-Means clustering on Mall Customers data."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
NUMERIC_COLS = ["Age", *FEATURES]


def load_and_preprocess(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Load Mall Customers CSV, validate numeric fields, and standardize clustering features."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Input dataset not found: {csv_path}")
    df = pd.read_csv(csv_path).drop_duplicates(subset=["CustomerID"]).copy()
    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=NUMERIC_COLS).reset_index(drop=True)
    if df.empty:
        raise ValueError("No valid customer records remain after preprocessing.")
    scaler = StandardScaler()
    return df, scaler.fit_transform(df[FEATURES]), scaler


def compute_elbow_metrics(scaled: np.ndarray, k_range: range, seed: int = 42) -> pd.DataFrame:
    """Compute inertia (WCSS) and silhouette scores across candidate k values."""
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=seed)
        labels = km.fit_predict(scaled)
        sil = float(silhouette_score(scaled, labels)) if k >= 2 else np.nan
        rows.append({"k": k, "inertia": float(km.inertia_), "silhouette": sil})
    return pd.DataFrame(rows)


def assign_cluster_names(df: pd.DataFrame, cluster_col: str = "Cluster") -> dict[int, str]:
    """Map numeric cluster IDs to descriptive segment names based on cluster centroids."""
    centroids = df.groupby(cluster_col)[FEATURES].mean()
    sorted_ids = centroids.sort_values("Annual Income (k$)").index.tolist()
    if len(sorted_ids) != 3:
        return {cid: f"Segment {cid + 1}" for cid in centroids.index}
    med_inc = centroids["Annual Income (k$)"].median()
    names = {}
    for cid in sorted_ids:
        inc, spend = centroids.loc[cid, "Annual Income (k$)"], centroids.loc[cid, "Spending Score (1-100)"]
        if inc >= med_inc and spend >= 50:
            names[cid] = "Affluent High Spenders"
        elif inc >= med_inc:
            names[cid] = "Affluent Cautious Savers"
        else:
            names[cid] = "Value-Oriented General Shoppers"
    if len(set(names.values())) < 3:
        names = {sorted_ids[0]: "Value-Oriented Shoppers", sorted_ids[1]: "Balanced Core Shoppers", sorted_ids[2]: "Affluent High Spenders"}
    return names


def plot_elbow(elbow_df: pd.DataFrame, chosen_k: int, out_path: Path) -> None:
    """Save the elbow curve (WCSS vs. k) highlighting the chosen k."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(elbow_df["k"], elbow_df["inertia"], marker="o", lw=2, color="#2563eb", label="Inertia (WCSS)")
    chosen_y = elbow_df.loc[elbow_df["k"] == chosen_k, "inertia"].iloc[0]
    ax.axvline(chosen_k, ls="--", color="#dc2626", alpha=0.8, label=f"Chosen k = {chosen_k}")
    ax.scatter([chosen_k], [chosen_y], color="#dc2626", s=90, zorder=5)
    ax.set(title="Elbow Method for Optimal Number of Clusters (k)", xlabel="Number of Clusters (k)", ylabel="Within-Cluster Sum of Squares (Inertia)", xticks=elbow_df["k"])
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_clusters(df: pd.DataFrame, centers_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Annual Income vs. Spending Score colored by customer segment with centroids."""
    colors = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2"]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    for idx, (cid, grp) in enumerate(df.groupby("Cluster")):
        ax.scatter(grp["Annual Income (k$)"], grp["Spending Score (1-100)"], s=65, alpha=0.8, color=colors[idx % len(colors)], edgecolors="white", lw=0.6, label=f"Cluster {cid}: {grp['Segment'].iloc[0]} (n={len(grp)})")
    ax.scatter(centers_df["Annual Income (k$)"], centers_df["Spending Score (1-100)"], s=240, c="#111827", marker="X", edgecolors="white", lw=1.2, zorder=6, label="Cluster Centroids")
    ax.set(title="Customer Segmentation: Annual Income vs. Spending Score", xlabel="Annual Income (k$)", ylabel="Spending Score (1-100)")
    ax.grid(True, ls=":", alpha=0.6)
    ax.legend(loc="best", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run K-Means customer segmentation.")
    parser.add_argument("--input", type=Path, default=Path("data/Mall_Customers.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()
    try:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        df, scaled, scaler = load_and_preprocess(args.input)
        elbow_df = compute_elbow_metrics(scaled, range(1, 11))
        plot_elbow(elbow_df, args.k, out_dir / "elbow_plot.png")
        model = KMeans(n_clusters=args.k, init="k-means++", n_init=10, random_state=42)
        df["Cluster"] = model.fit_predict(scaled)
        sil = float(silhouette_score(scaled, df["Cluster"]))
        name_map = assign_cluster_names(df)
        df["Segment"] = df["Cluster"].map(name_map)
        centers_df = pd.DataFrame(scaler.inverse_transform(model.cluster_centers_), columns=FEATURES)
        plot_clusters(df, centers_df, out_dir / "clusters_income_vs_spending.png")
        df.to_csv(out_dir / "clustered_customers.csv", index=False)
        segments = [{"cluster_id": int(cid), "segment_name": str(g["Segment"].iloc[0]), "count": int(len(g)), "share_pct": round(len(g) / len(df) * 100, 1), "age_mean": round(float(g["Age"].mean()), 1), "income_mean": round(float(g["Annual Income (k$)"].mean()), 1), "spending_mean": round(float(g["Spending Score (1-100)"].mean()), 1)} for cid, g in df.groupby("Cluster")]
        summary = {"total_customers": int(len(df)), "chosen_k": int(args.k), "silhouette_score": round(sil, 4), "segments": segments}
        (out_dir / "segmentation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Segmentation complete: %d customers, k=%d, silhouette=%.4f", len(df), args.k, sil)
    except Exception as exc:
        logger.error("Segmentation pipeline failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
