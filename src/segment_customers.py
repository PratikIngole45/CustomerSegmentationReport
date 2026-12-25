"""Customer segmentation pipeline using K-Means clustering on Mall Customers data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

NUMERIC_FEATURES = ["Annual Income (k$)", "Spending Score (1-100)"]
SUMMARY_NUMERIC_COLS = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]


def load_and_preprocess(csv_path: Path) -> tuple[pd.DataFrame, np.ndarray, StandardScaler]:
    """Load Mall Customers CSV, validate numeric fields, and standardize features.

    Args:
        csv_path: Path to the Mall_Customers.csv file.

    Returns:
        Tuple of (cleaned DataFrame, scaled feature matrix, fitted StandardScaler).
    """
    df = pd.read_csv(csv_path)
    df = df.drop_duplicates(subset=["CustomerID"]).copy()

    for col in SUMMARY_NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=SUMMARY_NUMERIC_COLS).reset_index(drop=True)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[NUMERIC_FEATURES])
    return df, scaled_features, scaler


def compute_elbow_metrics(
    scaled_features: np.ndarray, k_range: range, random_state: int = 42
) -> pd.DataFrame:
    """Compute inertia (WCSS) and silhouette scores across candidate k values."""
    records = []
    for k in k_range:
        model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
        labels = model.fit_predict(scaled_features)
        sil = silhouette_score(scaled_features, labels) if k >= 2 else np.nan
        records.append({"k": k, "inertia": float(model.inertia_), "silhouette": float(sil)})
    return pd.DataFrame(records)


def plot_elbow(elbow_df: pd.DataFrame, chosen_k: int, output_path: Path) -> None:
    """Save the elbow curve (WCSS vs. k) highlighting the chosen k."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=150)
    ax.plot(
        elbow_df["k"],
        elbow_df["inertia"],
        marker="o",
        linewidth=2,
        color="#2563eb",
        label="Inertia (WCSS)",
    )
    chosen_row = elbow_df.loc[elbow_df["k"] == chosen_k].iloc[0]
    ax.axvline(chosen_k, linestyle="--", color="#dc2626", alpha=0.8, label=f"Chosen k = {chosen_k}")
    ax.scatter(
        [chosen_k],
        [chosen_row["inertia"]],
        color="#dc2626",
        s=90,
        zorder=5,
    )
    ax.set_title("Elbow Method for Optimal Number of Clusters (k)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Clusters (k)", fontsize=11)
    ax.set_ylabel("Within-Cluster Sum of Squares (Inertia)", fontsize=11)
    ax.set_xticks(elbow_df["k"])
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def assign_cluster_names(df: pd.DataFrame, cluster_col: str = "Cluster") -> dict[int, str]:
    """Map numeric cluster IDs to descriptive segment names based on cluster centroids."""
    centroids = df.groupby(cluster_col)[NUMERIC_FEATURES].mean()
    # Highest average income -> High-Income / Affluent; lowest -> Budget / Value; middle -> Balanced
    sorted_by_income = centroids.sort_values("Annual Income (k$)").index.tolist()
    if len(sorted_by_income) == 3:
        # Check spending score to name accurately
        names: dict[int, str] = {}
        for cid in sorted_by_income:
            inc = centroids.loc[cid, "Annual Income (k$)"]
            spend = centroids.loc[cid, "Spending Score (1-100)"]
            if inc >= centroids["Annual Income (k$)"].median() and spend >= 50:
                names[cid] = "Affluent High Spenders"
            elif inc >= centroids["Annual Income (k$)"].median() and spend < 50:
                names[cid] = "Affluent Cautious Savers"
            else:
                names[cid] = "Value-Oriented General Shoppers"
        # Ensure uniqueness if two fall into same bucket
        if len(set(names.values())) < 3:
            names = {
                sorted_by_income[0]: "Value-Oriented Shoppers",
                sorted_by_income[1]: "Balanced Core Shoppers",
                sorted_by_income[2]: "Affluent High Spenders",
            }
        return names
    return {cid: f"Segment {cid + 1}" for cid in centroids.index}


def fit_kmeans(
    df: pd.DataFrame,
    scaled_features: np.ndarray,
    scaler: StandardScaler,
    k: int = 3,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    """Fit K-Means, assign cluster IDs and descriptive labels, and return summary stats."""
    model = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=random_state)
    df = df.copy()
    df["Cluster"] = model.fit_predict(scaled_features)
    sil = float(silhouette_score(scaled_features, df["Cluster"]))

    name_map = assign_cluster_names(df)
    df["Segment"] = df["Cluster"].map(name_map)

    centers_orig = scaler.inverse_transform(model.cluster_centers_)
    centers_df = pd.DataFrame(centers_orig, columns=NUMERIC_FEATURES)
    centers_df["Cluster"] = range(k)
    centers_df["Segment"] = centers_df["Cluster"].map(name_map)

    return df, centers_df, sil


def plot_clusters(df: pd.DataFrame, centers_df: pd.DataFrame, output_path: Path) -> None:
    """Plot Annual Income vs. Spending Score colored by customer segment with centroids."""
    palette = ["#2563eb", "#16a34a", "#ea580c", "#9333ea", "#0891b2"]
    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)

    for idx, (cluster_id, group) in enumerate(df.groupby("Cluster")):
        segment_name = group["Segment"].iloc[0]
        color = palette[idx % len(palette)]
        ax.scatter(
            group["Annual Income (k$)"],
            group["Spending Score (1-100)"],
            s=65,
            alpha=0.8,
            color=color,
            edgecolors="white",
            linewidth=0.6,
            label=f"Cluster {cluster_id}: {segment_name} (n={len(group)})",
        )

    ax.scatter(
        centers_df["Annual Income (k$)"],
        centers_df["Spending Score (1-100)"],
        s=240,
        c="#111827",
        marker="X",
        edgecolors="white",
        linewidth=1.2,
        zorder=6,
        label="Cluster Centroids",
    )

    ax.set_title("Customer Segmentation: Annual Income vs. Spending Score", fontsize=13, fontweight="bold")
    ax.set_xlabel("Annual Income (k$)", fontsize=11)
    ax.set_ylabel("Spending Score (1-100)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def build_summary(df: pd.DataFrame, elbow_df: pd.DataFrame, silhouette: float, k: int) -> dict:
    """Build a JSON-serializable summary of clustering results and segment profiles."""
    segments = []
    total = len(df)
    for cluster_id, group in df.groupby("Cluster"):
        gender_counts = group["Gender"].value_counts().to_dict()
        segments.append(
            {
                "cluster_id": int(cluster_id),
                "segment_name": str(group["Segment"].iloc[0]),
                "count": int(len(group)),
                "share_pct": round(len(group) / total * 100, 1),
                "age_mean": round(float(group["Age"].mean()), 1),
                "age_range": [int(group["Age"].min()), int(group["Age"].max())],
                "income_mean": round(float(group["Annual Income (k$)"].mean()), 1),
                "income_range": [
                    int(group["Annual Income (k$)"].min()),
                    int(group["Annual Income (k$)"].max()),
                ],
                "spending_mean": round(float(group["Spending Score (1-100)"].mean()), 1),
                "spending_range": [
                    int(group["Spending Score (1-100)"].min()),
                    int(group["Spending Score (1-100)"].max()),
                ],
                "gender_breakdown": {str(key): int(val) for key, val in gender_counts.items()},
            }
        )

    return {
        "total_customers": int(total),
        "chosen_k": int(k),
        "silhouette_score": round(silhouette, 4),
        "elbow_metrics": elbow_df.to_dict(orient="records"),
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run K-Means customer segmentation.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/Mall_Customers.csv"),
        help="Path to input Mall Customers CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for generated plots and clustered data.",
    )
    parser.add_argument("--k", type=int, default=3, help="Number of clusters for K-Means.")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    df, scaled_features, scaler = load_and_preprocess(args.input)
    elbow_df = compute_elbow_metrics(scaled_features, range(1, 11))
    plot_elbow(elbow_df, args.k, args.output_dir / "elbow_plot.png")

    clustered_df, centers_df, sil = fit_kmeans(df, scaled_features, scaler, k=args.k)
    plot_clusters(clustered_df, centers_df, args.output_dir / "clusters_income_vs_spending.png")

    clustered_df.to_csv(args.output_dir / "clustered_customers.csv", index=False)
    summary = build_summary(clustered_df, elbow_df, sil, args.k)
    (args.output_dir / "segmentation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
