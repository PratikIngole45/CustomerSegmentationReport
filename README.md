# Mall Customer Segmentation (K-Means Clustering)

A reproducible Python data science pipeline that segments retail mall customers into three actionable groups using K-Means clustering on the classic Mall Customers dataset, complete with elbow-method diagnostics, cluster visualizations, and an executive segmentation report.

---

## Project Structure

```text
Task13/
├── data/
│   └── Mall_Customers.csv                  # Input dataset (200 customer records)
├── outputs/
│   ├── elbow_plot.png                      # WCSS elbow curve for k = 1..10
│   ├── clusters_income_vs_spending.png     # 2D cluster scatter plot with centroids
│   ├── clustered_customers.csv             # Dataset enriched with Cluster & Segment columns
│   └── segmentation_summary.json           # Machine-readable cluster & elbow metrics
├── src/
│   └── segment_customers.py                # End-to-end preprocessing, clustering & plotting CLI
├── REPORT.md                               # Concise segmentation report & actionable insights
├── README.md                               # Project documentation
└── requirements.txt                        # Python dependencies
```

---

## Quick Start

### 1. Prerequisites
- Python 3.10+

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Segmentation Pipeline
```bash
python src/segment_customers.py
```

#### Optional CLI Arguments
```bash
python src/segment_customers.py \
  --input data/Mall_Customers.csv \
  --output-dir outputs \
  --k 3
```

---

## Methodology

1. **Data Loading & Preprocessing:** Reads `data/Mall_Customers.csv`, deduplicates by `CustomerID`, coerces numeric fields (`Age`, `Annual Income (k$)`, `Spending Score (1-100)`), and standardizes `Annual Income (k$)` and `Spending Score (1-100)` using `StandardScaler`.
2. **Optimal `k` Evaluation:** Computes Within-Cluster Sum of Squares (inertia) and silhouette scores across `k = 1..10` and generates `outputs/elbow_plot.png`.
3. **K-Means Clustering (`k = 3`):** Fits `KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=42)`, assigns descriptive segment names based on centroid characteristics, and exports `outputs/clustered_customers.csv` and `outputs/segmentation_summary.json`.
4. **Visualization & Reporting:** Plots clusters and centroids on **Annual Income vs. Spending Score** (`outputs/clusters_income_vs_spending.png`) and summarizes findings with business recommendations in [`REPORT.md`](REPORT.md).

---

## Key Results (`k = 3`, Silhouette Score = `0.4666`)

| Cluster | Segment | Customers | Share | Avg Income | Avg Spending Score | Strategic Focus |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **0** | Affluent Cautious Savers | 38 | 19.0% | \$87.0k | 18.6 | Quality-led conversion & personalized incentives |
| **1** | Affluent High Spenders | 39 | 19.5% | \$86.5k | 82.1 | VIP retention & high-margin cross-selling |
| **2** | Value-Oriented General Shoppers | 123 | 61.5% | \$44.2k | 49.8 | Repeat traffic, bundles & tiered promotions |

See [`REPORT.md`](REPORT.md) for the full analysis and segment-by-segment recommendations.
