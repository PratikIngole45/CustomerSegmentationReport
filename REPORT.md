# Customer Segmentation Report

## Executive Summary

Using K-Means clustering (`k = 3`, silhouette score = **0.4666**) on standardized **Annual Income (k$)** and **Spending Score (1-100)** across **200** Mall Customers, we identified three distinct customer segments:

1. **Affluent High Spenders** (19.5% of customers) — young, high-income, high-spending core VIPs.
2. **Affluent Cautious Savers** (19.0% of customers) — high-income, low-spending customers with significant untapped wallet share.
3. **Value-Oriented General Shoppers** (61.5% of customers) — broad low-to-middle-income base driving steady everyday volume.

---

## Methodology & Optimal `k` Selection

1. **Preprocessing:** Loaded `data/Mall_Customers.csv` (200 unique customers, zero missing values), validated numeric types (`Age`, `Annual Income (k$)`, `Spending Score (1-100)`), and standardized `Annual Income (k$)` and `Spending Score (1-100)` with `StandardScaler`.
2. **Elbow Analysis:** Evaluated `k = 1..10` using Within-Cluster Sum of Squares (WCSS / inertia). Inertia drops sharply from `k = 1` (400.0) to `k = 2` (269.69) and `k = 3` (157.70), then tapers more gradually through `k = 5` (65.57) and beyond. Selecting `k = 3` yields three clear, actionable macro-segments without over-fragmenting marketing operations.

![Elbow Plot](outputs/elbow_plot.png)

3. **Cluster Visualization:**

![Customer Segments: Annual Income vs. Spending Score](outputs/clusters_income_vs_spending.png)

---

## Segment Profiles

| Cluster | Segment Name | Customers | Share | Avg Age (Range) | Avg Income (Range) | Avg Spending Score (Range) | Gender Split |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | **Affluent Cautious Savers** | 38 | 19.0% | 40.4 (19–59) | \$87.0k (\$70k–\$137k) | 18.6 (1–40) | 20M / 18F |
| **1** | **Affluent High Spenders** | 39 | 19.5% | 32.7 (27–40) | \$86.5k (\$69k–\$137k) | 82.1 (63–97) | 21F / 18M |
| **2** | **Value-Oriented General Shoppers** | 123 | 61.5% | 40.3 (18–70) | \$44.2k (\$15k–\$69k) | 49.8 (3–99) | 73F / 50M |

---

## Actionable Insights & Recommendations

### 1. Cluster 1 — Affluent High Spenders (Protect & Maximize LTV)
- **Who they are:** Young professionals (ages 27–40, mean 32.7) with high purchasing power (\$86.5k avg income) and top-tier engagement (82.1 avg spending score).
- **Actionable Strategy:**
  - Enroll them in a **VIP / invitation-only loyalty tier** offering early access to new collections, complimentary concierge/delivery services, and exclusive in-store events.
  - Focus on **high-margin cross-sells and premium bundles** rather than price-off discounting, which erodes margin unnecessarily for this group.

### 2. Cluster 0 — Affluent Cautious Savers (Convert Untapped Potential)
- **Who they are:** High-income shoppers (\$87.0k avg income, matching Cluster 1) who spend very little (18.6 avg spending score) and span a wider age range (19–59, mean 40.4).
- **Actionable Strategy:**
  - Run **targeted discovery campaigns** emphasizing quality, durability, warranties, and ROI rather than impulse deals.
  - Use **personalized trial incentives** (e.g., spend-threshold rewards or curated lookbooks) and exit/post-visit surveys to identify friction points—such as assortment gaps or lack of premium service—that keep them from converting.

### 3. Cluster 2 — Value-Oriented General Shoppers (Drive Frequency & Basket Size)
- **Who they are:** The majority segment (61.5% of customers, 59.3% female) spanning ages 18–70 with low-to-moderate income (\$44.2k avg) and moderate average spending (49.8), though with wide variance (scores 3–99).
- **Actionable Strategy:**
  - Deploy **tiered volume promotions, seasonal flash sales, and points-per-visit loyalty mechanics** to reward repeat foot traffic.
  - Sub-target the high-spending tail within this group (younger bargain-hunters with spending scores > 70) with **buy-now-pay-later options and trendy entry-level bundles**, while offering everyday essentials and value packs to more conservative spenders.
