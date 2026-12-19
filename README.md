# Customer Segmentation Project

Unsupervised customer segmentation of the **UCI Online Retail** dataset using an **RFM (Recency, Frequency, Monetary)** methodology with KMeans clustering evaluated by silhouette scores, visualized via PCA-reduced scatter plots and a paired customer-vs-revenue share chart.

## Methodology (UCI Online Retail RFM)

1. **Load** the real UCI Online Retail dataset (`data/Online Retail.xlsx`).
2. **Clean**: drop cancelled orders (`InvoiceNo` starting with 'C'), rows with missing `CustomerID`, and non-positive `Quantity`/`UnitPrice`.
3. **RFM per customer** (raw values):
   - **Recency**: days since last purchase (reference = day after last invoice).
   - **Frequency**: number of invoices per customer.
   - **Monetary**: total spend per customer (`Quantity × UnitPrice`).
4. **Log transform** + `StandardScaler` before clustering.
5. **KMeans** over K=2..6 using silhouette scoring (pure NumPy backend — see notes).
6. **Segments**: 4 meaningful RFM segments (silhouette ≈ 0.30, supported above the 0.25 fairness threshold). Each cluster is labeled by its dominant RFM direction.
7. **Outputs**: elbow/silhouette plot, PCA scatter per K, paired segment-share chart, and `segment_summary.csv` (customer share, revenue share, median R/F/M per segment).

## Project structure

```
Customer-Segmentation/
├── .gitignore
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py          # paths & defaults (K_MIN=2, K_MAX=6)
│   ├── data.py            # load & clean UCI dataset
│   ├── features.py        # RFM, log transform, scaling, PCA
│   ├── ml_numpy.py        # NumPy-only StandardScaler / KMeans / silhouette / PCA
│   ├── cluster.py         # KMeans grid (K=2..6), segmentation, report table
│   ├── report.py          # console report
│   └── visualize.py       # silhouette/elbow, PCA scatter, segment-share bars
├── scripts/
│   └── run_analysis.py    # end-to-end pipeline entry point (--k N optional)
└── tests/
    └── test_ml_numpy.py   # unit tests for NumPy ML backend
```

## Setup

```bash
# 1. Create venv inside the project
python -m venv .venv
.venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Download the real UCI dataset
cd data && curl -fL -o online_retail.zip \
    "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
# extract Online Retail.xlsx into data/, then cd ..
```

## Run

```bash
# Full pipeline (auto-selects best K from grid K=2..6)
.venv\Scripts\python scripts/run_analysis.py

# Force a specific K (e.g. 4 segments)
.venv\Scripts\python scripts/run_analysis.py --k 4
```

Outputs land in `outputs/`:
- `silhouette.png` — inertia + silhouette vs K
- `segments_k4.png` — PCA scatter colored by segment
- `segment_summary.png` — paired customer share vs revenue share bars
- `segment_summary.csv` — tracked segment summary table

Run tests:

```bash
.venv\Scripts\python -m pytest tests/ -q
```

## Results on UCI Online Retail (4338 customers)

| K | Silhouette | Interpretation |
|---|------------|----------------|
| 2 | 0.3953 | Max silhouette |
| 3 | 0.3034 | |
| 4 | 0.3029 | **4 meaningful RFM segments** (supported) |
| 5 | 0.2777 | |
| 6 | 0.2761 | |

K=4 segments:
- **Cluster 1 — Champions**: 19.4% of customers, 67.8% of revenue (active, high value).
- **Cluster 0 — At risk / dormant high-value**: 30.0%, 22.1% revenue.
- **Cluster 2 — Regulars**: 18.9%, 5.5% revenue.
- **Cluster 3 — Lost / dormant low-value**: 31.7%, 4.6% revenue.

## Notes on environment

scikit-learn's compiled extensions are blocked by Windows Application Control, so the ML math (StandardScaler, KMeans++, silhouette score, PCA) is implemented in pure NumPy in `src/ml_numpy.py`. Tests cover scaling, singleton silhouette (= 0), well-separated clusters (≈ 1), KMeans cluster recovery, PCA shape/variance, and label prediction.
