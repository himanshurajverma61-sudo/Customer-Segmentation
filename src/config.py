"""Paths and default parameters for the RFM customer segmentation project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"

# UCI Online Retail dataset (Excel)
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00352/Online%20Retail.xlsx"
)
DATA_FILE = DATA_DIR / "Online Retail.xlsx"

# RFM columns
INVOICE_DATE_COL = "InvoiceDate"
CUSTOMER_ID_COL = "CustomerID"
INVOICE_NO_COL = "InvoiceNo"
QUANTITY_COL = "Quantity"
UNIT_PRICE_COL = "UnitPrice"
TOTAL_PRICE_COL = "TotalPrice"

# Clustering
K_MIN = 2
K_MAX = 6
RANDOM_STATE = 42
N_INIT = 10

# Reference date for Recency: day after the latest invoice in the dataset
RECENCY_OFFSET_DAYS = 1

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
