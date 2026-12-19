"""Load and clean the UCI Online Retail dataset.

Cleaning follows the standard Online Retail RFM methodology:
- Remove cancelled orders (InvoiceNo starting with 'C').
- Remove rows with missing CustomerID.
- Keep only positive Quantity and UnitPrice.
"""

from pathlib import Path

import pandas as pd

from . import config


def load_data(path: Path | None = None) -> pd.DataFrame:
    """Load the Online Retail Excel/CSV file into a DataFrame."""
    path = Path(path) if path is not None else config.DATA_FILE
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download it from the UCI repository: "
            f"{config.DATA_URL}\n"
            "Save it as 'data/Online Retail.xlsx' (or 'data/online_retail.csv')."
        )
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    elif path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataset per the standard Online Retail RFM methodology."""
    df = df.copy()

    # Normalise expected columns
    required = [
        config.INVOICE_NO_COL,
        config.INVOICE_DATE_COL,
        config.CUSTOMER_ID_COL,
        config.QUANTITY_COL,
        config.UNIT_PRICE_COL,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset missing required columns: {missing}")

    n_raw = len(df)

    # 1. Drop rows with missing CustomerID (cannot attribute to a customer)
    df = df.dropna(subset=[config.CUSTOMER_ID_COL])

    # 2. Remove cancelled orders (InvoiceNo starting with 'C')
    invoice_str = df[config.INVOICE_NO_COL].astype(str)
    is_cancelled = invoice_str.str.upper().str.startswith("C")
    df = df[~is_cancelled]

    # 3. Keep only positive Quantity and UnitPrice
    df = df[(df[config.QUANTITY_COL] > 0) & (df[config.UNIT_PRICE_COL] > 0)]

    # 4. Compute TotalPrice = Quantity * UnitPrice
    df[config.TOTAL_PRICE_COL] = df[config.QUANTITY_COL] * df[config.UNIT_PRICE_COL]

    n_clean = len(df)
    print(f"Cleaning: {n_raw:,} raw rows -> {n_clean:,} clean rows "
          f"({n_raw - n_clean:,} removed)")

    return df


def download_data(dest: Path | None = None) -> Path:
    """Download the Online Retail dataset from UCI (requires internet)."""
    import urllib.request
    import zipfile
    import io

    dest = Path(dest) if dest is not None else config.DATA_FILE
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"Dataset already present: {dest}")
        return dest

    print(f"Downloading Online Retail dataset from UCI...")
    req = urllib.request.Request(
        config.DATA_URL,
        headers={"User-Agent": "Mozilla/5.0 (customer-segmentation-project)"},
    )
    with urllib.request.urlopen(req) as resp:
        content = resp.read()
    print(f"Downloaded {len(content) / 1e6:.1f} MB")

    # The UCI URL serves the .xlsx directly
    if config.DATA_URL.endswith(".xlsx") or content[:2] == b"PK":  # xlsx is a zip
        dest = dest.with_suffix(".xlsx")
        dest.write_bytes(content)
    else:
        dest.write_bytes(content)

    print(f"Saved to {dest}")
    return dest
