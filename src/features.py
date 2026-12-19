"""RFM feature engineering.

Implements the standard RFM calculation on the Online Retail data:
- Recency: days since the last purchase (reference = day after last invoice).
- Frequency: number of invoices per customer.
- Monetary: total spend per customer.
- Log transform of the RFM metrics (all positive), then StandardScaler.
"""

import numpy as np
import pandas as pd

from . import config


def compute_rfm(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-customer RFM metrics (raw values).

    Returns a DataFrame indexed by CustomerID with columns:
    recency_days, frequency, monetary.
    """
    df = df.copy()
    df[config.INVOICE_DATE_COL] = pd.to_datetime(df[config.INVOICE_DATE_COL])
    df = df.dropna(subset=[config.INVOICE_DATE_COL, config.CUSTOMER_ID_COL])

    last_purchase = df.groupby(config.CUSTOMER_ID_COL)[config.INVOICE_DATE_COL].max()

    # Reference date: the day after the last invoice in the dataset
    today = last_purchase.max() + pd.Timedelta(days=1)
    recency_days = (today - last_purchase).dt.days

    # Frequency (invoice count) and Monetary (total spend) per customer
    grouped = df.groupby(config.CUSTOMER_ID_COL).agg(
        frequency=("InvoiceNo", "count"),
        monetary=("TotalPrice", "sum"),
    )

    rfm = pd.DataFrame(
        {
            config.CUSTOMER_ID_COL: recency_days.index,
            "recency_days": recency_days.values,
            "frequency": grouped["frequency"].values,
            "monetary": grouped["monetary"].values,
        }
    )
    rfm = rfm.set_index(config.CUSTOMER_ID_COL)

    # Guard against any zero values (should not happen for valid customers)
    rfm = rfm.replace(0, np.nan)
    return rfm


def log_transform_rfm(rfm: pd.DataFrame) -> pd.DataFrame:
    """Apply natural-log transform to the RFM columns (all positive for real data)."""
    log_rfm = rfm.copy()
    for col in ["recency_days", "frequency", "monetary"]:
        if (log_rfm[col] > 0).all():
            log_rfm[col] = np.log(log_rfm[col])
        else:
            log_rfm[col] = log_rfm[col].apply(lambda x: np.log(x) if x > 0 else 0.0)
    return log_rfm


def build_feature_matrix(rfm: pd.DataFrame) -> pd.DataFrame:
    """Return log-transformed RFM features as a matrix (for modeling)."""
    log_rfm = log_transform_rfm(rfm)
    return log_rfm[["recency_days", "frequency", "monetary"]].copy()


def scale_features(X: pd.DataFrame) -> tuple[pd.DataFrame, object]:
    """StandardScale each feature column (mean 0, std 1) via NumPy ml backend."""
    from .ml_numpy import StandardScaler

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.values)
    X_scaled = pd.DataFrame(X_scaled, index=X.index, columns=X.columns)
    return X_scaled, scaler


def fit_pca(X: pd.DataFrame, n_components: int = 2) -> tuple:
    """Fit PCA on the scaled features; return (pca, transformed DataFrame)."""
    from .ml_numpy import PCA

    n_components = min(n_components, X.shape[1])
    pca = PCA(n_components=n_components, random_state=config.RANDOM_STATE)
    X_pca = pca.fit_transform(X.values)
    X_pca = pd.DataFrame(
        X_pca, index=X.index, columns=[f"PC{i+1}" for i in range(n_components)]
    )
    return pca, X_pca
