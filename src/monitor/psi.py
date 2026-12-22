
import numpy as np
import pandas as pd

from src.config import PSI_STABLE, PSI_CAUTION


def psi_score(ref_counts, cur_counts):

    p = np.asarray(ref_counts, dtype=float)
    q = np.asarray(cur_counts, dtype=float)

    if p.sum() == 0 or q.sum() == 0:
        raise ValueError("Both samples must contain rows.")

    # Prevent division by zero and log(0)
    p = np.maximum(p / p.sum(), 1e-6)
    q = np.maximum(q / q.sum(), 1e-6)

    p = p / p.sum()
    q = q / q.sum()

    return float(np.sum((q - p) * np.log(q / p)))


def categorical_psi(reference, current):

    ref = reference.astype("string").fillna("__MISSING__")
    cur = current.astype("string").fillna("__MISSING__")

    categories = sorted(set(ref) | set(cur))

    p = ref.value_counts().reindex(categories, fill_value=0)
    q = cur.value_counts().reindex(categories, fill_value=0)

    return psi_score(p.to_numpy(), q.to_numpy())


def numerical_psi(reference, current, sentinel=False):

    ref = pd.to_numeric(reference).astype(float)
    cur = pd.to_numeric(current).astype(float)

    # Handle -1 only in known missing-value columns
    if sentinel:
        ref = ref.mask(ref == -1)
        cur = cur.mask(cur == -1)

    # Handle binary and low-cardinality columns
    if ref.nunique() <= 10:
        return categorical_psi(ref, cur)

    # Create bins using reference data
    edges = np.unique(ref.dropna().quantile(
        np.linspace(0, 1, 11)[1:-1]
    ).to_numpy())

    edges = edges[(edges > ref.min()) & (edges < ref.max())]

    edges = np.r_[-np.inf, edges, np.inf]

    p, _ = np.histogram(ref.dropna(), bins=edges)
    q, _ = np.histogram(cur.dropna(), bins=edges)

    # Include missing values as a separate bin
    p = np.r_[p, ref.isna().sum()]
    q = np.r_[q, cur.isna().sum()]

    return psi_score(p, q)


def classify_psi(value):

    if value >= PSI_CAUTION:
        return "DRIFT"

    if value >= PSI_STABLE:
        return "WATCH"

    return "STABLE"
