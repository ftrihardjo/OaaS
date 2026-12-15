"""Stockout censoring (blueprint §3): sales on stockout days understate demand.

Either exclude those days from training (NaN + mask) or impute them from in-stock
periods (optionally weekday-matched). Pure numpy; no IO.
"""

from __future__ import annotations

import numpy as np


def stockout_flags(on_hand: np.ndarray) -> np.ndarray:
    """A day is a stockout when start-of-day on-hand is <= 0 (from nightly snapshots)."""
    return np.asarray(on_hand) <= 0


def censor(
    sales: np.ndarray,
    flags: np.ndarray,
    method: str = "impute",
    weekday: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (cleaned_sales, affected_mask). method='exclude' NaNs stockout days;
    method='impute' fills them from in-stock sales (weekday-matched when weekday given)."""
    sales = np.asarray(sales, float)
    flags = np.asarray(flags, bool)
    if sales.shape != flags.shape:
        raise ValueError("sales and flags must align")
    cleaned = sales.copy()
    if method == "exclude":
        cleaned[flags] = np.nan
        return cleaned, flags
    if method != "impute":
        raise ValueError("method must be 'impute' or 'exclude'")
    ok = ~flags
    overall = sales[ok].mean() if ok.any() else 0.0
    if weekday is not None:
        wd = np.asarray(weekday)
        per_day = np.array([
            sales[ok & (wd == d)].mean() if np.any(ok & (wd == d)) else overall
            for d in range(7)
        ])
        cleaned[flags] = per_day[wd[flags]]
    else:
        cleaned[flags] = overall
    return cleaned, flags