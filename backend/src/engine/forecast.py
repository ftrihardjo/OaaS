"""Demand classification and forecast scoring (blueprint §4.1-4.2).

Pure numpy. Syntetos-Boylan cutoffs split the series so the router can pick a method;
pinball/coverage/rolling-origin are how a method earns its place. Baselines plug in next.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49


class DemandClass(StrEnum):
    SMOOTH = "smooth"
    ERRATIC = "erratic"
    INTERMITTENT = "intermittent"
    LUMPY = "lumpy"
    NO_DEMAND = "no_demand"


@dataclass(frozen=True)
class DemandProfile:
    adi: float          # average inter-demand interval = periods / nonzero periods
    cv2: float          # squared CV of the nonzero demand sizes
    kind: DemandClass
    n_periods: int
    n_nonzero: int


def _series(values) -> np.ndarray:
    y = np.asarray(values, float).ravel()
    if y.size == 0:
        raise ValueError("series must not be empty")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("demand must be finite and non-negative")
    return y


def classify_demand(series) -> DemandProfile:
    y = _series(series)
    nz = y[y > 0]
    n_nonzero = int(nz.size)
    if n_nonzero == 0:
        return DemandProfile(float("inf"), 0.0, DemandClass.NO_DEMAND, int(y.size), 0)
    adi = float(y.size / n_nonzero)
    if n_nonzero >= 2:
        mean = float(nz.mean())
        cv2 = float(nz.var(ddof=1) / mean**2) if mean > 0 else 0.0
    else:
        cv2 = 0.0
    sparse, variable = adi > ADI_CUTOFF, cv2 > CV2_CUTOFF
    kind = (
        DemandClass.LUMPY if sparse and variable
        else DemandClass.INTERMITTENT if sparse
        else DemandClass.ERRATIC if variable
        else DemandClass.SMOOTH
    )
    return DemandProfile(adi, cv2, kind, int(y.size), n_nonzero)


def pinball_loss(actual, predicted, level: float) -> float:
    """Quantile loss at `level` (0.9 penalises under-forecasting nine times over-forecasting)."""
    y, q = np.asarray(actual, float), np.asarray(predicted, float)
    if y.shape != q.shape:
        raise ValueError("actual and predicted must align")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be strictly inside (0, 1)")
    e = y - q
    return float(np.mean(np.maximum(level * e, (level - 1.0) * e)))


def interval_coverage(actual, lower, upper) -> float:
    y, lo, hi = (np.asarray(v, float) for v in (actual, lower, upper))
    if not (y.shape == lo.shape == hi.shape):
        raise ValueError("actual, lower and upper must align")
    return float(np.mean((y >= lo) & (y <= hi)))


def naive_forecast(train, horizon: int) -> np.ndarray:
    y = _series(train)
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    return np.full(horizon, y[-1])


def seasonal_naive(train, horizon: int, season: int = 7) -> np.ndarray:
    y = _series(train)
    if horizon < 1 or season < 1:
        raise ValueError("horizon and season must be >= 1")
    if y.size < season:
        raise ValueError("need at least one full season of history")
    return np.array([y[-season + (i % season)] for i in range(horizon)])


def rolling_origin(series, forecast, horizon: int, min_train: int, step: int = 1):
    """Yield (origin, actual, predicted) with the model seeing only series[:origin]."""
    y = _series(series)
    if horizon < 1 or min_train < 1 or step < 1:
        raise ValueError("horizon, min_train and step must be >= 1")
    out = []
    for origin in range(min_train, y.size - horizon + 1, step):
        pred = np.asarray(forecast(y[:origin], horizon), float)
        if pred.shape != (horizon,):
            raise ValueError("forecast must return exactly `horizon` values")
        out.append((origin, y[origin : origin + horizon], pred))
    return out