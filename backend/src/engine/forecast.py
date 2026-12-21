"""Demand classification, baseline forecasting, and evaluation.

The Phase 1 forecast is deliberately statistical and dependency-free.  It uses a
seasonal-naive baseline when enough history is available, and falls back to a
rate-adjusted intermittent-demand estimate for sparse series.  Every forecast
carries a reproducibility hash and model version so a planning run can record
exactly which forecast was used.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
BASELINE_MODEL_VERSION = "statistical-baseline-v1"


class DemandClass(StrEnum):
    SMOOTH = "smooth"
    ERRATIC = "erratic"
    INTERMITTENT = "intermittent"
    LUMPY = "lumpy"
    NO_DEMAND = "no_demand"


@dataclass(frozen=True)
class DemandProfile:
    adi: float  # average inter-demand interval = periods / nonzero periods
    cv2: float  # squared CV of the nonzero demand sizes
    kind: DemandClass
    n_periods: int
    n_nonzero: int


@dataclass(frozen=True)
class ForecastResult:
    """A reproducible point and interval forecast for one SKU-location series."""

    point: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    profile: DemandProfile
    method: str
    fallback: bool
    model_version: str
    data_hash: str


@dataclass(frozen=True)
class ForecastEvaluation:
    """Aggregated rolling-origin metrics for comparing forecast baselines."""

    pinball: float
    coverage: float
    n_origins: int
    n_observations: int
    level: float
    model_version: str


def _series(values) -> np.ndarray:
    y = np.asarray(values, float).ravel()
    if y.size == 0:
        raise ValueError("series must not be empty")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("demand must be finite and non-negative")
    return y


def _horizon(horizon: int) -> None:
    if horizon < 1:
        raise ValueError("horizon must be >= 1")


def _level(level: float) -> None:
    if not 0.0 < level < 1.0:
        raise ValueError("level must be strictly inside (0, 1)")


def _data_hash(y: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(y, dtype=np.float64).tobytes()).hexdigest()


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
        DemandClass.LUMPY
        if sparse and variable
        else DemandClass.INTERMITTENT
        if sparse
        else DemandClass.ERRATIC
        if variable
        else DemandClass.SMOOTH
    )
    return DemandProfile(adi, cv2, kind, int(y.size), n_nonzero)


def pinball_loss(actual, predicted, level: float) -> float:
    """Quantile loss at ``level`` (under-forecasting is penalized asymmetrically)."""
    y, q = np.asarray(actual, float), np.asarray(predicted, float)
    if y.shape != q.shape:
        raise ValueError("actual and predicted must align")
    _level(level)
    e = y - q
    return float(np.mean(np.maximum(level * e, (level - 1.0) * e)))


def interval_coverage(actual, lower, upper) -> float:
    y, lo, hi = (np.asarray(v, float) for v in (actual, lower, upper))
    if not (y.shape == lo.shape == hi.shape):
        raise ValueError("actual, lower and upper must align")
    if np.any(lo > hi):
        raise ValueError("lower bounds must not exceed upper bounds")
    return float(np.mean((y >= lo) & (y <= hi)))


def naive_forecast(train, horizon: int) -> np.ndarray:
    y = _series(train)
    _horizon(horizon)
    return np.full(horizon, y[-1])


def seasonal_naive(train, horizon: int, season: int = 7) -> np.ndarray:
    y = _series(train)
    _horizon(horizon)
    if season < 1:
        raise ValueError("horizon and season must be >= 1")
    if y.size < season:
        raise ValueError("need at least one full season of history")
    return np.array([y[-season + (i % season)] for i in range(horizon)])


def _intermittent_forecast(y: np.ndarray, horizon: int) -> np.ndarray:
    """Use observed occurrence rate times mean nonzero size as a sparse fallback."""
    nz = y[y > 0]
    return np.full(horizon, float(nz.mean() * nz.size / y.size))


def baseline_forecast(
    series,
    horizon: int,
    *,
    season: int = 7,
    min_history: int = 14,
    level: float = 0.9,
) -> ForecastResult:
    """Forecast with a seasonal-naive baseline and explicit sparse-data fallback.

    No-demand series forecast zero. Intermittent and lumpy series use an
    occurrence-rate-adjusted nonzero mean. Dense series use seasonal naive when
    ``min_history`` and one full season are available; otherwise they use the
    last observation. Prediction intervals are based on historical one-step
    naive residuals and are clipped at zero because demand cannot be negative.
    """
    y = _series(series)
    _horizon(horizon)
    _level(level)
    if season < 1 or min_history < 1:
        raise ValueError("season and min_history must be >= 1")
    profile = classify_demand(y)
    if profile.kind is DemandClass.NO_DEMAND:
        point = np.zeros(horizon)
        method, fallback = "zero", True
    elif profile.kind in (DemandClass.INTERMITTENT, DemandClass.LUMPY):
        point = _intermittent_forecast(y, horizon)
        method, fallback = "intermittent-rate", True
    elif y.size >= max(season, min_history):
        point = seasonal_naive(y, horizon, season)
        method, fallback = "seasonal-naive", False
    else:
        point = naive_forecast(y, horizon)
        method, fallback = "naive", True

    residuals = np.abs(np.diff(y))
    scale = 0.0 if residuals.size == 0 else float(np.quantile(residuals, level))
    lower = np.maximum(0.0, point - scale)
    upper = point + scale
    return ForecastResult(
        point=point,
        lower=lower,
        upper=upper,
        profile=profile,
        method=method,
        fallback=fallback,
        model_version=BASELINE_MODEL_VERSION,
        data_hash=_data_hash(y),
    )


def naive_reference_forecast(series, horizon: int, *, level: float = 0.9) -> ForecastResult:
    """The naive reorder rule as a forecast: last value forward, with the statistical
    baseline's interval width. The merchant-rule reference in shadow comparisons."""
    baseline = baseline_forecast(series, horizon, level=level)
    point = naive_forecast(series, horizon)
    width = float(np.max(np.maximum(baseline.upper - baseline.point, 0.0)))
    return replace(baseline, point=point, lower=np.maximum(point - width, 0.0), upper=point + width, method="naive")


def rolling_origin(series, forecast: Callable, horizon: int, min_train: int, step: int = 1):
    """Yield ``(origin, actual, predicted)`` without exposing future observations."""
    y = _series(series)
    if horizon < 1 or min_train < 1 or step < 1:
        raise ValueError("horizon, min_train and step must be >= 1")
    out = []
    for origin in range(min_train, y.size - horizon + 1, step):
        pred = np.asarray(forecast(y[:origin], horizon), float)
        if pred.shape != (horizon,):
            raise ValueError("forecast must return exactly `horizon` values")
        if not np.all(np.isfinite(pred)) or np.any(pred < 0):
            raise ValueError("forecast must return finite, non-negative values")
        out.append((origin, y[origin : origin + horizon], pred))
    return out


def evaluate_baseline(
    series,
    horizon: int,
    min_train: int,
    *,
    step: int = 1,
    level: float = 0.9,
) -> ForecastEvaluation:
    """Evaluate the baseline with rolling-origin pinball loss and interval coverage."""
    _horizon(horizon)
    _level(level)
    y = _series(series)
    runs = rolling_origin(y, lambda train, h: baseline_forecast(train, h, level=level).point, horizon, min_train, step)
    if not runs:
        raise ValueError("series does not contain a complete rolling-origin evaluation")
    actual = np.concatenate([item[1] for item in runs])
    predicted = np.concatenate([item[2] for item in runs])
    intervals = [baseline_forecast(y[:origin], horizon, level=level) for origin, _, _ in runs]
    lower = np.concatenate([item.lower for item in intervals])
    upper = np.concatenate([item.upper for item in intervals])
    return ForecastEvaluation(
        pinball=pinball_loss(actual, predicted, level),
        coverage=interval_coverage(actual, lower, upper),
        n_origins=len(runs),
        n_observations=int(actual.size),
        level=level,
        model_version=BASELINE_MODEL_VERSION,
    )
