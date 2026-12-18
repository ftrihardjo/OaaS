"""Pure, deterministic evaluation contracts for forecast backtests.

This module intentionally has no database or web dependencies.  It evaluates a
forecast only against data that was available at each historical origin.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .forecast import ForecastResult, _series, interval_coverage, pinball_loss

ForecastFn = Callable[[np.ndarray, int], ForecastResult]


@dataclass(frozen=True)
class EvaluationConfig:
    horizon: int
    min_train: int
    step: int = 1
    level: float = 0.9

    def __post_init__(self) -> None:
        if self.horizon < 1 or self.min_train < 1 or self.step < 1:
            raise ValueError("horizon, min_train and step must be >= 1")
        if not 0.0 < self.level < 1.0:
            raise ValueError("level must be strictly inside (0, 1)")


@dataclass(frozen=True)
class ForecastMetrics:
    """Aggregated metrics for one model and one SKU-location series.

    Every float metric except `level` is an arithmetic mean over the same aligned
    observations; the counts are additive. That is what lets `evaluate_dataset`
    aggregate from per-series metrics without keeping the raw arrays. A non-linear
    metric (a loss quantile, CVaR, a max) does not have this property.
    """

    model_name: str
    pinball: float
    coverage: float
    mae: float
    bias: float
    n_origins: int
    n_observations: int
    level: float

    def as_dict(self) -> dict[str, float | int | str]:
        return {
            "model_name": self.model_name,
            "pinball": self.pinball,
            "coverage": self.coverage,
            "mae": self.mae,
            "bias": self.bias,
            "n_origins": self.n_origins,
            "n_observations": self.n_observations,
            "level": self.level,
        }


@dataclass(frozen=True)
class SeriesEvaluation:
    sku_code: str
    location_code: str
    input_hash: str
    metrics: ForecastMetrics


@dataclass(frozen=True)
class EvaluationResult:
    config: EvaluationConfig
    input_hash: str
    series: tuple[SeriesEvaluation, ...]
    aggregate: tuple[ForecastMetrics, ...]


def evaluation_input_hash(
    series: Mapping[tuple[str, str], Sequence[float]],
    config: EvaluationConfig,
    model_names: Sequence[str],
) -> str:
    """Return a stable hash for the exact bounded evaluation request and data."""
    payload = {
        "config": {
            "horizon": config.horizon,
            "min_train": config.min_train,
            "step": config.step,
            "level": config.level,
        },
        "models": sorted(model_names),
        "series": [
            {"sku_code": sku, "location_code": location, "values": [float(v) for v in values]}
            for (sku, location), values in sorted(series.items())
        ],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _validate_forecast(result: ForecastResult, horizon: int) -> None:
    arrays = (result.point, result.lower, result.upper)
    if any(np.asarray(value).shape != (horizon,) for value in arrays):
        raise ValueError("forecast point and intervals must have exactly `horizon` values")
    if any(not np.all(np.isfinite(value)) for value in arrays):
        raise ValueError("forecast values must be finite")
    if np.any(result.point < 0) or np.any(result.lower < 0) or np.any(result.upper < 0):
        raise ValueError("forecast values must be non-negative")
    if np.any(result.lower > result.upper):
        raise ValueError("forecast lower bounds must not exceed upper bounds")


def aggregate_metrics(
    actual: Sequence[float] | np.ndarray,
    predicted: Sequence[float] | np.ndarray,
    lower: Sequence[float] | np.ndarray,
    upper: Sequence[float] | np.ndarray,
    *,
    model_name: str,
    level: float,
    n_origins: int,
) -> ForecastMetrics:
    """Aggregate aligned rolling-origin observations without silently dropping data."""
    y, p, lo, hi = (np.asarray(value, dtype=float).ravel() for value in (actual, predicted, lower, upper))
    if not (y.shape == p.shape == lo.shape == hi.shape) or y.size == 0:
        raise ValueError("actual, predicted and intervals must be non-empty and aligned")
    if n_origins < 1:
        raise ValueError("n_origins must be >= 1")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("actual values must be finite and non-negative")
    return ForecastMetrics(
        model_name=model_name,
        pinball=pinball_loss(y, p, level),
        coverage=interval_coverage(y, lo, hi),
        mae=float(np.mean(np.abs(y - p))),
        bias=float(np.mean(p - y)),
        n_origins=n_origins,
        n_observations=int(y.size),
        level=level,
    )


def evaluate_series(
    values: Sequence[float],
    forecast: ForecastFn,
    config: EvaluationConfig,
    *,
    model_name: str,
) -> ForecastMetrics:
    """Evaluate one series using only the prefix available at each origin."""
    y = _series(values)
    actuals: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    lowers: list[np.ndarray] = []
    uppers: list[np.ndarray] = []
    origins = range(config.min_train, y.size - config.horizon + 1, config.step)
    for origin in origins:
        result = forecast(y[:origin].copy(), config.horizon)
        _validate_forecast(result, config.horizon)
        actuals.append(y[origin : origin + config.horizon])
        predictions.append(np.asarray(result.point, dtype=float))
        lowers.append(np.asarray(result.lower, dtype=float))
        uppers.append(np.asarray(result.upper, dtype=float))
    if not actuals:
        raise ValueError("series does not contain a complete rolling-origin evaluation")
    return aggregate_metrics(
        np.concatenate(actuals),
        np.concatenate(predictions),
        np.concatenate(lowers),
        np.concatenate(uppers),
        model_name=model_name,
        level=config.level,
        n_origins=len(actuals),
    )


def evaluate_dataset(
    series: Mapping[tuple[str, str], Sequence[float]],
    forecasts: Mapping[str, ForecastFn],
    config: EvaluationConfig,
) -> EvaluationResult:
    """Evaluate all bounded series and return per-series plus micro-aggregate metrics."""
    if not series:
        raise ValueError("at least one series is required")
    input_hash = evaluation_input_hash(series, config, tuple(forecasts))
    rows: list[SeriesEvaluation] = []
    aggregate: list[ForecastMetrics] = []
    for model_name, forecast in forecasts.items():
        n_origins = 0
        for (sku_code, location_code), values in sorted(series.items()):
            metrics = evaluate_series(values, forecast, config, model_name=model_name)
            rows.append(SeriesEvaluation(sku_code, location_code, input_hash, metrics))
            n_origins += metrics.n_origins
        # The aggregate is exact, not an approximation: pinball, coverage, mae and bias are all
        # arithmetic means over the same aligned observations, so weighting each series' mean by
        # its observation count reproduces the pooled mean. A non-linear metric (a loss quantile,
        # CVaR, a max) does NOT have this property and must be computed from pooled observations.
        # test_weighted_mean_of_means_equals_the_pooled_mean_for_every_mean_field enforces this
        # for every mean-like field, and derives that set from the dataclass so a new metric is
        # checked automatically.
        model_rows = [row.metrics for row in rows if row.metrics.model_name == model_name]
        total = sum(row.n_observations for row in model_rows)
        aggregate.append(
            ForecastMetrics(
                model_name=model_name,
                pinball=float(sum(row.pinball * row.n_observations for row in model_rows) / total),
                coverage=float(sum(row.coverage * row.n_observations for row in model_rows) / total),
                mae=float(sum(row.mae * row.n_observations for row in model_rows) / total),
                bias=float(sum(row.bias * row.n_observations for row in model_rows) / total),
                n_origins=n_origins,
                n_observations=total,
                level=config.level,
            )
        )
    return EvaluationResult(config, input_hash, tuple(rows), tuple(aggregate))
