"""Pure historical replenishment simulation for read-only shadow evaluation."""

from __future__ import annotations

from collections.abc import Sequence, Mapping
from dataclasses import dataclass
from math import ceil

import numpy as np

from .evaluation import EvaluationConfig, ForecastFn
from .forecast import _series


@dataclass(frozen=True)
class ShadowPolicyMetrics:
    order_qty: int
    sold_units: float
    stockout_units: float
    ending_inventory: float
    waste_units: float
    spend: float
    service_level: float
    contribution: float

    def as_dict(self) -> dict[str, float | int]:
        return {
            "order_qty": self.order_qty,
            "sold_units": self.sold_units,
            "stockout_units": self.stockout_units,
            "ending_inventory": self.ending_inventory,
            "waste_units": self.waste_units,
            "spend": self.spend,
            "service_level": self.service_level,
            "contribution": self.contribution,
        }


@dataclass(frozen=True)
class ShadowComparison:
    origin: int
    candidate_model: str
    baseline_model: str
    candidate: ShadowPolicyMetrics
    baseline: ShadowPolicyMetrics

    def as_dict(self) -> dict[str, object]:
        candidate = self.candidate.as_dict()
        baseline = self.baseline.as_dict()
        return {
            "origin": self.origin,
            "candidate": candidate,
            "baseline": baseline,
            "delta": {
                key: float(candidate[key]) - float(baseline[key])
                for key in ("stockout_units", "waste_units", "spend", "service_level", "contribution")
            },
        }


def simulate_replenishment(
    actual: Sequence[float] | np.ndarray,
    forecast: Sequence[float] | np.ndarray,
    *,
    initial_inventory: float = 0.0,
    unit_cost: float = 1.0,
    unit_margin: float = 1.0,
) -> ShadowPolicyMetrics:
    """Simulate one order before a future demand window.

    The order is based only on the supplied forecast and inventory. Actual demand
    is consumed after the decision and is never used to calculate the order.
    Unsold inventory is reported as a conservative waste proxy for the bounded
    pilot; shelf-life-aware waste can replace this policy later.
    """
    y = _series(actual)
    predicted = np.asarray(forecast, dtype=float).ravel()
    if predicted.shape != y.shape:
        raise ValueError("actual and forecast windows must align")
    if not np.all(np.isfinite(predicted)) or np.any(predicted < 0):
        raise ValueError("forecast values must be finite and non-negative")
    if initial_inventory < 0 or unit_cost < 0 or unit_margin < 0:
        raise ValueError("inventory and economic parameters must be non-negative")

    order_qty = int(ceil(max(0.0, float(predicted.sum()) - initial_inventory)))
    available = float(initial_inventory + order_qty)
    sold = 0.0
    for demand in y:
        period_sold = min(available, float(demand))
        sold += period_sold
        available -= period_sold
    total_demand = float(y.sum())
    stockout = total_demand - sold
    service = 1.0 if total_demand == 0 else sold / total_demand
    return _consume(y, order_qty, initial_inventory, unit_cost, unit_margin)


def simulate_shadow_dataset(
    series: dict[tuple[str, str], Sequence[float]],
    candidate: tuple[str, ForecastFn],
    baseline: tuple[str, ForecastFn],
    config: EvaluationConfig,
    *,
    initial_inventory: float = 0.0,
    unit_cost: float = 1.0,
    unit_margin: float = 1.0,
) -> dict[tuple[str, str], tuple[ShadowComparison, ...]]:
    """Run candidate and merchant-baseline plans at every valid historical origin."""
    if not series:
        raise ValueError("at least one series is required")
    results: dict[tuple[str, str], tuple[ShadowComparison, ...]] = {}
    for key, values in sorted(series.items()):
        y = _series(values)
        rows: list[ShadowComparison] = []
        for origin in range(config.min_train, y.size - config.horizon + 1, config.step):
            train = y[:origin].copy()
            actual = y[origin : origin + config.horizon]
            candidate_forecast = candidate[1](train, config.horizon)
            baseline_forecast = baseline[1](train, config.horizon)
            candidate_metrics = simulate_replenishment(
                actual,
                candidate_forecast.point,
                initial_inventory=initial_inventory,
                unit_cost=unit_cost,
                unit_margin=unit_margin,
            )
            baseline_metrics = simulate_replenishment(
                actual,
                baseline_forecast.point,
                initial_inventory=initial_inventory,
                unit_cost=unit_cost,
                unit_margin=unit_margin,
            )
            rows.append(
                ShadowComparison(
                    origin=origin,
                    candidate_model=candidate[0],
                    baseline_model=baseline[0],
                    candidate=candidate_metrics,
                    baseline=baseline_metrics,
                )
            )
        if not rows:
            raise ValueError("series does not contain a complete rolling-origin evaluation")
        results[key] = tuple(rows)
    return results


def _consume(
    y: np.ndarray, order_qty: int, initial_inventory: float, unit_cost: float, unit_margin: float
) -> ShadowPolicyMetrics:
    """One accounting path for both forecast-driven and decided orders."""
    available = float(initial_inventory + order_qty)
    sold = 0.0
    for demand in y:
        period_sold = min(available, float(demand))
        sold += period_sold
        available -= period_sold
    total_demand = float(y.sum())
    stockout = total_demand - sold
    service = 1.0 if total_demand == 0 else sold / total_demand
    return ShadowPolicyMetrics(
        order_qty=order_qty,
        sold_units=sold,
        stockout_units=stockout,
        ending_inventory=available,
        waste_units=available,
        spend=order_qty * unit_cost,
        service_level=service,
        contribution=sold * unit_margin - order_qty * unit_cost,
    )


def simulate_order(
    actual: Sequence[float] | np.ndarray,
    order_qty: int,
    *,
    initial_inventory: float = 0.0,
    unit_cost: float = 1.0,
    unit_margin: float = 1.0,
) -> ShadowPolicyMetrics:
    """Simulate an already-decided order against a future demand window.

    The quantity is taken as given -- the merchant's actual PO, or a plan's chosen quantity --
    so nothing here re-derives it from demand. Accounting is shared with simulate_replenishment,
    which is what makes the two comparable.
    """
    y = _series(actual)
    if isinstance(order_qty, bool) or not isinstance(order_qty, (int, np.integer)):
        raise ValueError("order_qty must be a whole number of units")
    if order_qty < 0:
        raise ValueError("order_qty must be non-negative")
    if initial_inventory < 0 or unit_cost < 0 or unit_margin < 0:
        raise ValueError("inventory and economic parameters must be non-negative")
    return _consume(y, int(order_qty), initial_inventory, unit_cost, unit_margin)


def simulate_decided_orders(
    series: dict[tuple[str, str], Sequence[float]],
    candidate: tuple[str, Mapping[int, int]],
    baseline: tuple[str, Mapping[int, int]],
    config: EvaluationConfig,
    *,
    initial_inventory: float = 0.0,
    unit_cost: float = 1.0,
    unit_margin: float = 1.0,
) -> dict[tuple[str, str], tuple[ShadowComparison, ...]]:
    """Replay decided quantities per origin on both sides.

    A missing origin is an error, not a silent zero: "the merchant ordered nothing" must be a
    recorded 0, distinct from a week nobody logged.
    """
    if not series:
        raise ValueError("at least one series is required")
    results: dict[tuple[str, str], tuple[ShadowComparison, ...]] = {}
    for key, values in sorted(series.items()):
        y = _series(values)
        rows: list[ShadowComparison] = []
        for origin in range(config.min_train, y.size - config.horizon + 1, config.step):
            actual = y[origin : origin + config.horizon]
            for name, quantities in (candidate, baseline):
                if origin not in quantities:
                    raise ValueError(f"{name} has no decided quantity for {key} at origin {origin}")
            rows.append(
                ShadowComparison(
                    origin=origin,
                    candidate_model=candidate[0],
                    baseline_model=baseline[0],
                    candidate=simulate_order(
                        actual, candidate[1][origin],
                        initial_inventory=initial_inventory, unit_cost=unit_cost, unit_margin=unit_margin,
                    ),
                    baseline=simulate_order(
                        actual, baseline[1][origin],
                        initial_inventory=initial_inventory, unit_cost=unit_cost, unit_margin=unit_margin,
                    ),
                )
            )
        if not rows:
            raise ValueError("series does not contain a complete rolling-origin evaluation")
        results[key] = tuple(rows)
    return results