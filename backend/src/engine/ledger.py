"""Cash ledger (blueprint §12.3).

CC_t = opening - min_balance + q_kappa( sum_{tau<=t} receipts_tau ) - sum_{tau<=t} payables_tau

The quantile is taken on the CUMULATIVE receipts, never as a sum of weekly quantiles: VaR is not
subadditive, so the two differ in a direction you cannot sign in advance. Receipts are baseline
(no replenishment): existing stock depletes against demand and is never refilled, which is
conservative and avoids the fixed point of pricing new stock with the revenue it generates.

A negative CC_t is reported, not raised: the merchant is already short before buying anything.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from .contracts import CashInputs, Option, ScenarioSet, SkuEconomics


def weighted_quantile(x: np.ndarray, w: np.ndarray, kappa: float) -> float:
    """Generalized inverse of the weighted empirical CDF. Same convention (and same cumulative
    mass rounding) as QuantileFunction.from_samples, so the two never disagree at a knot."""
    x = np.asarray(x, dtype=float).ravel()
    w = np.asarray(w, dtype=float).ravel()
    if x.shape != w.shape or x.size == 0:
        raise ValueError("x and w must be non-empty and of equal length")
    if not 0.0 < kappa < 1.0:
        raise ValueError("kappa must be strictly inside (0, 1)")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative with positive sum")
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order] / w.sum()
    cum = np.round(np.cumsum(ws), 12)
    cum[-1] = 1.0
    idx = int(np.searchsorted(cum, kappa, side="left"))
    return float(xs[min(idx, xs.size - 1)])


def baseline_receipts(scn: ScenarioSet, economics: Mapping[str, SkuEconomics], *, weeks: int,
                      collection_lag_weeks: int = 0, days_per_week: int = 7) -> np.ndarray:
    """(R, weeks) cash collected from selling existing stock, with no replenishment.

    Cumulative sales are capped at the inventory position, so served = diff(min(cumsum(d), ip)).
    Revenue earned in week t is collected in week t + lag; anything past the horizon is dropped.
    """
    if weeks < 1 or days_per_week < 1 or collection_lag_weeks < 0:
        raise ValueError("weeks and days_per_week must be >= 1 and the lag non-negative")
    R, _, H = scn.daily.shape
    served = np.empty((R, len(scn.keys), H), dtype=float)
    for i, key in enumerate(scn.keys):
        ip = max(0.0, float(economics[key].inventory_position))
        cs = np.cumsum(scn.daily[:, i, :].astype(float), axis=1)
        capped = np.concatenate([np.zeros((R, 1)), np.minimum(cs, ip)], axis=1)
        served[:, i, :] = np.diff(capped, axis=1)
    price = np.array([economics[k].price for k in scn.keys], dtype=float)
    revenue = (served * price[None, :, None]).sum(axis=1)
    out = np.zeros((R, weeks), dtype=float)
    for t in range(weeks):
        lo = (t - collection_lag_weeks) * days_per_week
        hi = lo + days_per_week
        a, b = max(0, lo), min(H, hi)
        if b > a:
            out[:, t] = revenue[:, a:b].sum(axis=1)
    return out


def cumulative_receipt_quantiles(receipts: np.ndarray, weights: np.ndarray,
                                 kappa: float) -> np.ndarray:
    """q_kappa of the CUMULATIVE receipts, one quantile per week — not a sum of weekly quantiles."""
    rec = np.asarray(receipts, dtype=float)
    if rec.ndim != 2:
        raise ValueError("receipts must be 2-D (scenarios, weeks)")
    cum = np.cumsum(rec, axis=1)
    return np.array([weighted_quantile(cum[:, t], weights, kappa) for t in range(rec.shape[1])])


@dataclass(frozen=True, eq=False)
class CashLedger:
    capacity: np.ndarray          # (W,) cumulative cash available for purchases
    receipts_q: np.ndarray        # (W,) cumulative receipt quantiles
    payables_cum: np.ndarray      # (W,)
    opening_cash: float
    min_balance: float
    kappa: float

    def __post_init__(self) -> None:
        for name in ("capacity", "receipts_q", "payables_cum"):
            a = np.asarray(getattr(self, name), dtype=float)
            if a.ndim != 1 or not np.all(np.isfinite(a)):
                raise ValueError(f"{name} must be a finite 1-D array")
            object.__setattr__(self, name, a)
        if not (self.capacity.shape == self.receipts_q.shape == self.payables_cum.shape):
            raise ValueError("ledger arrays must have the same length")
        if self.capacity.size == 0:
            raise ValueError("the ledger needs at least one week")

    @property
    def weeks(self) -> int:
        return int(self.capacity.size)

    @property
    def shortfall_weeks(self) -> tuple[int, ...]:
        return tuple(int(t) for t in np.flatnonzero(self.capacity < 0.0))

    @property
    def is_short(self) -> bool:
        return bool(self.shortfall_weeks)


def build_ledger(cash: CashInputs, receipts: np.ndarray | None = None,
                 weights: np.ndarray | None = None, kappa: float = 0.20) -> CashLedger:
    """With no scenarios this reduces exactly to CashInputs.capacity (the deterministic bridge)."""
    payables = np.asarray(cash.payables, dtype=float)
    if receipts is None:
        rq = np.cumsum(np.asarray(cash.inflows, dtype=float))
    else:
        rec = np.asarray(receipts, dtype=float)
        if rec.ndim != 2 or rec.shape[1] != payables.size:
            raise ValueError("receipts must be (scenarios, weeks) matching the payables horizon")
        w = np.full(rec.shape[0], 1.0 / rec.shape[0]) if weights is None else np.asarray(weights, float)
        rq = cumulative_receipt_quantiles(rec, w, kappa)
    pay_cum = np.cumsum(payables)
    cap = cash.opening_cash - cash.min_balance + rq - pay_cum
    return CashLedger(cap, rq, pay_cum, float(cash.opening_cash), float(cash.min_balance), float(kappa))


def remaining_capacity(ledger: CashLedger, options: Sequence[Option]) -> np.ndarray:
    """Capacity left after the chosen options' payments. Negative entries are the violated weeks."""
    spend = np.zeros(ledger.weeks)
    for o in options:
        if o.cash.size != ledger.weeks:
            raise ValueError("every option's cash vector must span the ledger horizon")
        spend += o.cash
    return ledger.capacity - np.cumsum(spend)


def is_feasible(ledger: CashLedger, options: Sequence[Option], tol: float = 1e-6) -> bool:
    return bool(np.all(remaining_capacity(ledger, options) >= -tol))