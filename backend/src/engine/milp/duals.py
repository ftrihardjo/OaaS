"""Ledger duals and the price of cash (blueprint §12.4).

lambda_t is the shadow price of week t's cash row; Lambda_tau = sum_{t>=tau} lambda_t is what a
payment deferred to tau actually costs. Read from the LP relaxation via PuLP's .pi (confirmed
available by tests/integration/test_solver_capabilities.py), not from a MIP — a MIP has no duals.
"""
from __future__ import annotations

import numpy as np
import pulp

from ..contracts import Option
from .master import MasterModel


def ledger_duals(model: MasterModel, *, time_limit: float = 30.0) -> np.ndarray:
    """Solve a relaxed copy and return lambda_t >= 0, one per week."""
    lp = model.prob.copy()
    for v in lp.variables():
        if v.cat == pulp.LpBinary:
            v.cat = pulp.LpContinuous
            v.lowBound, v.upBound = 0.0, 1.0
    cls = getattr(pulp, "HiGHS", None) or getattr(pulp, "HiGHS_CMD", None)
    lp.solve(cls(msg=False, timeLimit=time_limit))
    names = [f"ledger_{t}" for t in range(model.weeks)]
    raw = np.array([lp.constraints[n].pi for n in names], dtype=float)
    if np.any(~np.isfinite(raw)):
        raise RuntimeError("solver returned no duals for the ledger rows; use the highspy mirror")
    # max with <= rows: relaxing a row cannot hurt, so all duals share one sign. Normalise it.
    if raw.sum() < 0:
        raw = -raw
    return np.maximum(raw, 0.0)


def payment_prices(lam: np.ndarray) -> np.ndarray:
    """Lambda_tau = sum_{t>=tau} lambda_t. Dearer now, cheaper later."""
    return np.cumsum(np.asarray(lam, dtype=float)[::-1])[::-1]


def early_payment_premium(lam: np.ndarray, te: int, tl: int) -> float:
    """Cost of paying at te instead of tl: sum_{te<=t<tl} lambda_t = Lambda_te - Lambda_tl (§12.4)."""
    if not 0 <= te < tl <= len(lam):
        raise ValueError("need 0 <= te < tl <= len(lambda)")
    return float(np.asarray(lam, dtype=float)[te:tl].sum())


def reduced_costs(model: MasterModel, lam: np.ndarray) -> dict[tuple[str, int], float]:
    """RC_o = V_o - sum_tau Lambda_tau cash_o,tau. Negative means the cash price kills the option."""
    big = payment_prices(lam)
    return {(k, j): float(o.value - np.dot(big[:o.cash.size], o.cash))
            for (k, j), _ in model.w.items() for o in (model.options[k][j],)}