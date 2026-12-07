"""Ledger duals and the price of cash (blueprint §12.4).

lambda_t is the shadow price of week t's cash row; Lambda_tau = sum_{t>=tau} lambda_t is what a
payment deferred to tau actually costs. Read from the LP relaxation via PuLP's .pi, not from a
MIP — a MIP has no duals.
"""
from __future__ import annotations

import copy

import numpy as np
import pulp

from .master import MasterModel


def _constraint_by_name(prob, name):
    """PuLP <=3.x exposes prob.constraints as a dict; 4.x makes it a method returning either."""
    cons = prob.constraints
    if callable(cons):
        cons = cons()
    if hasattr(cons, "get"):
        c = cons.get(name)
        if c is not None:
            return c
        items = cons.values()
    else:
        items = cons
    for c in items:
        if getattr(c, "name", None) == name:
            return c
    raise KeyError(f"no constraint named {name!r}")


def ledger_duals(model: MasterModel, *, time_limit: float = 30.0) -> np.ndarray:
    """Solve a relaxed DEEPCOPY and return lambda_t >= 0, one per week.

    deepcopy, not .copy(): PuLP's copy shares LpVariable objects, so setting cat=Continuous on
    the copy would relax the master too and every later solve would return a fractional plan.
    """
    lp = copy.deepcopy(model.prob)
    lp.name = f"{model.prob.name}_lp"
    # Relax exactly the choice variables. sigma / eta / u must keep their own bounds: a service
    # shortfall can exceed 1, so a blanket clamp to [0, 1] would be wrong.
    for v in lp.variables():
        if v.name.startswith(("w_", "z_", "y_", "st_chi_")):
            v.cat = pulp.LpContinuous
            v.lowBound, v.upBound = 0.0, 1.0
    cls = getattr(pulp, "HiGHS", None) or getattr(pulp, "HiGHS_CMD", None)
    if cls is None:
        raise RuntimeError("this PuLP exposes no HiGHS solver class")
    lp.solve(cls(msg=False, timeLimit=time_limit))
    raw = np.array([_constraint_by_name(lp, f"ledger_{t}").pi for t in range(model.weeks)],
                   dtype=float)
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
    out: dict[tuple[str, int], float] = {}
    for (k, j) in model.w:
        o = model.options[k][j]
        out[k, j] = float(o.value - np.dot(big[:o.cash.size], o.cash))
    return out