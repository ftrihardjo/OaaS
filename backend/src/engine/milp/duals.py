"""Ledger duals and the price of cash (blueprint §12.4).

lambda_t is the shadow price of week t's cash row; Lambda_tau = sum_{t>=tau} lambda_t is what a
payment deferred to tau actually costs. Read from the LP relaxation via PuLP's .pi, not from a
MIP — a MIP has no duals.
"""
from __future__ import annotations

import numpy as np
import pulp

from .master import MasterModel


def ledger_duals(model: MasterModel, *, time_limit: float = 30.0) -> np.ndarray:
    """Rebuild the model with continuous choice variables and read lambda_t >= 0 per week.

    PuLP 4 owns a native HiGHS Model, so the problem can be neither .copy()'d (shares variables)
    nor deepcopied (cannot pickle). Rebuilding from the same builder is the only safe relaxation,
    and it hands back ledger_rows that already point at the right constraint objects.
    """
    if model.relaxed is None:
        raise ValueError("model built without a rebuild hook; cannot relax it")
    lp = model.relaxed()
    cls = getattr(pulp, "HiGHS", None) or getattr(pulp, "HiGHS_CMD", None)
    if cls is None:
        raise RuntimeError("this PuLP exposes no HiGHS solver class")
    lp.prob.solve(cls(msg=False, timeLimit=time_limit))
    bad = [type(c).__name__ for c in lp.ledger_rows if not hasattr(c, "pi")]
    if bad:
        raise TypeError(f"ledger_rows holds {bad}, not LpConstraint; build_master must construct "
                        f"rows with pulp.LpConstraint(...)")
    raw = np.array([c.pi for c in lp.ledger_rows], dtype=float)
    if np.any(~np.isfinite(raw)):
        raise RuntimeError("solver returned no duals for the ledger rows; use the highspy mirror")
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