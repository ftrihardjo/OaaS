"""Ledger duals and the price of cash (blueprint §12.4).

lambda_t is the shadow price of week t's cash row; Lambda_tau = sum_{t>=tau} lambda_t is what a
payment deferred to tau actually costs. Read from the LP relaxation via PuLP's .pi, not from a
MIP — a MIP has no duals.
"""
from __future__ import annotations

import numpy as np
import highspy

from .master import MasterModel


def ledger_duals(model: MasterModel, *, time_limit: float = 30.0) -> np.ndarray:
    """Relax the choice columns, solve the LP, read row duals, restore integrality.

    No copy and no rebuild: PuLP 4 could do neither, and HiGHS lets integrality be changed on
    the live model. Row indices come from build_master, so there is no name lookup to break.
    """
    h = model.highs
    cols = np.array(model.binary_cols, dtype=np.int32)
    n = cols.size
    h.setOptionValue("time_limit", float(time_limit))
    try:
        h.changeColsIntegrality(n, cols, [highspy.HighsVarType.kContinuous] * n)
        h.run()
        sol = h.getSolution()
        if not sol.dual_valid:
            raise RuntimeError("HiGHS returned no duals for the relaxed ledger rows")
        raw = np.array([sol.row_dual[r] for r in model.ledger_rows], dtype=float)
    finally:
        h.changeColsIntegrality(n, cols, [highspy.HighsVarType.kInteger] * n)
    if np.any(~np.isfinite(raw)):
        raise RuntimeError("non-finite ledger duals")
    if raw.sum() < 0:            # max with <= rows: one shared sign; normalise to lambda >= 0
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


def reduced_costs(model: MasterModel, big_lambda: np.ndarray) -> dict[tuple[str, int], float]:
    """RC_o = V_o - sum_tau Lambda_tau cash_o,tau. Negative means the cash price kills the option.

    Takes Lambda (the SUFFIX SUMS), exactly like options.reduced_cost — not lambda. Call
    payment_prices(ledger_duals(model)) once at the boundary and pass the result to both.
    """
    big = np.asarray(big_lambda, dtype=float)
    out: dict[tuple[str, int], float] = {}
    for (k, j) in model.w:
        o = model.options[k][j]
        out[k, j] = float(o.value - np.dot(big[:o.cash.size], o.cash))
    return out