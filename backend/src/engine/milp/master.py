"""Master MILP (blueprint §12.3), built directly on highspy.

PuLP 4 owns a native Model that cannot be copied or pickled and changed its construction API,
so the model is assembled as HiGHS columns and rows. Row indices are known by construction,
which is what makes ledger duals exact and lets integrality be relaxed and restored in place.

Rows: (1) choice (2) cumulative cash ledger (3) soft service (4) supplier link (5) MOV
      (6) PO tiers (7) volume (9) CVaR (10) sell-through.
Ablation flags remove a row so the tests can show the bug it prevents.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import highspy
import numpy as np

from ..contracts import Option, PlanResult, PlanStatus, SupplierTerms
from ..ledger import CashLedger
from ..options import SkuOptions

INF = highspy.kHighsInf


@dataclass(frozen=True, eq=False)
class MasterModel:
    highs: Any
    w: dict[tuple[str, int], int]  # column indices
    z: dict[str, int]
    y: dict[tuple[str, int], int]
    ledger_rows: tuple[int, ...]  # row indices
    options: dict[str, tuple[Option, ...]]
    weeks: int
    binary_cols: tuple[int, ...]


def build_master(
    opts: Mapping[str, SkuOptions],
    suppliers: Mapping[str, SupplierTerms],
    ledger: CashLedger,
    scenario_weights: np.ndarray,
    *,
    service_floor: Mapping[str, float] | None = None,
    service_penalty: Mapping[str, float] | None = None,
    volume_cap: float | None = None,
    cvar_floor: float | None = None,
    cvar_alpha: float = 0.90,
    sell_through_target: float | None = None,
    sell_through_budget: float = 0.0,
    link_suppliers: bool = True,
    enforce_tiers: bool = True,
    fee_in_ledger: bool = True,
    cumulative_ledger: bool = True,  # NEW
) -> MasterModel:
    W, keys = ledger.weeks, list(opts)
    p_w = np.asarray(scenario_weights, dtype=float)
    R = p_w.size
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)

    lo: list[float] = []
    up: list[float] = []
    cost: list[float] = []
    kind: list[Any] = []
    binary: list[int] = []

    def col(lb: float, ub: float, c: float, integer: bool) -> int:
        j = len(lo)
        lo.append(lb)
        up.append(ub)
        cost.append(c)
        kind.append(highspy.HighsVarType.kInteger if integer else highspy.HighsVarType.kContinuous)
        if integer:
            binary.append(j)
        return j

    w = {(k, j): col(0.0, 1.0, opts[k].options[j].value, True) for k in keys for j in range(len(opts[k].options))}
    used = sorted({o.supplier for k in keys for o in opts[k].options if o.supplier})
    z = {s: col(0.0, 1.0, -suppliers[s].fixed_fee, True) for s in used}
    y = {(s, t): col(0.0, 1.0, 0.0, True) for s in used for t in range(len(suppliers[s].tiers))}
    sigma = {k: col(0.0, INF, -(service_penalty or {}).get(k, 0.0), False) for k in keys}
    chi = [col(0.0, 1.0, -1e3 * float(p_w[r]), True) for r in range(R)] if sell_through_target is not None else []
    # eta is always allocated (fixed at 0 when CVaR is off) so its type is int, not int | None.
    cvar_on = cvar_floor is not None
    eta = col(-INF if cvar_on else 0.0, INF if cvar_on else 0.0, 0.0, False)
    u = [col(0.0, INF, 0.0, False) for r in range(R)] if cvar_on else []

    n = len(lo)
    h.addVars(n, np.array(lo, dtype=float), np.array(up, dtype=float))
    allc = np.arange(n, dtype=np.int32)
    h.changeColsCost(n, allc, np.array(cost, dtype=float))
    h.changeColsIntegrality(n, allc, np.asarray(kind, dtype=np.uint8))

    nrow = 0

    def row(lb: float, ub: float, terms: Mapping[int, float]) -> int:
        nonlocal nrow
        items = [(j, v) for j, v in terms.items() if v != 0.0]
        idx = np.array([j for j, _ in items], dtype=np.int32)
        val = np.array([v for _, v in items], dtype=float)
        h.addRow(lb, ub, len(items), idx, val)
        nrow += 1
        return nrow - 1

    for k in keys:  # (1)
        row(1.0, 1.0, {w[k, j]: 1.0 for j in range(len(opts[k].options))})

    rows: list[int] = []
    for t in range(W):  # (2) cumulative ledger; cumulative_ledger=False is the §12 error-3 ablation
        terms: dict[int, float] = {}
        for k in keys:
            for j, o in enumerate(opts[k].options):
                v = float(o.cum_cash[t] if cumulative_ledger else o.cash[t])
                if v:
                    terms[w[k, j]] = terms.get(w[k, j], 0.0) + v
        if fee_in_ledger:
            for s in used:
                term = suppliers[s].payment_term_weeks
                due = min(term, W - 1) <= t if cumulative_ledger else min(term, W - 1) == t
                if due and suppliers[s].fixed_fee:
                    terms[z[s]] = terms.get(z[s], 0.0) + suppliers[s].fixed_fee
        if cumulative_ledger:
            cap = float(ledger.capacity[t])
        else:  # ablation: per-week budget, no carryover
            prev = float(ledger.capacity[t - 1]) if t else 0.0
            cap = max(0.0, float(ledger.capacity[t]) - prev)
        rows.append(row(-INF, cap, terms))

    for k in keys:  # (3)
        beta = (service_floor or {}).get(k)
        if beta is not None:
            terms = {w[k, j]: opts[k].options[j].service_level for j in range(len(opts[k].options))}
            terms[sigma[k]] = 1.0
            row(float(beta), INF, terms)

    for k in keys:
        for j, o in enumerate(opts[k].options):
            if o.supplier is None:
                continue
            if link_suppliers:  # (4)
                row(-INF, 0.0, {w[k, j]: 1.0, z[o.supplier]: -1.0})
            if enforce_tiers and o.tier is not None:  # (6c)
                row(-INF, 0.0, {w[k, j]: 1.0, y[o.supplier, o.tier]: -1.0})

    for s in used:
        mem = [(k, j, o) for k in keys for j, o in enumerate(opts[k].options) if o.supplier == s]
        terms = {w[k, j]: o.spend for k, j, o in mem}
        terms[z[s]] = -suppliers[s].mov  # (5)
        row(0.0, INF, terms)
        if enforce_tiers:
            for t, tier in enumerate(suppliers[s].tiers):  # (6a)
                tt = {w[k, j]: o.qual for k, j, o in mem}
                tt[y[s, t]] = -tier.min_qualifying
                row(0.0, INF, tt)
            tt = {y[s, t]: 1.0 for t in range(len(suppliers[s].tiers))}
            tt[z[s]] = -1.0  # (6b)
            row(0.0, 0.0, tt)

    if volume_cap is not None:  # (7)
        row(-INF, float(volume_cap), {w[k, j]: opts[k].options[j].vol for k in keys for j in range(len(opts[k].options))})

    if cvar_floor is not None:  # (9)
        for r in range(R):
            cvar_terms: dict[int, float] = {}
            for k in keys:
                for j in range(len(opts[k].options)):
                    margin = opts[k].options[j].scenario_margin
                    if margin is None:
                        raise ValueError("CVaR requires scenario margins on every option")  # pragma: no cover - native guard
                    cvar_terms[w[k, j]] = float(margin[r])
            cvar_terms[u[r]] = 1.0
            cvar_terms[eta] = -1.0
            row(0.0, INF, cvar_terms)
        cvar_terms = {u[r]: -float(p_w[r]) / (1.0 - cvar_alpha) for r in range(R)}
        cvar_terms[eta] = 1.0
        row(float(cvar_floor), INF, cvar_terms)

    if sell_through_target is not None:  # (10)
        big_m = float(sum(so.cap for so in opts.values())) * sell_through_target + 1.0
        for r in range(R):
            terms = {}
            for k in keys:
                for j, o in enumerate(opts[k].options):
                    if o.scenario_sold is None:
                        raise ValueError(
                            "sell-through target requires scenario sales on every option"
                        )  # pragma: no cover - native guard
                    terms[w[k, j]] = float(o.scenario_sold[r]) - sell_through_target * o.stock_units
            terms[chi[r]] = big_m
            row(0.0, INF, terms)
        row(-INF, float(sell_through_budget), {chi[r]: float(p_w[r]) for r in range(R)})

    return MasterModel(h, w, z, y, tuple(rows), {k: opts[k].options for k in keys}, W, tuple(binary))


def solve_master(model: MasterModel, *, time_limit: float = 30.0, gap: float = 0.01, input_hash: str = "") -> PlanResult:
    h = model.highs
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("mip_rel_gap", float(gap))
    t0 = time.perf_counter()
    run_status = h.run()
    elapsed = time.perf_counter() - t0
    if run_status != highspy.HighsStatus.kOk:
        h.setOptionValue("output_flag", True)
        h.run()  # re-run verbosely: HiGHS prints why it refused the model
        return PlanResult(
            PlanStatus.ERROR, solver_seconds=elapsed, input_hash=input_hash, diagnostics=(f"HiGHS run() returned {run_status}",)
        )
    info = h.getInfo()
    status = h.getModelStatus()
    obj = float(h.getObjectiveValue())
    sol = h.getSolution()
    if not sol.value_valid or not np.isfinite(obj):
        if status == highspy.HighsModelStatus.kInfeasible:
            st = PlanStatus.INFEASIBLE
        elif status == highspy.HighsModelStatus.kTimeLimit:
            st = PlanStatus.TIMEOUT
        else:
            st = PlanStatus.ERROR  # kNotset means "never solved", not "ran out of time"
        return PlanResult(
            st, solver_seconds=elapsed, input_hash=input_hash, diagnostics=(f"no incumbent; HiGHS status {status}",)
        )
    col_value = sol.col_value
    if col_value is None:
        return PlanResult(
            PlanStatus.ERROR, solver_seconds=elapsed, input_hash=input_hash, diagnostics=("HiGHS returned no primal solution",)
        )
    chosen = {k: model.options[k][j] for (k, j), c in model.w.items() if col_value[c] > 0.5}
    proven = status == highspy.HighsModelStatus.kOptimal
    return PlanResult(
        PlanStatus.OPTIMAL if proven else PlanStatus.FEASIBLE,
        objective=obj,
        best_bound=float(getattr(info, "mip_dual_bound", obj)),
        chosen=chosen,
        solver_seconds=elapsed,
        input_hash=input_hash,
    )


def _no_incumbent_status(status: highspy.HighsModelStatus) -> PlanStatus:
    if status == highspy.HighsModelStatus.kInfeasible:
        return PlanStatus.INFEASIBLE
    if status == highspy.HighsModelStatus.kTimeLimit:
        return PlanStatus.TIMEOUT
    return PlanStatus.ERROR
