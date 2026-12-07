"""Master MILP (blueprint §12.3): one option per SKU under a cumulative cash ledger.

Rows
 (1) sum_o w[i,o] = 1
 (2) sum_{i,o} cum_cash[o,t] w[i,o] + sum_s F_s 1{t>=term_s} z[s] <= CC_t
 (3) sum_o SL_o w[i,o] + sigma[i] >= beta[i]
 (4) w[i,o] <= z[s(o)]
 (5) sum_{i,o from s} spend_o w[i,o] >= MOV_s z[s]
 (6) sum qual_o w >= b[s,t] y[s,t];  sum_t y[s,t] = z[s];  w[i,o] <= y[s,tier(o)]
 (7) sum vol_o w <= volume_cap
 (9) u[r] >= eta - sum V_o,r w;  eta - sum p_r u[r]/(1-alpha) >= cvar_floor
(10) sum sold_o,r w >= target * sum stock_o w - M chi[r];  sum p_r chi[r] <= st_budget

The ablation flags exist so the tests can remove a row and show the bug it prevents. They are
not production switches.

F_s is charged in the objective AND in the ledger (fee_in_ledger). The blueprint puts it only in
the objective, which means the plan never pays the fee in cash — see the ablation test.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pulp

from ..contracts import Option, PlanResult, PlanStatus, SupplierTerms
from ..ledger import CashLedger
from ..options import SkuOptions
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping


@dataclass(frozen=True, eq=False)
class MasterModel:
    prob: Any
    w: dict[tuple[str, int], Any]
    z: dict[str, Any]
    y: dict[tuple[str, int], Any]
    ledger_rows: tuple[Any, ...]
    options: dict[str, tuple[Option, ...]]
    weeks: int
    relaxed: Callable[[], "MasterModel"] | None = None


def _var(prob, name, low=0.0, up=None, cat="Binary"):
    """PuLP 4 attaches variables via prob.add_variable; 3.x attaches on first use."""
    add = getattr(prob, "add_variable", None)
    return add(name, low, up, cat=cat) if add is not None else pulp.LpVariable(name, low, up, cat=cat)


def build_master(opts: Mapping[str, SkuOptions], suppliers: Mapping[str, SupplierTerms],
                 ledger: CashLedger, scenario_weights: np.ndarray, *,
                 service_floor: Mapping[str, float] | None = None,
                 service_penalty: Mapping[str, float] | None = None,
                 volume_cap: float | None = None,
                 cvar_floor: float | None = None, cvar_alpha: float = 0.90,
                 sell_through_target: float | None = None, sell_through_budget: float = 0.0,
                 link_suppliers: bool = True, enforce_tiers: bool = True,
                 fee_in_ledger: bool = True,
                 relax: bool = False) -> MasterModel:
    p = pulp.LpProblem("replenishment_lp" if relax else "replenishment_master", pulp.LpMaximize)
    W = ledger.weeks
    p_w = np.asarray(scenario_weights, dtype=float)
    keys = list(opts)

    vcat = pulp.LpContinuous if relax else pulp.LpBinary
    w = {(k, j): _var(p, f"w_{k}_{j}", 0.0, 1.0, vcat)
         for k in keys for j in range(len(opts[k].options))}
    used = sorted({o.supplier for k in keys for o in opts[k].options if o.supplier})
    z = {s: _var(p, f"z_{s}", 0.0, 1.0, vcat) for s in used}
    y = {(s, t): _var(p, f"y_{s}_{t}", 0.0, 1.0, vcat)
         for s in used for t in range(len(suppliers[s].tiers))}
    sigma = {k: _var(p, f"sigma_{k}", low=0.0, up=None, cat="Continuous") for k in keys}
    chi = ([_var(p, f"st_chi_{r}", 0.0, 1.0, vcat) for r in range(p_w.size)]
           if sell_through_target is not None else [])
    st_pen = pulp.lpSum(1e3 * float(p_w[r]) * chi[r] for r in range(len(chi)))

    fee = pulp.lpSum(suppliers[s].fixed_fee * z[s] for s in used)
    pen = pulp.lpSum((service_penalty or {}).get(k, 0.0) * sigma[k] for k in keys)
    p += (pulp.lpSum(opts[k].options[j].value * w[k, j]
                     for k in keys for j in range(len(opts[k].options)))
          - fee - pen - st_pen)
    
    for k in keys:                                                     # (1)
        p += pulp.lpSum(w[k, j] for j in range(len(opts[k].options))) == 1, f"choice_{k}"

    rows = []
    for t in range(W):                                                 # (2)
        lhs = pulp.lpSum(float(opts[k].options[j].cum_cash[t]) * w[k, j]
                         for k in keys for j in range(len(opts[k].options)))
        if fee_in_ledger:
            lhs += pulp.lpSum(suppliers[s].fixed_fee * z[s]
                              for s in used if suppliers[s].payment_term_weeks <= t)
        c = lhs <= float(ledger.capacity[t])
        c.name = f"ledger_{t}"
        p += c                        # addConstraint keeps the name and the object identity
        rows.append(c)

    for k in keys:                                                     # (3)
        beta = (service_floor or {}).get(k)
        if beta is not None:
            p += (pulp.lpSum(opts[k].options[j].service_level * w[k, j]
                             for j in range(len(opts[k].options))) + sigma[k] >= beta), f"service_{k}"

    for k in keys:
        for j, o in enumerate(opts[k].options):
            if o.supplier is None:
                continue
            if link_suppliers:                                         # (4)
                p += w[k, j] <= z[o.supplier], f"link_{k}_{j}"
            if enforce_tiers and o.tier is not None:                   # (6c)
                p += w[k, j] <= y[o.supplier, o.tier], f"tierlink_{k}_{j}"

    for s in used:
        members = [(k, j, o) for k in keys for j, o in enumerate(opts[k].options) if o.supplier == s]
        p += pulp.lpSum(o.spend * w[k, j] for k, j, o in members) >= suppliers[s].mov * z[s], f"mov_{s}"
        if enforce_tiers:
            for t, tier in enumerate(suppliers[s].tiers):              # (6a)
                p += (pulp.lpSum(o.qual * w[k, j] for k, j, o in members)
                      >= tier.min_qualifying * y[s, t]), f"tierqual_{s}_{t}"
            p += pulp.lpSum(y[s, t] for t in range(len(suppliers[s].tiers))) == z[s], f"tierone_{s}"

    if volume_cap is not None:                                         # (7)
        p += pulp.lpSum(opts[k].options[j].vol * w[k, j]
                        for k in keys for j in range(len(opts[k].options))) <= volume_cap, "volume"

    if cvar_floor is not None:                                         # (9)
        R = p_w.size
        eta = _var(p, "cvar_eta", low=None, up=None, cat="Continuous")
        u = [_var(p, f"cvar_u_{r}", low=0.0, up=None, cat="Continuous") for r in range(R)]
        for r in range(R):
            profit = pulp.lpSum(float(opts[k].options[j].scenario_margin[r]) * w[k, j]
                                for k in keys for j in range(len(opts[k].options)))
            p += u[r] >= eta - profit, f"cvar_tail_{r}"
        p += eta - pulp.lpSum(float(p_w[r]) * u[r] for r in range(R)) / (1.0 - cvar_alpha) >= cvar_floor, "cvar_floor"

    if sell_through_target is not None:                                # (10)
        R = p_w.size
        big_m = float(sum(so.cap for so in opts.values())) * sell_through_target + 1.0
        for r in range(R):
            sold = pulp.lpSum(float(opts[k].options[j].scenario_sold[r]) * w[k, j]
                              for k in keys for j in range(len(opts[k].options)))
            stock = pulp.lpSum(opts[k].options[j].stock_units * w[k, j]
                               for k in keys for j in range(len(opts[k].options)))
            p += sold >= sell_through_target * stock - big_m * chi[r], f"sellthrough_{r}"
        p += pulp.lpSum(float(p_w[r]) * chi[r] for r in range(R)) <= sell_through_budget, "st_budget"

    rebuild = partial(build_master, opts, suppliers, ledger, scenario_weights,
                      service_floor=service_floor, service_penalty=service_penalty,
                      volume_cap=volume_cap, cvar_floor=cvar_floor, cvar_alpha=cvar_alpha,
                      sell_through_target=sell_through_target,
                      sell_through_budget=sell_through_budget,
                      link_suppliers=link_suppliers, enforce_tiers=enforce_tiers,
                      fee_in_ledger=fee_in_ledger, relax=True)
    return MasterModel(p, w, z, y, tuple(rows), {k: opts[k].options for k in keys}, W, rebuild)


def solve_master(model: MasterModel, *, time_limit: float = 30.0, gap: float = 0.01,
                 input_hash: str = "") -> PlanResult:
    cls = getattr(pulp, "HiGHS", None) or getattr(pulp, "HiGHS_CMD", None)
    if cls is None:
        raise RuntimeError("this PuLP exposes no HiGHS solver class")
    import time
    t0 = time.perf_counter()
    model.prob.solve(cls(msg=False, timeLimit=time_limit, gapRel=gap))
    elapsed = time.perf_counter() - t0

    chosen: dict[str, Option] = {}
    for (k, j), var in model.w.items():
        if (var.value() or 0.0) > 0.5:
            chosen[k] = model.options[k][j]
    obj = pulp.value(model.prob.objective)
    if obj is None:
        status = PlanStatus.INFEASIBLE if model.prob.status == pulp.LpStatusInfeasible else PlanStatus.TIMEOUT
        return PlanResult(status, solver_seconds=elapsed, input_hash=input_hash,
                          diagnostics=(f"no incumbent; PuLP status {pulp.LpStatus[model.prob.status]}",))
    proven = getattr(pulp, "LpSolutionOptimal", 1)
    status = PlanStatus.OPTIMAL if getattr(model.prob, "sol_status", proven) == proven else PlanStatus.FEASIBLE
    return PlanResult(status, objective=float(obj), chosen=chosen,
                      solver_seconds=elapsed, input_hash=input_hash)