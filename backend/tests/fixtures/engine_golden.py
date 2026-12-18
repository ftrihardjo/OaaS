"""Canonical golden instance for the master MILP (blueprint §12.9).

3 SKUs, 2 suppliers, 471 options: A and B from S1 (6% PO tier at a qualifying-spend threshold),
C from S2 (a 10% tier at 1e9 -- unreachable, so it must never be taken). Storage caps every SKU
at 78 units, case pack 1, MOQ 1 -> 78 quantities x 2 tiers + 1 null = 157 options per SKU.

Freeze (once, on the pinned lockfile): uv run python -m tests.fixtures.engine_golden
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.engine.contracts import CashInputs, Option, PriceTier, SkuEconomics, SkuSupply, SupplierTerms
from src.engine.ledger import build_ledger
from src.engine.milp.master import build_master, solve_master
from src.engine.milp.runner import solve_inline
from src.engine.options import SkuOptions, generate_options
from src.engine.synth import SyntheticMerchant, lognormal_qf, nb_daily_qf

WEEKS = 4
GOLDEN_PATH = Path(__file__).parent / "golden" / "tier_master.json"


def golden_merchant(threshold: float) -> SyntheticMerchant:
    econ = {
        "A": SkuEconomics(10.0, 6.0, leftover_value=6.0, holding_cost=0.1),
        "B": SkuEconomics(14.0, 8.0, leftover_value=8.0, holding_cost=0.1),
        "C": SkuEconomics(12.0, 7.0, leftover_value=7.0, holding_cost=0.1),
    }
    supply = {"A": SkuSupply("A", "S1", 1, 1), "B": SkuSupply("B", "S1", 1, 1), "C": SkuSupply("C", "S2", 1, 1)}
    suppliers = {
        "S1": SupplierTerms(
            "S1",
            mov=0.0,
            payment_term_weeks=0,
            lead_time=lognormal_qf(5, 1.5),
            tiers=(PriceTier(0.0, 0.0), PriceTier(float(threshold), 0.06)),
        ),
        "S2": SupplierTerms(
            "S2",
            mov=0.0,
            payment_term_weeks=1,
            lead_time=lognormal_qf(7, 2),
            tiers=(PriceTier(0.0, 0.0), PriceTier(1e9, 0.10)),
        ),
    }
    dem = {"A": nb_daily_qf(12.0, 0.15), "B": nb_daily_qf(8.0, 0.20), "C": nb_daily_qf(10.0, 0.15)}
    cash = CashInputs(700.0, 0.0, np.array([0.0, 150.0, 150.0, 150.0]), np.zeros(WEEKS))
    return SyntheticMerchant(7, ("A", "B", "C"), econ, supply, suppliers, dem, cash=cash)


def golden_instance(threshold: float):
    """(opts, suppliers, ledger, weights). Deterministic given the threshold."""
    m = golden_merchant(threshold)
    scn = m.make_scenarios(n_scenarios=64, seed=7)
    opts = generate_options(
        scn,
        m.economics,
        m.supply,
        m.suppliers,
        weeks=WEEKS,
        review_days=m.review_days,
        max_points=79,
        storage_cap=78,
        unit_volume=1.0,
    )
    led = build_ledger(m.cash)  # deterministic bridge: no receipts -> CC = (700, 850, 1000, 1150)
    return opts, m.suppliers, led, scn.weights


def _qual_by_supplier(plan) -> dict[str, float]:
    out: dict[str, float] = {}
    for o in plan.chosen.values():
        if o.supplier:
            out[o.supplier] = out.get(o.supplier, 0.0) + o.qual
    return out


def freeze() -> dict:
    out: dict = {"weeks": WEEKS, "n_options": sum(len(s.options) for s in golden_instance(500.0)[0].values())}
    for label, thr in (("tier500", 500.0), ("tier900", 900.0)):
        opts, sup, led, w = golden_instance(thr)
        plan = solve_inline(opts, sup, led, w)
        assert plan.status.value == "optimal", plan.diagnostics
        out[label] = {
            "objective": round(plan.objective, 6),
            "lp_objective": round(plan.lp_objective, 6),
            "lam": [round(float(x), 6) for x in plan.cash_duals],
            "chosen": {k: {"qty": o.qty, "tier": o.tier, "supplier": o.supplier} for k, o in sorted(plan.chosen.items())},
            "qual_s1": round(_qual_by_supplier(plan).get("S1", 0.0), 6),
        }
    opts, sup, led, w = golden_instance(900.0)
    loose = solve_master(build_master(opts, sup, led, w, enforce_tiers=False))
    out["ablated900"] = {
        "objective": round(loose.objective, 6),
        "qual_s1": round(_qual_by_supplier(loose).get("S1", 0.0), 6),
    }

    # early-payment golden: X pays 90 now (10% off 100) or 100 in week 1; Y and Z fill week-0 cash;
    # W is the marginal unfunded use, so lambda_0 = 0.5 exactly and the exact rule rejects the discount.
    def opt(k, v, cash):
        return Option(k, qty=1, value=v, cash=np.array(cash, dtype=float))

    eo = {
        "X": SkuOptions("X", (Option.null("X", 2), opt("X", 20.0, [90.0, 0.0]), opt("X", 10.0, [0.0, 100.0])), 1),
        "Y": SkuOptions("Y", (Option.null("Y", 2), opt("Y", 100.0, [50.0, 0.0])), 1),
        "Z": SkuOptions("Z", (Option.null("Z", 2), opt("Z", 60.0, [50.0, 0.0])), 1),
        "W": SkuOptions("W", (Option.null("W", 2), opt("W", 50.0, [100.0, 0.0])), 1),
    }
    eled = build_ledger(CashInputs(100.0, 0.0, np.array([0.0, 200.0]), np.zeros(2)))
    eplan = solve_inline(eo, {}, eled, np.array([1.0]))
    out["early_payment"] = {
        "objective": round(eplan.objective, 6),
        "lam": [round(float(x), 6) for x in eplan.cash_duals],
        "x_cash_week": int(np.argmax(eplan.chosen["X"].cash)),
    }
    return out


if __name__ == "__main__":
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    data = freeze()
    GOLDEN_PATH.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(json.dumps(data, indent=2, sort_keys=True))
