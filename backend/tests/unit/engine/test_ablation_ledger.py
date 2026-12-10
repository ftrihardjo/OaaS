"""Ablations not covered by test_master.py: cumulative vs per-week caps (blueprint error 3), the
fee row under both ledger modes, and double-pricing cash inside V_o (the options.py rule)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from src.engine.contracts import CashInputs, Option, PlanStatus, SupplierTerms
from src.engine.ledger import baseline_receipts, build_ledger, is_feasible, remaining_capacity
from src.engine.milp.duals import ledger_duals, payment_prices
from src.engine.milp.master import build_master, solve_master
from src.engine.options import SkuOptions, generate_options, reduced_cost
from src.engine.synth import three_sku_two_supplier

pytestmark = pytest.mark.solver


def _dip_ledger():
    """CC = (500, 400, 900): committed payables make capacity DIP in week 1."""
    return build_ledger(CashInputs(500.0, 0.0, np.array([0.0, 0.0, 500.0]), np.array([0.0, 100.0, 0.0])))


def _dip_opts():
    o = Option("K", qty=1, value=100.0, cash=np.array([450.0, 0.0, 0.0]))
    return {"K": SkuOptions("K", (Option.null("K", 3), o), 1)}


def test_per_week_caps_admit_a_plan_the_cumulative_ledger_forbids():
    led, opts, w = _dip_ledger(), _dip_opts(), np.array([1.0])
    np.testing.assert_allclose(led.capacity, [500.0, 400.0, 900.0])
    honest = solve_master(build_master(opts, {}, led, w))
    blind = solve_master(build_master(opts, {}, led, w, cumulative_ledger=False))
    assert honest.status is blind.status is PlanStatus.OPTIMAL
    assert honest.objective == pytest.approx(0.0)    # 450 now survives week 0 but breaches week 1's 400
    assert blind.objective == pytest.approx(100.0)   # per-week budgets never look back
    assert is_feasible(led, honest.chosen.values())
    assert remaining_capacity(led, blind.chosen.values()).min() < -1e-6  # infeasible in reality


def test_fee_row_under_both_ledger_modes():
    led = _dip_ledger()
    o = Option("K", qty=1, value=100.0, cash=np.array([450.0, 0.0, 0.0]), supplier="S", spend=450.0)
    opts = {"K": SkuOptions("K", (Option.null("K", 3), o), 1)}
    sup = {"S": SupplierTerms("S", fixed_fee=20.0, payment_term_weeks=1)}
    w = np.array([1.0])
    cum = solve_master(build_master(opts, sup, led, w))
    per = solve_master(build_master(opts, sup, led, w, cumulative_ledger=False))
    assert cum.status is per.status is PlanStatus.OPTIMAL
    assert per.objective >= cum.objective - 1e-6  # per-week is a relaxation, never tighter


def test_pricing_cash_inside_value_double_counts_it():
    """options.py: V_o is computed at cash_price = 0; the ledger already prices cash. Baking Lambda
    into V_o as well can only lose true value on the same feasible set (honest plan is optimal)."""
    m = three_sku_two_supplier()
    scn = m.make_scenarios(n_scenarios=32)
    opts = generate_options(scn, m.economics, m.supply, m.suppliers, weeks=4, review_days=m.review_days)
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=4), scn.weights, 0.2)
    tight = replace(led, capacity=led.capacity * 0.5)
    if tight.is_short:
        pytest.skip("halved cash already short")
    model = build_master(opts, m.suppliers, tight, scn.weights)
    honest = solve_master(model)  # captured BEFORE ledger_duals relaxes the same Highs object
    big = payment_prices(ledger_duals(model))
    assert big.sum() > 0.0  # cash must actually bind, or the ablation is vacuous
    truth = {(k, j): o.value for k, so in opts.items() for j, o in enumerate(so.options)}
    idx = {(k, o.supplier, o.tier, o.qty): (k, j) for k, so in opts.items() for j, o in enumerate(so.options)}
    doubled = {
        k: SkuOptions(k, tuple(replace(o, value=reduced_cost(o, big)) for o in so.options), so.cap)
        for k, so in opts.items()
    }
    blind = solve_master(build_master(doubled, m.suppliers, tight, scn.weights))
    honest_true = sum(truth[idx[k, o.supplier, o.tier, o.qty]] for k, o in honest.chosen.items())
    blind_true = sum(truth[idx[k, o.supplier, o.tier, o.qty]] for k, o in blind.chosen.items())
    assert blind_true <= honest_true + 1e-6