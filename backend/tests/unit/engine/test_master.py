"""Ablation tests for the master MILP (blueprint §12.3, §12.9).

These are the load-bearing tests: a missing row produces a plan that looks optimal and is not
feasible. Each ablation removes one row and asserts the bug it prevents actually reappears.
"""

from __future__ import annotations

import types
from dataclasses import replace

import highspy
import numpy as np
import pytest

from src.engine.contracts import CashInputs, Option, PlanStatus, SupplierTerms
from src.engine.ledger import CashLedger, baseline_receipts, build_ledger
from src.engine.milp.duals import early_payment_premium, ledger_duals, payment_prices, reduced_costs
from src.engine.milp.master import MasterModel, _no_incumbent_status, build_master, solve_master
from src.engine.options import SkuOptions, generate_options, reduced_cost
from src.engine.synth import make_merchant, three_sku_two_supplier


def _stub_model(status, *, run_ok=True, value_valid=True, obj=1.0, col_value=None):
    h = types.SimpleNamespace(
        setOptionValue=lambda *a, **k: None,
        run=lambda: highspy.HighsStatus.kOk if run_ok else highspy.HighsStatus.kError,
        getInfo=lambda: types.SimpleNamespace(),
        getModelStatus=lambda: status,
        getObjectiveValue=lambda: obj,
        getSolution=lambda: types.SimpleNamespace(value_valid=value_valid, col_value=col_value),
    )
    return MasterModel(highs=h, w={}, z={}, y={}, ledger_rows=(), options={}, weeks=1, binary_cols=())


def test_solve_master_run_status_error():
    assert solve_master(_stub_model(highspy.HighsModelStatus.kNotset, run_ok=False)).status is PlanStatus.ERROR


@pytest.mark.parametrize(
    "hs,expected",
    [
        (highspy.HighsModelStatus.kTimeLimit, PlanStatus.TIMEOUT),
        (highspy.HighsModelStatus.kNotset, PlanStatus.ERROR),
    ],
)
def test_solve_master_no_incumbent_mapping(hs, expected):
    assert solve_master(_stub_model(hs, value_valid=False, obj=float("nan"))).status is expected


def test_solve_master_no_primal_solution():
    m = _stub_model(highspy.HighsModelStatus.kOptimal, value_valid=True, obj=1.0, col_value=None)
    assert solve_master(m).status is PlanStatus.ERROR


pytestmark = pytest.mark.solver
WEEKS = 4


def _instance(seed=0, n_skus=3):
    m = make_merchant(n_skus, 2, seed=seed, weeks=WEEKS)
    scn = m.make_scenarios(n_scenarios=32)
    opts = generate_options(
        scn, m.economics, m.supply, m.suppliers, weeks=WEEKS, shelf=m.shelf, lots=m.lots, review_days=m.review_days
    )
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=WEEKS), scn.weights, 0.2)
    return m, scn, opts, led


def _supplier_spend(plan, m):
    out: dict[str, float] = {}
    for o in plan.chosen.values():
        if o.supplier:
            out[o.supplier] = out.get(o.supplier, 0.0) + o.spend
    return out


def test_one_option_per_sku_and_the_ledger_is_respected():
    m, scn, opts, led = _instance()
    plan = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    assert set(plan.chosen) == set(opts)
    spend = np.zeros(WEEKS)
    for o in plan.chosen.values():
        spend += o.cash
    assert np.all(np.cumsum(spend) <= led.capacity + 1e-6)


def test_removing_the_supplier_link_admits_a_plan_below_mov():
    """§12.9 ablation, on an instance where MOV demonstrably binds.

    Two rows must go: (6b)+(6c) imply (4) — tierlink forces y, tierone forces z — so dropping
    only the link changes nothing while tiers are enforced. MOV is set above total cash, so the
    tight model cannot use S1 at all while the loose model buys from it freely.
    """
    m = three_sku_two_supplier()
    scn = m.make_scenarios(n_scenarios=32)
    opts = generate_options(scn, m.economics, m.supply, m.suppliers, weeks=WEEKS, review_days=m.review_days)
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=WEEKS), scn.weights, 0.2)
    sup = dict(m.suppliers)
    sup["S1"] = replace(sup["S1"], mov=float(led.capacity.max()) * 10 + 1000.0)

    tight = solve_master(build_master(opts, sup, led, scn.weights))
    loose = solve_master(build_master(opts, sup, led, scn.weights, link_suppliers=False, enforce_tiers=False))
    assert loose.objective > tight.objective + 1e-6  # the link genuinely costs something
    spend = _supplier_spend(loose, m)
    assert any(v < sup[s].mov - 1e-6 for s, v in spend.items() if sup[s].mov > 0)


def test_removing_the_tier_row_takes_a_discount_it_did_not_earn():
    """§12.9 ablation: without (6), a discounted option is chosen below its qualifying volume."""
    m, scn, opts, led = _instance()
    loose = solve_master(build_master(opts, m.suppliers, led, scn.weights, enforce_tiers=False))
    qual: dict[str, float] = {}
    for o in loose.chosen.values():
        if o.supplier:
            qual[o.supplier] = qual.get(o.supplier, 0.0) + o.qual
    cheated = [
        o
        for o in loose.chosen.values()
        if o.supplier and o.tier and qual[o.supplier] < m.suppliers[o.supplier].tiers[o.tier].min_qualifying - 1e-6
    ]
    assert cheated, "the ablation must actually admit an unearned discount"


def test_the_fee_must_be_paid_in_cash_not_only_in_the_objective():
    """Finding: the blueprint charges F_s only in the objective, so the ledger never sees it."""
    m, scn, opts, led = _instance()
    honest = solve_master(build_master(opts, m.suppliers, led, scn.weights, fee_in_ledger=True))
    blind = solve_master(build_master(opts, m.suppliers, led, scn.weights, fee_in_ledger=False))
    assert blind.objective >= honest.objective - 1e-6  # ignoring cash buys more


def test_ledger_duals_give_a_non_increasing_price_of_cash():
    m, scn, opts, led = _instance()
    model = build_master(opts, m.suppliers, led, scn.weights)
    lam = ledger_duals(model)
    assert lam.shape == (WEEKS,) and np.all(lam >= 0.0)
    big = payment_prices(lam)
    assert np.all(np.diff(big) <= 1e-9)
    np.testing.assert_allclose(-np.diff(big), lam[:-1], atol=1e-9)
    assert big[0] == pytest.approx(lam.sum())
    for te in range(WEEKS - 1):
        assert early_payment_premium(lam, te, WEEKS - 1) == pytest.approx(big[te] - big[WEEKS - 1])


def test_reduced_costs_agree_with_the_option_helper():
    m, scn, opts, led = _instance()
    model = build_master(opts, m.suppliers, led, scn.weights)
    big = payment_prices(ledger_duals(model))
    for (k, j), rc in reduced_costs(model, big).items():
        assert rc == pytest.approx(reduced_cost(model.options[k][j], big), rel=1e-9, abs=1e-9)


def test_a_tighter_cash_ledger_cannot_raise_the_objective():
    m, scn, opts, led = _instance()
    tight = CashLedger(led.capacity * 0.5, led.receipts_q, led.payables_cum, led.opening_cash, led.min_balance, led.kappa)
    a = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    b = solve_master(build_master(opts, m.suppliers, tight, scn.weights))
    assert b.objective <= a.objective + 1e-6


def test_an_infeasible_ledger_reports_infeasible_not_a_plan():
    """Even the null option needs capacity >= 0: a merchant already short cannot be planned."""
    m, scn, opts, led = _instance()
    broke = CashLedger(np.full(WEEKS, -1.0), led.receipts_q, led.payables_cum, led.opening_cash, led.min_balance, led.kappa)
    plan = solve_master(build_master(opts, m.suppliers, broke, scn.weights))
    assert plan.status is PlanStatus.INFEASIBLE and not plan.chosen


def test_a_volume_cap_cannot_raise_the_objective():
    m, scn, opts, led = _instance()
    free = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    capped = solve_master(build_master(opts, m.suppliers, led, scn.weights, volume_cap=0.0))
    assert capped.objective <= free.objective + 1e-6
    assert all(o.vol == 0.0 for o in capped.chosen.values())


def test_a_cvar_floor_cannot_raise_the_objective():
    m, scn, opts, led = _instance()
    free = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    guarded = solve_master(build_master(opts, m.suppliers, led, scn.weights, cvar_floor=0.0, cvar_alpha=0.90))
    assert guarded.objective <= free.objective + 1e-6  # null has CVaR 0, so still feasible


def test_a_sell_through_target_is_soft_and_budgeted():
    m, scn, opts, led = _instance()
    plan = solve_master(build_master(opts, m.suppliers, led, scn.weights, sell_through_target=0.99, sell_through_budget=0.0))
    assert plan.status in (PlanStatus.OPTIMAL, PlanStatus.FEASIBLE)


def test_a_service_floor_is_soft_and_penalised():
    m, scn, opts, led = _instance()
    free = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    penalised = solve_master(
        build_master(
            opts, m.suppliers, led, scn.weights, service_floor={k: 0.99 for k in opts}, service_penalty={k: 1e4 for k in opts}
        )
    )
    assert penalised.objective <= free.objective + 1e-6


def test_an_infeasible_ledger_is_reported_by_both_the_mip_and_the_relaxation():
    m, scn, opts, led = _instance()
    broke = CashLedger(np.full(WEEKS, -1.0), led.receipts_q, led.payables_cum, led.opening_cash, led.min_balance, led.kappa)
    model = build_master(opts, m.suppliers, broke, scn.weights)
    plan = solve_master(model)  # master.py:112
    assert plan.status is PlanStatus.INFEASIBLE and not plan.chosen
    with pytest.raises(RuntimeError, match="no duals"):  # duals.py:31
        ledger_duals(model)


@pytest.mark.parametrize(
    "hs,expected",
    [
        (highspy.HighsModelStatus.kInfeasible, PlanStatus.INFEASIBLE),
        (highspy.HighsModelStatus.kTimeLimit, PlanStatus.TIMEOUT),
        (highspy.HighsModelStatus.kNotset, PlanStatus.ERROR),
    ],
)
def test_no_incumbent_status_mapping(hs, expected):
    assert _no_incumbent_status(hs) is expected


# tests/unit/engine/test_master.py  (covers the CVaR / sell-through validation raises)
def test_cvar_requires_scenario_margins():
    opts = {"K": SkuOptions("K", (Option.null("K", 2), Option("K", qty=1, value=1.0, cash=np.zeros(2))), 1)}
    led = build_ledger(CashInputs(100.0, 0.0, np.zeros(2), np.zeros(2)))
    with pytest.raises(ValueError, match="CVaR requires scenario margins"):
        build_master(opts, {}, led, np.array([1.0]), cvar_floor=0.0)


def test_sell_through_requires_scenario_sales():
    opts = {"K": SkuOptions("K", (Option.null("K", 2), Option("K", qty=1, value=1.0, cash=np.zeros(2))), 1)}
    led = build_ledger(CashInputs(100.0, 0.0, np.zeros(2), np.zeros(2)))
    with pytest.raises(ValueError, match="sell-through target requires scenario sales"):
        build_master(opts, {}, led, np.array([1.0]), sell_through_target=0.9)


# tests/unit/engine/test_master.py  — the fee twin of the goods-clamp test
def test_a_fee_beyond_the_horizon_is_clamped_not_dropped():
    W = 4
    led = build_ledger(CashInputs(100.0, 0.0, np.zeros(W), np.zeros(W)))
    o = Option("K", qty=1, value=500.0, cash=np.array([0.0, 0.0, 0.0, 100.0]),
               supplier="S", spend=100.0)
    opts = {"K": SkuOptions("K", (Option.null("K", W), o), 1)}
    sup = {"S": SupplierTerms("S", fixed_fee=50.0, payment_term_weeks=W + 4)}
    plan = solve_master(build_master(opts, sup, led, np.array([1.0])))
    # goods 100 + fee 50 = 150 against capacity 100: the order must not be taken
    assert plan.chosen["K"].is_null