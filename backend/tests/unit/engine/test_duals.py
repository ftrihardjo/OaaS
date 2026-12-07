"""Property tests for src/engine/milp/duals.py (blueprint §12.4).

Pure-math tests run everywhere; solver-backed ones are marked `solver`.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st

from src.engine.contracts import Option, PlanStatus
from src.engine.ledger import CashLedger, baseline_receipts, build_ledger
from src.engine.milp.duals import (early_payment_premium, ledger_duals, payment_prices,
                                   reduced_costs)
from src.engine.milp.master import build_master, solve_master
from src.engine.options import generate_options, reduced_cost
from src.engine.synth import make_merchant

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=60)
WEEKS = 4


# ------------------------------------------------------------------ pure math: Lambda and RC

def test_payment_prices_match_the_blueprint_example():
    """§12.4 tested: lambda = (0.04, 0, 1.00) -> Lambda = (1.04, 1.00, 1.00)."""
    np.testing.assert_allclose(payment_prices(np.array([0.04, 0.0, 1.00])), [1.04, 1.00, 1.00])


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 10.0, **finite), min_size=1, max_size=12))
def test_payment_prices_are_suffix_sums_and_non_increasing(lam):
    lam = np.array(lam)
    big = payment_prices(lam)
    np.testing.assert_allclose(big, [lam[t:].sum() for t in range(lam.size)], atol=1e-9)
    assert big[0] == pytest.approx(lam.sum()) and big[-1] == pytest.approx(lam[-1])
    assert np.all(big >= 0.0) and np.all(np.diff(big) <= 1e-12)
    np.testing.assert_allclose(-np.diff(big), lam[:-1], atol=1e-9)   # telescoping


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 10.0, **finite), min_size=1, max_size=12),
       st.floats(0.0, 5.0, **finite))
def test_payment_prices_are_linear_in_the_duals(lam, c):
    lam = np.array(lam)
    np.testing.assert_allclose(payment_prices(c * lam), c * payment_prices(lam),
                               rtol=1e-9, atol=1e-9)


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 10.0, **finite), min_size=2, max_size=12), st.data())
def test_early_payment_premium_is_the_dual_difference(lam, data):
    """Deferring from te to tl is worth sum_{te<=t<tl} lambda_t = Lambda_te - Lambda_tl."""
    lam = np.array(lam)
    big = payment_prices(lam)
    te = data.draw(st.integers(0, lam.size - 2))
    tl = data.draw(st.integers(te + 1, lam.size - 1))
    got = early_payment_premium(lam, te, tl)
    assert got == pytest.approx(big[te] - big[tl], abs=1e-9)
    assert got == pytest.approx(lam[te:tl].sum(), abs=1e-9)
    assert early_payment_premium(lam, te, te + 1) == pytest.approx(lam[te])


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 10.0, **finite), min_size=3, max_size=12), st.data())
def test_premiums_add_over_consecutive_deferrals(lam, data):
    lam = np.array(lam)
    te = data.draw(st.integers(0, lam.size - 3))
    tm = data.draw(st.integers(te + 1, lam.size - 2))
    tl = data.draw(st.integers(tm + 1, lam.size - 1))
    assert early_payment_premium(lam, te, tm) + early_payment_premium(lam, tm, tl) == \
        pytest.approx(early_payment_premium(lam, te, tl), abs=1e-9)


@pytest.mark.parametrize("te,tl", [(0, 0), (2, 1), (-1, 2), (0, 5)])
def test_early_payment_premium_rejects_bad_windows(te, tl):
    with pytest.raises(ValueError):
        early_payment_premium(np.zeros(4), te, tl)


def test_free_cash_has_no_price_of_cash():
    lam = np.zeros(4)
    np.testing.assert_array_equal(payment_prices(lam), np.zeros(4))
    assert early_payment_premium(lam, 0, 3) == 0.0


@NO_DEADLINE
@given(st.floats(0.0, 1000.0, **finite), st.floats(0.0, 5000.0, **finite),
       st.integers(0, 3), st.floats(0.0, 2.0, **finite))
def test_single_payment_reduced_cost_collapses_to_one_week(cost, value, week, lam):
    """The generator emits one outflow per option, so RC = V - Lambda_term * cost."""
    cash = np.zeros(4)
    cash[week] = cost
    o = Option("sku", qty=1, value=value, cash=cash)
    big = payment_prices(np.full(4, lam))
    assert reduced_cost(o, big) == pytest.approx(value - big[week] * cost, rel=1e-9, abs=1e-9)


def test_the_early_payment_discount_rule_flips_where_the_algebra_says():
    """Pay C(1-d) at te or C at tl. Early wins iff d + Lambda_tl > (1-d) Lambda_te.
    With d = 2% and Lambda_tl = 1.00: Lambda_te = 1.04 -> +0.0008C; 1.05 -> -0.009C."""
    C, d, gross = 1000.0, 0.02, 5000.0
    for lam_te, early_wins in ((1.04, True), (1.05, False)):
        big = np.array([lam_te, 1.00, 1.00, 1.00])
        early = Option("s", qty=1, value=gross - C * (1 - d), cash=np.array([C * (1 - d), 0, 0, 0]))
        late = Option("s", qty=1, value=gross - C, cash=np.array([0, 0, 0, C]))
        assert (reduced_cost(early, big) > reduced_cost(late, big)) is early_wins


# ------------------------------------------------------------------ solver-backed

def _instance(seed=0, n_skus=3, cash_scale=1.0):
    m = make_merchant(n_skus, 2, seed=seed, weeks=WEEKS)
    scn = m.make_scenarios(n_scenarios=32)
    opts = generate_options(scn, m.economics, m.supply, m.suppliers, weeks=WEEKS,
                            shelf=m.shelf, lots=m.lots, review_days=m.review_days)
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=WEEKS), scn.weights, 0.2)
    if cash_scale != 1.0:
        led = CashLedger(led.capacity * cash_scale, led.receipts_q, led.payables_cum,
                         led.opening_cash, led.min_balance, led.kappa)
    return m, scn, opts, led


@pytest.mark.solver
def test_ledger_duals_are_one_non_negative_price_per_week():
    m, scn, opts, led = _instance()
    lam = ledger_duals(build_master(opts, m.suppliers, led, scn.weights))
    assert lam.shape == (WEEKS,) and np.all(np.isfinite(lam)) and np.all(lam >= 0.0)


@pytest.mark.solver
def test_relaxing_for_duals_restores_integrality():
    m, scn, opts, led = _instance()
    model = build_master(opts, m.suppliers, led, scn.weights)
    before = model.highs.getLp().integrality_
    ledger_duals(model)
    assert list(model.highs.getLp().integrality_) == list(before)


@pytest.mark.solver
def test_the_lagrangian_bound_from_the_duals_caps_the_integer_optimum():
    """Dualising the ledger rows gives L(lambda) = sum_t lambda_t CC_t + sum_i max_o RC_o,
    because sum_t lambda_t cum_cash[o,t] = sum_tau Lambda_tau cash[o,tau]. That identity is
    exactly WHY Lambda is a suffix sum; a prefix sum or a flipped sign breaks this bound."""
    m, scn, opts, led = _instance()
    model = build_master(opts, m.suppliers, led, scn.weights)
    plan = solve_master(model)
    lam = ledger_duals(model)
    rc = reduced_costs(model, payment_prices(lam))
    best = sum(max(rc[k, j] for j in range(len(opts[k].options))) for k in opts)
    bound = float(np.dot(lam, led.capacity)) + best
    assert plan.objective <= bound + 1e-6


@pytest.mark.solver
def test_abundant_cash_has_zero_price_and_reduced_costs_equal_values():
    m, scn, opts, led = _instance(cash_scale=100.0)
    model = build_master(opts, m.suppliers, led, scn.weights)
    lam = ledger_duals(model)
    np.testing.assert_allclose(lam, np.zeros(WEEKS), atol=1e-9)
    for (k, j), v in reduced_costs(model, payment_prices(lam)).items():
        assert v == pytest.approx(model.options[k][j].value, abs=1e-9)


@pytest.mark.solver
def test_scarcer_cash_cannot_lower_its_price():
    """v(b) is concave in the RHS, so lambda(b') . b >= lambda(b) . b for b' <= b."""
    m, scn, opts, led = _instance()
    tight = CashLedger(led.capacity * 0.8, led.receipts_q, led.payables_cum,
                       led.opening_cash, led.min_balance, led.kappa)
    if tight.is_short:
        pytest.skip("baseline cash already short; tightening would make the LP infeasible")
    a = ledger_duals(build_master(opts, m.suppliers, led, scn.weights))
    b = ledger_duals(build_master(opts, m.suppliers, tight, scn.weights))
    assert float(np.dot(b, led.capacity)) >= float(np.dot(a, led.capacity)) - 1e-6


@pytest.mark.solver
def test_reduced_costs_cover_every_option_and_agree_with_the_option_helper():
    m, scn, opts, led = _instance()
    model = build_master(opts, m.suppliers, led, scn.weights)
    lam = ledger_duals(model)
    big = payment_prices(lam)
    rc = reduced_costs(model, big)
    assert set(rc) == set(model.w)
    big = payment_prices(lam)
    for (k, j), v in rc.items():
        assert v == pytest.approx(reduced_cost(model.options[k][j], big), rel=1e-9, abs=1e-9)


def test_an_infeasible_ledger_reports_infeasible_not_a_plan():
    """Even the null option needs capacity >= 0: a merchant already short cannot be planned."""
    m, scn, opts, led = _instance()
    broke = CashLedger(np.full(WEEKS, -1.0), led.receipts_q, led.payables_cum,
                       led.opening_cash, led.min_balance, led.kappa)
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
    guarded = solve_master(build_master(opts, m.suppliers, led, scn.weights,
                                        cvar_floor=0.0, cvar_alpha=0.90))
    assert guarded.objective <= free.objective + 1e-6      # null has CVaR 0, so still feasible


def test_a_sell_through_target_is_soft_and_budgeted():
    m, scn, opts, led = _instance()
    plan = solve_master(build_master(opts, m.suppliers, led, scn.weights,
                                     sell_through_target=0.99, sell_through_budget=0.0))
    assert plan.status in (PlanStatus.OPTIMAL, PlanStatus.FEASIBLE)


def test_a_service_floor_is_soft_and_penalised():
    m, scn, opts, led = _instance()
    free = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    penalised = solve_master(build_master(opts, m.suppliers, led, scn.weights,
                                          service_floor={k: 0.99 for k in opts},
                                          service_penalty={k: 1e4 for k in opts}))
    assert penalised.objective <= free.objective + 1e-6