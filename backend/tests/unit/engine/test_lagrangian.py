"""Property tests for milp/lagrangian.py. Pure-math tests run everywhere; solver-backed: `solver`."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.contracts import Option
from src.engine.ledger import CashLedger, baseline_receipts, build_ledger, is_feasible
from src.engine.milp.duals import payment_prices
from src.engine.milp.lagrangian import (
    choose_options,
    cumulative_spend,
    early_discount_wins,
    lagrangian_bound,
    price_cash,
    repair,
)
from src.engine.milp.master import build_master, solve_master
from src.engine.options import SkuOptions, generate_options, reduced_cost
from src.engine.synth import make_merchant

finite = dict(allow_nan=False, allow_infinity=False)
SLOW_OK = settings(max_examples=40)


@st.composite
def instance(draw, allow_short: bool = False):
    W = draw(st.integers(1, 3))
    opts = {}
    for i in range(draw(st.integers(1, 3))):
        k = f"K{i}"
        lst = [Option.null(k, W)]
        for j in range(draw(st.integers(1, 4))):
            cash = np.zeros(W)
            cash[draw(st.integers(0, W - 1))] = draw(st.floats(-50.0, 300.0, **finite))
            v = draw(st.floats(-100.0, 200.0, **finite))
            amt = max(0.0, float(cash.sum()))
            lst.append(Option(k, qty=j + 1, value=v, cash=cash, spend=amt, qual=amt))
        opts[k] = SkuOptions(k, tuple(lst), cap=10)
    lo = -20.0 if allow_short else 0.0
    cap = np.array(draw(st.lists(st.floats(lo, 500.0, **finite), min_size=W, max_size=W)))
    led = CashLedger(cap, np.zeros(W), np.zeros(W), 100.0, 0.0, 0.2)
    return opts, led


@SLOW_OK
@given(instance(), st.lists(st.floats(0.0, 5.0, **finite), min_size=3, max_size=3))
def test_choose_is_the_per_sku_argmax_of_reduced_cost(data, lam3):
    opts, led = data
    big = payment_prices(np.array(lam3[: led.weeks]))
    chosen = choose_options(opts, big)
    for k, so in opts.items():
        keys = [(reduced_cost(o, big), -float(o.cash.sum()), -j) for j, o in enumerate(so.options)]
        best = max(range(len(so.options)), key=lambda j: keys[j])  # lexicographic, first max wins
        assert chosen[k] is so.options[best]
    again = choose_options(opts, big)
    assert all(chosen[k] is again[k] for k in opts)  # deterministic ties


@SLOW_OK
@given(instance(), st.lists(st.floats(0.0, 5.0, **finite), min_size=3, max_size=3))
def test_suffix_sum_identity_per_option(data, lam3):
    """sum_t lambda_t cum_cash[t] == sum_tau Lambda_tau cash[tau] -- WHY Lambda is a suffix sum."""
    opts, led = data
    lam = np.array(lam3[: led.weeks])
    big = payment_prices(lam)
    for so in opts.values():
        for o in so.options:
            assert np.dot(lam, o.cum_cash) == pytest.approx(np.dot(big, o.cash), abs=1e-9)


@SLOW_OK
@given(instance(), st.lists(st.floats(0.0, 5.0, **finite), min_size=3, max_size=3))
def test_bound_is_best_reduced_costs_plus_priced_capacity(data, lam3):
    opts, led = data
    lam = np.array(lam3[: led.weeks])
    big = payment_prices(lam)
    manual = sum(max(reduced_cost(o, big) for o in so.options) for so in opts.values())
    manual += float(np.dot(lam, led.capacity))
    assert lagrangian_bound(opts, led.capacity, lam) == pytest.approx(manual, rel=1e-9, abs=1e-9)


@SLOW_OK
@given(instance())
def test_scalar_price_monotonically_reduces_total_spend(data):
    opts, led = data
    grid = (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0)
    totals = [float(cumulative_spend(choose_options(opts, np.full(led.weeks, x)), led.weeks)[-1]) for x in grid]
    assert all(b <= a + 1e-9 for a, b in zip(totals, totals[1:]))


@SLOW_OK
@given(instance(allow_short=True))
def test_price_cash_is_feasible_unless_already_short(data):
    opts, led = data
    res = price_cash(opts, led)
    assert res.cash_short == led.is_short
    assert np.all(res.lam >= 0.0) and np.all(np.diff(res.payment_prices) <= 1e-12)
    np.testing.assert_allclose(res.cum_spend, cumulative_spend(res.chosen, led.weeks), atol=1e-9)
    if not led.is_short:
        assert res.feasible and is_feasible(led, res.chosen.values(), tol=1e-6)
        assert res.bound >= sum(o.value for o in res.chosen.values()) - 1e-6


def _tight():
    cash = np.zeros(2)
    cash[0] = 100.0
    o = Option("K", qty=1, value=50.0, cash=cash)
    opts = {"K": SkuOptions("K", (Option.null("K", 2), o), 1)}
    led = CashLedger(np.array([10.0, 10.0]), np.zeros(2), np.zeros(2), 10.0, 0.0, 0.2)
    return opts, led, o


def test_price_cash_reports_cash_short():
    opts, _, _ = _tight()
    broke = CashLedger(np.array([-5.0, 10.0]), np.zeros(2), np.zeros(2), 0.0, 0.0, 0.2)
    res = price_cash(opts, broke)
    assert res.cash_short and not res.feasible and res.chosen["K"].is_null


def test_price_cash_default_sweeps_bisects_to_feasibility():
    opts, led, _ = _tight()
    res = price_cash(opts, led)
    assert res.feasible and not res.cash_short and res.lam[0] > 0.0
    assert res.chosen["K"].is_null  # 100 of spend against 10 of capacity: priced out


def test_zero_sweeps_falls_back_to_repair():
    opts, led, _ = _tight()
    res = price_cash(opts, led, sweeps=0)
    assert res.repaired and res.feasible and res.chosen["K"].is_null


def test_repair_downgrades_and_is_a_noop_when_feasible():
    opts, led, o = _tight()
    fixed, flag = repair(opts, led, {"K": o})
    assert flag and is_feasible(led, fixed.values())
    same, flag2 = repair(opts, led, {"K": opts["K"].options[0]})
    assert not flag2 and same["K"].is_null


def test_repair_skips_null_and_pricier_alternatives():
    big = Option("A", qty=2, value=60.0, cash=np.array([100.0, 0.0]))
    small = Option("A", qty=1, value=55.0, cash=np.array([50.0, 0.0]))
    opts = {
        "A": SkuOptions("A", (Option.null("A", 2), small, big), 2),
        "B": SkuOptions("B", (Option.null("B", 2),), 0),
    }
    led = CashLedger(np.array([60.0, 60.0]), np.zeros(2), np.zeros(2), 60.0, 0.0, 0.2)
    fixed, flag = repair(opts, led, {"A": big, "B": opts["B"].options[0]})
    assert flag and is_feasible(led, fixed.values()) and fixed["A"] is small


@SLOW_OK
@given(
    st.floats(1.0, 1000.0, **finite),
    st.floats(0.001, 0.5, **finite),
    st.lists(st.floats(0.0, 3.0, **finite), min_size=3, max_size=3),
    st.data(),
)
def test_early_discount_rule_matches_reduced_cost_comparison(C, d, lam3, data):
    big = payment_prices(np.array(lam3))
    te = data.draw(st.integers(0, 1))
    tl = data.draw(st.integers(te + 1, 2))
    gross = 10.0 * C
    early = Option("s", qty=1, value=gross - C * (1 - d), cash=np.eye(3)[te] * C * (1 - d))
    late = Option("s", qty=1, value=gross - C, cash=np.eye(3)[tl] * C)
    assert early_discount_wins(d, big, te, tl) == (reduced_cost(early, big) > reduced_cost(late, big))


@pytest.mark.parametrize("d,te,tl", [(-0.1, 0, 1), (1.0, 0, 1), (0.1, 1, 1), (0.1, 0, 3), (0.1, -1, 2)])
def test_early_discount_rule_validates(d, te, tl):
    with pytest.raises(ValueError):
        early_discount_wins(d, np.zeros(2), te, tl)


def _merchant(seed):
    m = make_merchant(3, 2, seed=seed, weeks=4)
    scn = m.make_scenarios(n_scenarios=32)
    opts = generate_options(
        scn, m.economics, m.supply, m.suppliers, weeks=4, shelf=m.shelf, lots=m.lots, review_days=m.review_days
    )
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=4), scn.weights, 0.2)
    return m, scn, opts, led


@pytest.mark.solver
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_lagrangian_bound_caps_the_integer_optimum(seed):
    m, scn, opts, led = _merchant(seed)
    if led.is_short:
        pytest.skip("merchant already cash-short")
    plan = solve_master(build_master(opts, m.suppliers, led, scn.weights))
    res = price_cash(opts, led)
    assert res.feasible
    assert plan.objective <= res.bound + 1e-6
    assert plan.objective <= lagrangian_bound(opts, led.capacity, np.zeros(4)) + 1e-6  # lambda=0 bounds too


def test_repair_skips_a_worse_candidate_mid_loop():
    null = Option.null("A", 1)
    chosen_o = Option("A", qty=4, value=50.0, cash=np.array([100.0]))
    good = Option("A", qty=1, value=49.0, cash=np.array([50.0]))    # freed 50, score 0.02 -> best
    worse = Option("A", qty=2, value=40.0, cash=np.array([80.0]))   # freed 20, score 0.50 -> NOT better, loop on
    worse2 = Option("A", qty=3, value=45.0, cash=np.array([95.0]))  # freed 5, score 1.00
    opts = {"A": SkuOptions("A", (null, chosen_o, good, worse, worse2), 4)}
    led = CashLedger(np.array([60.0]), np.zeros(1), np.zeros(1), 60.0, 0.0, 0.2)
    fixed, flag = repair(opts, led, {"A": chosen_o})
    assert flag and is_feasible(led, fixed.values()) and fixed["A"] is good


def test_bisect_doubles_the_price_when_one_is_not_enough():
    # value 1000 against 100 of cash and 10 of capacity: lambda must climb past 10 to price the
    # order out, so the hi-doubling loop (hi *= 2) runs instead of breaking at hi = 1.
    o = Option("K", qty=1, value=1000.0, cash=np.array([100.0, 0.0]))
    opts = {"K": SkuOptions("K", (Option.null("K", 2), o), 1)}
    led = CashLedger(np.array([10.0, 10.0]), np.zeros(2), np.zeros(2), 10.0, 0.0, 0.2)
    res = price_cash(opts, led)
    assert res.feasible and res.chosen["K"].is_null
    assert res.lam[0] >= 10.0


def test_repair_cannot_cycle_between_two_equal_value_options():
    """Week 0 forbids the early-payment option, week 1 forbids the late one, and both are worth 1.0.
    A value-only score swaps them for ever; repair must reduce total shortfall instead."""
    early = Option("K", qty=1, value=1.0, cash=np.array([1.0, 0.0]))
    late = Option("K", qty=2, value=1.0, cash=np.array([0.0, 2.0]))
    opts = {"K": SkuOptions("K", (Option.null("K", 2), early, late), 2)}
    led = CashLedger(np.array([0.0, 1.0]), np.zeros(2), np.zeros(2), 0.0, 0.0, 0.2)
    for start in (early, late):
        fixed, flag = repair(opts, led, {"K": start})
        assert flag and is_feasible(led, fixed.values())
        assert fixed["K"].is_null