"""Property tests for src/engine/ledger.py (blueprint §12.3)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.contracts import CashInputs, Option
from src.engine.ledger import (
    CashLedger,
    baseline_receipts,
    build_ledger,
    cumulative_receipt_quantiles,
    is_feasible,
    remaining_capacity,
    weighted_quantile,
)
from src.engine.quantile import DEFAULT_LEVELS
from src.engine.synth import make_merchant

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=40)


def _merchant(seed=0, n=3):
    m = make_merchant(n, 2, seed=seed, weeks=4)
    return m, m.make_scenarios(n_scenarios=32)


def test_without_scenarios_the_ledger_is_exactly_cash_inputs_capacity():
    m, _ = _merchant()
    np.testing.assert_allclose(build_ledger(m.cash).capacity, m.cash.capacity, rtol=1e-12, atol=1e-9)


def test_cumulative_quantile_is_not_the_sum_of_weekly_quantiles():
    """§12.3's whole point. Two scenarios, receipts [100,0] and [0,100], kappa=0.25:
    cumulative -> [0, 100]; sum of weekly quantiles -> [0, 0]. VaR is not subadditive."""
    rec = np.array([[100.0, 0.0], [0.0, 100.0]])
    w = np.array([0.5, 0.5])
    got = cumulative_receipt_quantiles(rec, w, 0.25)
    naive = np.cumsum([weighted_quantile(rec[:, t], w, 0.25) for t in range(2)])
    np.testing.assert_allclose(got, [0.0, 100.0])
    np.testing.assert_allclose(naive, [0.0, 0.0])
    assert not np.allclose(got, naive)


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 1000.0, **finite), min_size=2, max_size=40))
def test_weighted_quantile_matches_the_from_samples_convention(values):
    x = np.array(values)
    order = np.sort(x)
    cum = np.round(np.cumsum(np.full(x.size, 1.0 / x.size)), 12)
    cum[-1] = 1.0
    for lv in DEFAULT_LEVELS:
        want = order[min(int(np.searchsorted(cum, lv, side="left")), x.size - 1)]
        assert weighted_quantile(x, np.full(x.size, 1.0 / x.size), float(lv)) == pytest.approx(want)


def test_baseline_receipts_match_a_sequential_depletion_oracle():
    m, scn = _merchant()
    got = baseline_receipts(scn, m.economics, weeks=4)
    want = np.zeros((scn.n_scenarios, 4))
    for r in range(scn.n_scenarios):
        left = {k: max(0.0, m.economics[k].inventory_position) for k in scn.keys}
        for d in range(scn.horizon):
            rev = 0.0
            for i, k in enumerate(scn.keys):
                sold = min(left[k], float(scn.daily[r, i, d]))
                left[k] -= sold
                rev += sold * m.economics[k].price
            w_idx = d // 7
            if w_idx < 4:
                want[r, w_idx] += rev
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-6)


def test_receipts_are_capped_by_the_value_of_existing_stock():
    m, scn = _merchant()
    got = baseline_receipts(scn, m.economics, weeks=8)
    ceiling = sum(max(0.0, m.economics[k].inventory_position) * m.economics[k].price for k in scn.keys)
    assert np.all(got >= -1e-9)
    assert np.all(got.sum(axis=1) <= ceiling + 1e-6)


def test_collection_lag_shifts_receipts_and_drops_the_tail():
    m, scn = _merchant()
    now = baseline_receipts(scn, m.economics, weeks=4)
    lagged = baseline_receipts(scn, m.economics, weeks=4, collection_lag_weeks=1)
    np.testing.assert_allclose(lagged[:, 0], 0.0)
    np.testing.assert_allclose(lagged[:, 1:], now[:, :3], rtol=1e-9, atol=1e-9)
    assert lagged.sum() < now.sum()


@NO_DEADLINE
@given(st.floats(0.01, 0.49, **finite), st.floats(0.5, 0.99, **finite))
def test_capacity_is_monotone_in_kappa(lo, hi):
    m, scn = _merchant()
    rec = baseline_receipts(scn, m.economics, weeks=4)
    a = build_ledger(m.cash, rec, scn.weights, lo).capacity
    b = build_ledger(m.cash, rec, scn.weights, hi).capacity
    assert np.all(b >= a - 1e-9)


def test_extreme_kappa_give_the_min_and_max_cumulative_receipts():
    m, scn = _merchant()
    rec = baseline_receipts(scn, m.economics, weeks=4)
    cum = np.cumsum(rec, axis=1)
    lo = build_ledger(m.cash, rec, scn.weights, 1e-9).receipts_q
    hi = build_ledger(m.cash, rec, scn.weights, 1 - 1e-9).receipts_q
    np.testing.assert_allclose(lo, cum.min(axis=0))
    np.testing.assert_allclose(hi, cum.max(axis=0))


def test_a_short_merchant_is_reported_not_raised():
    cash = CashInputs(100.0, 50.0, np.zeros(3), np.array([60.0, 0.0, 0.0]))
    led = build_ledger(cash)
    assert led.is_short and led.shortfall_weeks == (0, 1, 2)
    assert led.capacity[0] == pytest.approx(-10.0)


def test_remaining_capacity_subtracts_cumulative_option_payments():
    m, scn = _merchant()
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=4), scn.weights, 0.2)
    a = Option("a", qty=1, cash=np.array([100.0, 0.0, 0.0, 0.0]))
    b = Option("b", qty=1, cash=np.array([0.0, 50.0, 0.0, 0.0]))
    np.testing.assert_allclose(remaining_capacity(led, [a, b]), led.capacity - np.array([100.0, 150.0, 150.0, 150.0]))
    assert is_feasible(led, []) == (not led.is_short)
    with pytest.raises(ValueError, match="span the ledger horizon"):
        remaining_capacity(led, [Option("c", cash=np.zeros(2))])


def test_deterministic_receipts_collapse_to_their_cumulative_sum():
    m, _ = _merchant()
    rec = np.tile(np.array([10.0, 20.0, 30.0, 40.0]), (5, 1))
    led = build_ledger(m.cash, rec, np.full(5, 0.2), 0.3)
    np.testing.assert_allclose(led.receipts_q, [10.0, 30.0, 60.0, 100.0])


@pytest.mark.parametrize("kappa", [0.0, 1.0, -0.1, 1.5])
def test_kappa_outside_the_open_unit_interval_is_rejected(kappa):
    with pytest.raises(ValueError, match="kappa"):
        weighted_quantile(np.array([1.0, 2.0]), np.array([0.5, 0.5]), kappa)


def test_receipts_must_match_the_payables_horizon():
    m, _ = _merchant()
    with pytest.raises(ValueError, match="matching the payables horizon"):
        build_ledger(m.cash, np.zeros((3, 2)), np.full(3, 1 / 3), 0.2)


@pytest.mark.parametrize("x,w", [(np.array([1.0, 2.0]), np.array([0.5])), (np.array([]), np.array([]))])
def test_weighted_quantile_rejects_mismatched_or_empty_inputs(x, w):
    with pytest.raises(ValueError, match="non-empty"):
        weighted_quantile(x, w, 0.5)


def test_weighted_quantile_rejects_negative_weights():
    with pytest.raises(ValueError, match="non-negative"):
        weighted_quantile(np.array([1.0, 2.0]), np.array([1.5, -0.5]), 0.5)


@pytest.mark.parametrize("weeks,lag,dpw", [(0, 0, 7), (4, -1, 7), (4, 0, 0)])
def test_baseline_receipts_rejects_bad_horizon_or_lag(weeks, lag, dpw):
    m, scn = _merchant()
    with pytest.raises(ValueError):
        baseline_receipts(scn, m.economics, weeks=weeks, collection_lag_weeks=lag, days_per_week=dpw)


@pytest.mark.parametrize(
    "cap,rec,pay",
    [
        (np.zeros((2, 3)), np.zeros(3), np.zeros(3)),
        (np.array([1.0, np.nan]), np.zeros(2), np.zeros(2)),
        (np.zeros(3), np.zeros(2), np.zeros(3)),
        (np.array([]), np.array([]), np.array([])),
    ],
)
def test_cash_ledger_rejects_malformed_arrays(cap, rec, pay):
    with pytest.raises(ValueError):
        CashLedger(cap, rec, pay, 0.0, 0.0, 0.2)


def test_build_ledger_defaults_to_uniform_scenario_weights():
    m, scn = _merchant()
    rec = baseline_receipts(scn, m.economics, weeks=4)
    a = build_ledger(m.cash, rec)  # weights default to uniform
    b = build_ledger(m.cash, rec, np.full(scn.n_scenarios, 1.0 / scn.n_scenarios), 0.2)
    np.testing.assert_allclose(a.capacity, b.capacity)
    np.testing.assert_allclose(a.receipts_q, b.receipts_q)


# tests/unit/engine/test_ledger.py  (covers ledger.py:80)
def test_remaining_capacity_rejects_wrong_horizon():
    from src.engine.contracts import CashInputs, Option
    from src.engine.ledger import build_ledger, remaining_capacity
    led = build_ledger(CashInputs(100.0, 0.0, np.zeros(2), np.zeros(2)))
    bad = Option("K", qty=1, value=1.0, cash=np.zeros(3))  # 3 != ledger.weeks
    with pytest.raises(ValueError, match="span the ledger horizon"):
        remaining_capacity(led, [bad])


def test_cumulative_receipt_quantiles_rejects_1d():
    from src.engine.ledger import cumulative_receipt_quantiles
    with pytest.raises(ValueError, match="2-D"):
        cumulative_receipt_quantiles(np.zeros(4), np.full(4, 0.25), 0.2)