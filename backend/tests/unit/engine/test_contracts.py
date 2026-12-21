"""Property tests for src/engine/contracts.py — the objects that cross module boundaries."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.contracts import (
    CashInputs,
    Lot,
    Option,
    OptionKind,
    PlanResult,
    PlanStatus,
    PriceTier,
    ScenarioSet,
    ShelfLifeSpec,
    SkuEconomics,
    SkuSupply,
    SupplierTerms,
)
from src.engine.quantile import make_qf

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=100)


# ---------------------------------------------------------------- SKU economics, shelf life, lots


@NO_DEADLINE
@given(st.floats(-1e6, 0.0, **finite), st.floats(0.0, 1e6, **finite))
def test_economics_rejects_non_positive_price(price, cost):
    with pytest.raises(ValueError, match="price must be positive"):
        SkuEconomics(price, cost)


@NO_DEADLINE
@given(st.sampled_from(["unit_cost", "holding_cost", "lost_sale_penalty", "disposal_cost"]), st.floats(0.01, 1e6, **finite))
def test_economics_rejects_negative_cost_fields(field, magnitude):
    with pytest.raises(ValueError, match="must be non-negative"):
        SkuEconomics(**{"price": 10.0, "unit_cost": 5.0, field: -magnitude})


@NO_DEADLINE
@given(st.floats(0.01, 1e6, **finite), st.floats(0.0, 1e6, **finite))
def test_unit_margin_is_price_minus_list_cost(price, cost):
    assert SkuEconomics(price, cost).unit_margin == pytest.approx(price - cost)


@pytest.mark.parametrize("bad_price", [float("inf"), float("nan")])
def test_economics_rejects_non_finite_price(bad_price):
    with pytest.raises(ValueError, match="price must be positive and finite"):
        SkuEconomics(price=bad_price, unit_cost=5.0)


@pytest.mark.parametrize(
    "field",
    ["unit_cost", "holding_cost", "lost_sale_penalty", "disposal_cost", "leftover_value"],
)
@pytest.mark.parametrize("bad", [float("inf"), float("nan")])
def test_economics_rejects_non_finite_magnitude_fields(field, bad):
    kw = {"price": 10.0, "unit_cost": 5.0, field: bad}
    with pytest.raises(ValueError, match="non-negative and finite"):
        SkuEconomics(**kw)


@pytest.mark.parametrize("bad_ip", [float("inf"), float("-inf"), float("nan")])
def test_economics_rejects_non_finite_inventory_position(bad_ip):
    with pytest.raises(ValueError, match="inventory_position must be finite"):
        SkuEconomics(price=10.0, unit_cost=5.0, inventory_position=bad_ip)


@NO_DEADLINE
@given(st.floats(-1e6, -0.1, **finite))
def test_negative_inventory_position_is_backorders_not_an_error(ip):
    """ip = on hand + pipeline - backorders, so it may be negative; only non-finite fails."""
    assert SkuEconomics(price=10.0, unit_cost=5.0, inventory_position=ip).inventory_position == ip


@NO_DEADLINE
@given(st.integers(-5, 400), st.integers(-5, 400))
def test_sellable_window_is_life_minus_promise_and_may_be_negative(life, lmin):
    """§12.2 W = life - l_min. W <= 0 voids the option; the contract deliberately does not clamp."""
    assert ShelfLifeSpec(life, lmin).sellable_window == life - lmin


@NO_DEADLINE
@given(st.sampled_from(["units", "available_from", "sellable_days"]), st.floats(0.01, 1e6, **finite))
def test_lot_rejects_negative_fields(field, magnitude):
    kw = dict(units=1.0, available_from=0, sellable_days=1)
    kw[field] = -magnitude
    with pytest.raises(ValueError, match="non-negative"):
        Lot(**kw)


@pytest.mark.parametrize("kw", [dict(case_pack=0), dict(case_pack=-1), dict(moq=-1)])
def test_sku_supply_rejects_bad_pack_and_moq(kw):
    with pytest.raises(ValueError):
        SkuSupply("sku", "sup", **kw)


def test_require_lead_time_raises_when_missing_and_returns_the_qf_when_present():
    with pytest.raises(ValueError, match="no lead-time quantile function"):
        SupplierTerms("S0").require_lead_time()
    qf = make_qf([0.2, 0.8], [2.0, 6.0])
    assert SupplierTerms("S0", lead_time=qf).require_lead_time() is qf
    assert SupplierTerms("S0").tiers == (PriceTier(0.0, 0.0),)  # tier 0 = list price


# ---------------------------------------------------------------- cash ledger (§12.3)


@NO_DEADLINE
@given(
    st.floats(-1e6, 1e6, **finite),
    st.floats(0.0, 1e6, **finite),
    st.lists(st.floats(-1e4, 1e4, **finite), min_size=1, max_size=8),
    st.lists(st.floats(-1e4, 1e4, **finite), min_size=1, max_size=8),
)
def test_capacity_is_the_cumulative_ledger(opening, minbal, inflow, payable):
    n = min(len(inflow), len(payable))
    inf_a, pay_a = np.array(inflow[:n]), np.array(payable[:n])
    cc = CashInputs(opening, minbal, inf_a, pay_a).capacity
    brute = [opening - minbal + inf_a[: t + 1].sum() - pay_a[: t + 1].sum() for t in range(n)]
    np.testing.assert_allclose(cc, brute, atol=1e-9)
    np.testing.assert_allclose(np.diff(cc), (inf_a - pay_a)[1:], atol=1e-9)  # increments = weekly net flow


def test_capacity_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        CashInputs(100.0, 0.0, np.zeros(3), np.zeros(2))


def test_negative_capacity_is_reported_not_clipped():
    """§12.3: CC_t < 0 means cash is already short — report it, do not floor at zero."""
    cc = CashInputs(100.0, 50.0, np.zeros(3), np.array([60.0, 0.0, 0.0])).capacity
    assert cc[0] == pytest.approx(-10.0) and np.all(cc < 0)


# ---------------------------------------------------------------- scenarios


def _scn(R=4, N=2, H=6, seed=0):
    return ScenarioSet(
        tuple(f"k{i}" for i in range(N)),
        np.zeros((R, N, H), np.float32),
        np.zeros((R, N), np.int32),
        np.full(R, 1.0 / R),
        seed=seed,
    )


def test_scenario_set_shape_and_weight_guards():
    R, N, H = 4, 2, 6
    daily, lead = np.zeros((R, N, H), np.float32), np.zeros((R, N), np.int32)
    keys, ok = ("a", "b"), np.full(R, 0.25)
    for bad_w in (np.full(R - 1, 1 / (R - 1)), np.array([0.5, 0.5, 0.5, -0.5]), np.full(R, 0.1)):
        with pytest.raises(ValueError):
            ScenarioSet(keys, daily, lead, bad_w)
    with pytest.raises(ValueError):
        ScenarioSet(keys, daily, lead[:, :1], ok)
    with pytest.raises(ValueError):
        ScenarioSet(("a",), daily, lead, ok)
    with pytest.raises(ValueError):
        ScenarioSet(keys, daily[0], lead, ok)  # 2-D daily fails the shape unpack
    with pytest.raises(ValueError):
        _scn().index("nope")  # tuple.index -> ValueError, not KeyError


@NO_DEADLINE
@given(st.integers(2, 12), st.integers(1, 3), st.integers(3, 10), st.integers(0, 2**31 - 1))
def test_subset_keeps_real_rows_renormalises_and_merges_meta(R, N, H, seed):
    rng = np.random.default_rng(seed)
    daily = rng.integers(0, 9, (R, N, H)).astype(np.float32)
    lead = rng.integers(0, H, (R, N)).astype(np.int32)
    w = rng.random(R)
    w /= w.sum()
    scn = ScenarioSet(tuple(f"k{i}" for i in range(N)), daily, lead, w, seed, {"a": 1})
    idx = sorted(rng.choice(R, size=int(rng.integers(1, R + 1)), replace=False).tolist())
    sub = scn.subset(idx, meta={"b": 2})
    np.testing.assert_array_equal(sub.daily, daily[idx])
    np.testing.assert_array_equal(sub.lead_days, lead[idx])
    np.testing.assert_allclose(sub.weights, w[idx] / w[idx].sum())
    assert sub.weights.sum() == pytest.approx(1.0)
    assert sub.keys == scn.keys and sub.seed == seed and sub.meta == {"a": 1, "b": 2}
    assert (sub.n_scenarios, sub.n_skus, sub.horizon) == (len(idx), N, H)


def test_fingerprint_covers_data_not_metadata():
    a = _scn()
    assert a.fingerprint() == _scn().fingerprint()
    assert _scn(seed=9).fingerprint() == a.fingerprint()  # seed not hashed
    assert (
        ScenarioSet(a.keys, a.daily, a.lead_days, a.weights, meta={"x": 1}).fingerprint() == a.fingerprint()
    )  # meta not hashed
    assert ScenarioSet(a.keys, a.daily + 1, a.lead_days, a.weights).fingerprint() != a.fingerprint()


# ---------------------------------------------------------------- options


@NO_DEADLINE
@given(st.integers(1, 1000))
def test_option_rejects_negative_qty(q):
    with pytest.raises(ValueError, match="qty must be non-negative"):
        Option("sku", qty=-q)


@pytest.mark.parametrize(
    "kw",
    [
        dict(value=float("nan")),
        dict(value=float("inf")),
        dict(cash=np.array([0.0, float("nan")])),
        dict(cash=np.array([float("inf")])),
        dict(service_level=-0.01),
        dict(service_level=1.01),
        dict(scenario_margin=np.zeros(3), scenario_sold=np.zeros(2)),
    ],
)
def test_option_rejects_bad_value_cash_service_and_shapes(kw):
    with pytest.raises(ValueError):
        Option("sku", **kw)


@NO_DEADLINE
@given(st.lists(st.floats(-1e4, 1e4, **finite), min_size=1, max_size=8), st.floats(0.1, 100.0, **finite))
def test_cum_cash_and_sell_through(cash, stock):
    o = Option("sku", qty=10, cash=np.array(cash), scenario_sold=np.full(len(cash), stock / 2), stock_units=stock)
    np.testing.assert_allclose(o.cum_cash, np.cumsum(cash))
    assert o.cum_cash[-1] == pytest.approx(sum(cash))
    np.testing.assert_allclose(o.sell_through_r, 0.5)
    assert not o.is_null


def test_sell_through_is_none_without_stock_or_scenarios():
    assert Option("sku").sell_through_r is None
    assert Option("sku", scenario_sold=np.ones(3), stock_units=0.0).sell_through_r is None


@NO_DEADLINE
@given(st.integers(1, 8))
def test_null_option_is_free_and_flagged(weeks):
    o = Option.null("sku", weeks)
    assert o.is_null and o.kind is OptionKind.NULL and o.qty == 0
    assert o.value == 0.0 and o.spend == 0.0
    np.testing.assert_array_equal(o.cash, np.zeros(weeks))
    np.testing.assert_array_equal(o.cum_cash, np.zeros(weeks))
    assert Option("sku", qty=0).is_null  # zero-qty replenish is also null
    assert not Option("sku", qty=1).is_null


@NO_DEADLINE
@given(st.integers(1, 8), st.floats(0.0, 1.0, **finite))
def test_null_option_carries_the_baseline_service_level(weeks, baseline):
    """§12.3 constraint (3): sum_o SL_o w_i,o + sigma_i >= beta_i. The null option must carry the
    baseline P(D <= ip), never 1.0 — otherwise doing nothing satisfies the service floor for free,
    sigma_i never leaves zero, and the soft floor is decorative."""
    o = Option.null("sku", weeks, service_level=baseline)
    assert o.service_level == baseline
    assert o.is_null and o.qty == 0 and o.value == 0.0 and o.spend == 0.0
    np.testing.assert_array_equal(o.cash, np.zeros(weeks))


def test_null_option_does_not_default_to_full_service():
    """A caller that forgets the baseline gets a conservative 0.0 (shortfall visible),
    not a free pass on the service constraint."""
    assert Option.null("sku").service_level == 0.0


@NO_DEADLINE
@given(st.floats(0.0, 300.0, **finite))
def test_null_service_is_the_no_order_service_and_ordering_never_lowers_it(ip):
    """SL_o = P(D <= ip + q) with q = 0 is the baseline; any positive order dominates it."""
    qf = make_qf([0.1, 0.3, 0.5, 0.7, 0.9], [10.0, 30.0, 50.0, 80.0, 140.0])
    baseline = float(qf.cdf_le(ip))
    null = Option.null("sku", 4, service_level=baseline)
    ordered = Option("sku", qty=50, service_level=float(qf.cdf_le(ip + 50)))
    assert null.service_level == pytest.approx(baseline)
    assert ordered.service_level >= null.service_level - 1e-12


# ---------------------------------------------------------------- plan result (§12.4)


def test_gap_is_none_without_both_bounds_and_otherwise_relative():
    assert PlanResult(PlanStatus.OPTIMAL).gap is None
    assert PlanResult(PlanStatus.FEASIBLE, objective=100.0).gap is None
    assert PlanResult(PlanStatus.FEASIBLE, best_bound=110.0).gap is None
    assert PlanResult(PlanStatus.FEASIBLE, objective=100.0, best_bound=110.0).gap == pytest.approx(0.10)
    assert PlanResult(PlanStatus.FEASIBLE, objective=0.5, best_bound=1.0).gap == pytest.approx(0.5)


def test_payment_prices_match_the_blueprint_example():
    """§12.9 tested: lambda = (0.04, 0, 1.00) -> Lambda = (1.04, 1.00, 1.00)."""
    p = PlanResult(PlanStatus.OPTIMAL, cash_duals=np.array([0.04, 0.0, 1.00]))
    np.testing.assert_allclose(p.payment_prices, [1.04, 1.00, 1.00])
    assert PlanResult(PlanStatus.OPTIMAL).payment_prices is None


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 10.0, **finite), min_size=1, max_size=12))
def test_payment_prices_are_the_suffix_sums_of_the_ledger_duals(lam):
    lam = np.array(lam)
    L = PlanResult(PlanStatus.OPTIMAL, cash_duals=lam).payment_prices
    np.testing.assert_allclose(L, [lam[t:].sum() for t in range(len(lam))], atol=1e-9)
    assert L[0] == pytest.approx(lam.sum()) and L[-1] == pytest.approx(lam[-1])
    assert np.all(np.diff(L) <= 1e-12) and np.all(L >= 0)  # dearer now, cheaper later
    np.testing.assert_allclose(-np.diff(L), lam[:-1], atol=1e-9)  # telescoping


@NO_DEADLINE
@given(st.lists(st.floats(0.0, 10.0, **finite), min_size=2, max_size=12), st.data())
def test_early_payment_rule_is_the_dual_difference(lam, data):
    """§12.4: deferring a payment from te to tl is worth sum_{te<=t<tl} lambda_t = Lambda_te - Lambda_tl."""
    lam = np.array(lam)
    L = PlanResult(PlanStatus.OPTIMAL, cash_duals=lam).payment_prices
    te = data.draw(st.integers(0, len(lam) - 2))
    tl = data.draw(st.integers(te + 1, len(lam) - 1))
    assert L[te] - L[tl] == pytest.approx(lam[te:tl].sum(), abs=1e-9)


@NO_DEADLINE
@given(st.integers(1, 50), st.integers(0, 500))
def test_sku_supply_accepts_valid_pack_and_moq(case_pack, moq):
    s = SkuSupply("sku", "sup", moq=moq, case_pack=case_pack)
    assert (s.moq, s.case_pack) == (moq, case_pack)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d, lead, w: (d[0], lead, w),  # 2-D daily
        lambda d, lead, w: (np.zeros((0, 2, 6), np.float32), np.zeros((0, 2), np.int32), np.zeros(0)),
        lambda d, lead, w: (np.zeros((4, 2, 0), np.float32), lead, w),  # empty horizon
        lambda d, lead, w: (np.full((4, 2, 6), np.nan, np.float32), lead, w),  # non-finite demand
        lambda d, lead, w: (np.full((4, 2, 6), -1.0, np.float32), lead, w),  # negative demand
        lambda d, lead, w: (d, np.full((4, 2), -1, np.int32), w),  # negative lead
        lambda d, lead, w: (d, np.full((4, 2), 1.5), w),  # fractional lead
        lambda d, lead, w: (d, np.full((4, 2), np.inf), w),  # non-finite lead
        lambda d, lead, w: (d, np.full((4, 2), 7.0), w),  # lead beyond H=6
    ],
)
def test_scenario_set_rejects_invalid_arrays_before_the_optimizer(mutate):
    daily = np.zeros((4, 2, 6), np.float32)
    lead = np.zeros((4, 2), np.int32)
    w = np.full(4, 0.25)
    bad_daily, bad_lead, bad_w = mutate(daily, lead, w)
    with pytest.raises(ValueError):
        ScenarioSet(("a", "b"), bad_daily, bad_lead, bad_w)


@NO_DEADLINE
@given(st.integers(1, 8), st.integers(1, 4), st.integers(2, 12), st.integers(0, 2**31 - 1))
def test_valid_scenarios_pass_and_corruption_fails_at_the_boundary(R, N, H, seed):
    rng = np.random.default_rng(seed)
    daily = rng.integers(0, 9, (R, N, H)).astype(np.float32)
    lead = rng.integers(0, H, (R, N)).astype(np.int32)
    w = rng.random(R)
    w /= w.sum()
    keys = tuple(f"k{i}" for i in range(N))
    scn = ScenarioSet(keys, daily, lead, w, seed)  # valid: constructs cleanly
    assert scn.n_scenarios == R and scn.daily.dtype == np.float32
    poisoned = daily.copy()
    poisoned[0, 0, 0] = -1.0
    with pytest.raises(ValueError):
        ScenarioSet(keys, poisoned, lead, w)  # invalid: fails here, never reaches the master
