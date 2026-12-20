"""Property tests for src/engine/options.py (blueprint §12.2)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.contracts import PriceTier, ShelfLifeSpec, SkuEconomics, SkuSupply, SupplierTerms
from src.engine.curves import build_value_curve
from src.engine.fefo import fefo_phi
from src.engine.options import _payment_cash, generate_options, reduced_cost, sku_options, sell_gain
from src.engine.scenarios import protection_demand, generate_scenarios
from src.engine.synth import lognormal_qf, make_merchant

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=30)
WEEKS = 4


def _case(seed=0, perishable=False, n_skus=3):
    m = make_merchant(n_skus, 2, seed=seed, perishable_frac=1.0 if perishable else 0.0, weeks=WEEKS)
    return m, m.make_scenarios(n_scenarios=32)


def _opts(m, scn, **kw):
    return generate_options(
        scn, m.economics, m.supply, m.suppliers, weeks=WEEKS, shelf=m.shelf, lots=m.lots, review_days=m.review_days, **kw
    )


@pytest.mark.parametrize("perishable", [False, True])
def test_value_is_the_scenario_expectation_of_the_scenario_margins(perishable):
    """V_o = sum_r w_r V_o,r exactly: the master objective and the CVaR row (9) must price the
    same plan on the same scenarios, or the risk row is measuring a different plan."""
    m, scn = _case(perishable=perishable)
    for so in _opts(m, scn).values():
        for o in so.options:
            assert o.value == pytest.approx(float(np.dot(scn.weights, o.scenario_margin)), rel=1e-9)


@pytest.mark.parametrize("perishable", [False, True])
def test_value_matches_the_value_curve_at_the_same_tier_price(perishable):
    """Cross-module oracle: the generator's V must equal curves.ValueCurve.net(q) built from
    the same sell probabilities and the same tier price."""
    m, scn = _case(perishable=perishable)
    dem = protection_demand(scn, m.review_days)
    for j, key in enumerate(scn.keys):
        so = _opts(m, scn)[key]
        econ = m.economics[key]
        for o in so.options[1:]:
            if perishable:
                i = scn.index(key)
                phi = fefo_phi(
                    scn.daily[:, i, :],
                    scn.lead_days[:, i],
                    m.shelf[key],
                    o.qty,
                    m.lots.get(key, ()),
                    weights=scn.weights,
                    allow_truncation=True,
                ).phi
            else:
                k = np.arange(1, o.qty + 1)
                phi = (scn.weights[:, None] * (dem[:, j, None] >= econ.inventory_position + k[None, :])).sum(axis=0)
            vc = build_value_curve(phi, econ, perishable=perishable, unit_cost=o.meta["unit_cost"])
            assert o.value == pytest.approx(float(vc.net(o.qty)), rel=1e-8, abs=1e-6)


def test_every_candidate_is_a_whole_case_pack_at_least_moq_and_within_the_cap():
    m, scn = _case()
    for key, so in _opts(m, scn).items():
        sup = m.supply[key]
        assert so.options[0].is_null
        for o in so.options[1:]:
            assert o.qty % sup.case_pack == 0 and sup.moq <= o.qty <= so.cap
            assert not o.is_null and o.supplier == sup.supplier


@pytest.mark.parametrize("perishable", [False, True])
def test_cash_is_one_outflow_in_the_payment_week_and_equals_the_purchase(perishable):
    m, scn = _case(perishable=perishable)
    for key, so in _opts(m, scn).items():
        term = m.suppliers[m.supply[key].supplier].payment_term_weeks
        for o in so.options[1:]:
            week = min(term, WEEKS - 1)
            assert o.cash[week] == pytest.approx(o.qty * o.meta["unit_cost"])
            assert np.count_nonzero(o.cash) == 1
            assert o.cum_cash[-1] == pytest.approx(o.cash[week])
            assert o.meta["payment_beyond_horizon"] == (term >= WEEKS)
            assert o.spend == pytest.approx(o.qty * m.economics[key].unit_cost)  # list, for MOV


def test_null_option_carries_the_baseline_service_and_no_stock():
    m, scn = _case()
    dem = protection_demand(scn, m.review_days)
    for j, key in enumerate(scn.keys):
        null = _opts(m, scn)[key].options[0]
        assert null.is_null and null.value == 0.0 and null.spend == 0.0
        assert null.service_level == pytest.approx(float(np.dot(scn.weights, dem[:, j] <= m.economics[key].inventory_position)))
        np.testing.assert_array_equal(null.cash, np.zeros(WEEKS))


@NO_DEADLINE
@given(st.integers(0, 2**31 - 1))
def test_deeper_tier_costs_less_and_is_worth_more(seed):
    m, scn = _case(seed=seed)
    for key, so in _opts(m, scn).items():
        terms = m.suppliers[m.supply[key].supplier]
        by_q = {}
        for o in so.options[1:]:
            by_q.setdefault(o.qty, {})[o.tier] = o
        for q, tiers in by_q.items():
            for tau in range(len(terms.tiers) - 1):
                a, b = tiers[tau], tiers[tau + 1]
                assert b.meta["unit_cost"] < a.meta["unit_cost"]
                assert b.value > a.value  # same units, cheaper stock
                assert b.cash.sum() < a.cash.sum()


@pytest.mark.parametrize("basis,expected", [("spend", "spend"), ("units", "units")])
def test_qualifying_volume_follows_the_declared_basis(basis, expected):
    m, scn = _case()
    for key, so in _opts(m, scn, tier_basis=basis).items():
        for o in so.options[1:]:
            want = o.spend if expected == "spend" else float(o.qty)
            assert o.qual == pytest.approx(want)
            assert o.meta["tier_basis"] == basis


@pytest.mark.parametrize("perishable", [False, True])
def test_sold_units_are_bounded_and_waste_is_the_complement(perishable):
    m, scn = _case(perishable=perishable)
    for so in _opts(m, scn).values():
        for o in so.options[1:]:
            assert np.all(o.scenario_sold >= -1e-12) and np.all(o.scenario_sold <= o.qty + 1e-9)
            sold = float(np.dot(scn.weights, o.scenario_sold))
            if perishable:
                assert o.expected_waste == pytest.approx(o.qty - sold, rel=1e-9)
            else:
                assert o.expected_waste == 0.0


def test_perishable_sold_units_are_min_of_q_and_the_unlimited_lot():
    """The FEFO lemma, carried through into the option: no per-q re-simulation is needed."""
    m, scn = _case(perishable=True)
    for key, so in _opts(m, scn).items():
        i = scn.index(key)
        n_r = fefo_phi(
            scn.daily[:, i, :],
            scn.lead_days[:, i],
            m.shelf[key],
            so.cap,
            m.lots.get(key, ()),
            weights=scn.weights,
            allow_truncation=True,
        ).new_lot_demand
        for o in so.options[1:]:
            np.testing.assert_allclose(o.scenario_sold, np.minimum(o.qty, n_r))


def test_void_shelf_life_yields_only_the_null_option():
    m, scn = _case(perishable=True)
    key = scn.keys[0]
    so = sku_options(
        scn,
        key,
        m.economics[key],
        m.supply[key],
        m.suppliers[m.supply[key].supplier],
        weeks=WEEKS,
        shelf=ShelfLifeSpec(5, 5),
        review_days=m.review_days,
    )
    assert len(so.options) == 1 and so.options[0].is_null and so.cap == 0
    assert any("W <= 0" in d for d in so.diagnostics)


def test_payment_beyond_the_horizon_is_clamped_not_dropped():
    """A net-60 term on a 4-week plan must not make stock look free."""
    m, scn = _case()
    key = scn.keys[0]
    sup = m.supply[key]
    terms = m.suppliers[sup.supplier]
    long_terms = type(terms)(
        terms.supplier,
        mov=terms.mov,
        fixed_fee=terms.fixed_fee,
        payment_term_weeks=WEEKS + 3,
        tiers=terms.tiers,
        lead_time=terms.lead_time,
    )
    so = sku_options(scn, key, m.economics[key], sup, long_terms, weeks=WEEKS, review_days=m.review_days)
    for o in so.options[1:]:
        assert o.cash[-1] > 0.0 and o.meta["payment_beyond_horizon"] is True
    assert so.diagnostics


def test_reduced_cost_is_the_value_minus_the_priced_payments():
    m, scn = _case()
    lam = np.array([1.04, 1.00, 1.00, 1.00])
    for so in _opts(m, scn).values():
        for o in so.options:
            assert reduced_cost(o, np.zeros(WEEKS)) == pytest.approx(o.value)
            assert reduced_cost(o, lam) == pytest.approx(o.value - float(np.dot(lam, o.cash)), rel=1e-9)
    o = next(iter(_opts(m, scn).values())).options[-1]
    with pytest.raises(ValueError):
        reduced_cost(o, np.zeros(WEEKS - 1))
    with pytest.raises(ValueError):
        reduced_cost(o, -np.ones(WEEKS))


def test_options_are_crn_stable_when_a_sku_is_added():
    """scenarios.py keys streams by (seed, crc32(sku)); the generator must inherit that."""
    m, scn = _case(n_skus=3)
    base = _opts(m, scn)
    m2, scn2 = _case(n_skus=4)
    bigger = _opts(m2, scn2)
    for key in scn.keys:
        a = {o.qty: o.value for o in base[key].options}
        b = {o.qty: o.value for o in bigger[key].options}
        assert a.keys() == b.keys()
        for q in a:
            assert a[q] == pytest.approx(b[q], rel=1e-9)


def test_tier_discount_outside_zero_one_is_rejected():
    m, scn = _case()
    key = scn.keys[0]
    sup = m.supply[key]
    t = m.suppliers[sup.supplier]
    bad = type(t)(t.supplier, tiers=(PriceTier(0.0, 0.0), PriceTier(100.0, 1.5)), lead_time=t.lead_time)
    with pytest.raises(ValueError, match="unit_discount"):
        sku_options(scn, key, m.economics[key], sup, bad, weeks=WEEKS, review_days=m.review_days)


@pytest.mark.parametrize("perishable", [False, True])
def test_every_option_including_null_has_aligned_scenario_arrays(perishable):
    m, scn = _case(perishable=perishable)
    for so in _opts(m, scn).values():
        for o in so.options:
            assert o.scenario_margin.shape == (scn.n_scenarios,)
            assert o.scenario_sold.shape == (scn.n_scenarios,)
        assert np.all(so.options[0].scenario_margin == 0.0)
        assert so.options[0].sell_through_r is None


def test_weeks_must_be_positive():
    m, scn = _case()
    key = scn.keys[0]
    with pytest.raises(ValueError, match="weeks"):
        sku_options(
            scn, key, m.economics[key], m.supply[key], m.suppliers[m.supply[key].supplier], weeks=0, review_days=m.review_days
        )


def test_unknown_tier_basis_is_rejected():
    m, scn = _case()
    key = scn.keys[0]
    with pytest.raises(ValueError, match="tier basis"):
        sku_options(
            scn,
            key,
            m.economics[key],
            m.supply[key],
            m.suppliers[m.supply[key].supplier],
            weeks=WEEKS,
            review_days=m.review_days,
            tier_basis="volume",
        )


def test_a_zero_cap_yields_only_the_null_option():
    """CR ~ 0.001 with a huge inventory position puts S* below ip, so cap = 0 and only null remains."""
    m, scn = _case()
    key = scn.keys[0]
    econ = SkuEconomics(price=10.0, unit_cost=9.99, leftover_value=0.0, inventory_position=100.0)
    so = sku_options(
        scn,
        key,
        econ,
        SkuSupply(key, "S1", moq=0, case_pack=1),
        SupplierTerms("S1", mov=0.0, lead_time=lognormal_qf(10.0, 3.0)),
        weeks=WEEKS,
        review_days=m.review_days,
    )
    assert len(so.options) == 1 and so.options[0].is_null and so.cap == 0
    assert any("cap is zero" in d for d in so.diagnostics)


# tests/unit/engine/test_options.py  (covers options.py 54->56, the cost==0 branch)
def test_payment_cash_zero_cost_is_free():
    cash, beyond = _payment_cash(0.0, 0, 4)
    assert np.all(cash == 0.0) and not beyond


# tests/unit/engine/test_options.py
@pytest.mark.parametrize("g", [3.0, 5.0])
def test_every_tiers_optimum_is_representable(g):
    """A tier discount raises the critical ratio; the grid must reach that tier's best legal order."""
    key = "X"
    dem, lead = lognormal_qf(5.0, 2.0), lognormal_qf(7.0, 2.0)
    tiers = (PriceTier(0.0, 0.0), PriceTier(0.0, 0.30))
    terms = SupplierTerms("S", payment_term_weeks=1, tiers=tiers, lead_time=lead)
    scn = generate_scenarios([key], [dem], ["S"], {"S": lead},
                             horizon=90, n_scenarios=256, seed=11, review_days=7)
    econ = SkuEconomics(price=10.0, unit_cost=6.0, leftover_value=g, holding_cost=0.1)
    sup = SkuSupply(key, "S", moq=6, case_pack=6)
    bound = 120  # a binding storage bound keeps the optimum finite when CR > 1
    so = sku_options(scn, key, econ, sup, terms, weeks=8, review_days=7,
                     max_points=12, storage_cap=bound)

    d = protection_demand(scn, 7)[:, 0]
    k = np.arange(1, bound + 1)
    p_sell = (scn.weights[:, None] * (d[:, None] >= k[None, :])).sum(axis=0)
    cum = np.concatenate([[0.0], np.cumsum(p_sell)])
    gain, base = sell_gain(econ), econ.leftover_value - econ.holding_cost
    legal = list(range(sup.moq, bound + 1, sup.case_pack))

    for tau, tier in enumerate(tiers):
        uc = econ.unit_cost * (1.0 - tier.unit_discount)
        value = lambda q: cum[q] * gain + q * base - q * uc
        q_best = max(legal, key=value)
        best = max((o for o in so.options[1:] if o.tier == tau), key=lambda o: o.value)
        assert best.value == pytest.approx(value(q_best), abs=1e-6), (
            f"tier {tau}: grid best {best.qty} forgoes {value(q_best) - best.value:.2f}"
        )