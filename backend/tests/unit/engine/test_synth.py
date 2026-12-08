# backend/tests/unit/engine/test_synth.py
"""Property tests for src/engine/synth.py.

Synthetic merchants are product surface (demo tenants, plugin sandbox) as well as fixtures,
so determinism and range guarantees are contractual, not incidental.
"""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy.stats import nbinom

from src.engine.contracts import PriceTier, SupplierTerms
from src.engine.quantile import DEFAULT_LEVELS
from src.engine.synth import (
    SyntheticMerchant,
    intermittent_qf,
    lognormal_qf,
    make_merchant,
    nb_daily_qf,
    simulate_history,
    three_sku_two_supplier,
)

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=40)


# ------------------------------------------------------------------ marginal builders

@NO_DEADLINE
@given(st.floats(0.5, 200.0, **finite), st.floats(0.05, 100.0, **finite), st.floats(0.0, 50.0, **finite))
def test_lognormal_median_is_closed_form_and_shift_translates(mean, sd, shift):
    """median = exp(mu) = mean / sqrt(1 + cv^2), exact at the 0.5 knot."""
    qf, shifted = lognormal_qf(mean, sd), lognormal_qf(mean, sd, shift)
    assert float(qf.ppf(0.5)) == pytest.approx(mean / np.sqrt(1 + (sd / mean) ** 2), rel=1e-9)
    u = np.linspace(0, 1, 101)
    np.testing.assert_allclose(shifted.ppf(u), qf.ppf(u) + shift, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(shifted.mean(), qf.mean() + shift, rtol=1e-9, atol=1e-9)


@NO_DEADLINE
@given(st.floats(0.1, 40.0, **finite), st.floats(0.05, 0.5, **finite))
def test_negative_binomial_matches_its_scipy_oracle(mean, disp):
    n = 1.0 / disp
    qf = nb_daily_qf(mean, disp)
    np.testing.assert_allclose(qf.values, nbinom.ppf(DEFAULT_LEVELS, n, n / (n + mean)), atol=1e-9)
    assert np.all(qf.values >= 0) and np.all(qf.values == np.rint(qf.values))


@NO_DEADLINE
@given(st.floats(0.1, 40.0, **finite), st.floats(0.05, 0.5, **finite), st.floats(0.0, 20.0, **finite))
def test_nb_is_stochastically_monotone_in_mean_and_dispersion(mean, disp, extra):
    a, b = nb_daily_qf(mean, disp), nb_daily_qf(mean + extra, disp)
    assert np.all(b.values >= a.values - 1e-9)
    c = nb_daily_qf(mean, disp + 0.5)
    assert float(c.ppf(0.99)) >= float(a.ppf(0.99)) - 1e-9      # heavier tail
    assert float(c.ppf(0.01)) <= float(a.ppf(0.01)) + 1e-9      # more mass at zero


@NO_DEADLINE
@given(st.floats(0.05, 0.95, **finite), st.floats(0.1, 5.0, **finite), st.integers(0, 2**31 - 1))
def test_intermittent_is_deterministic_zero_inflated_and_integer(rate, extra, seed):
    a = intermittent_qf(rate, extra, seed)
    assert a.fingerprint() == intermittent_qf(rate, extra, seed).fingerprint()
    assert np.all(a.values >= 0) and np.all(a.values == np.rint(a.values))
    assert float(a.cdf(0.0)) == pytest.approx(1.0 - rate, abs=0.06)
    assert a.mean() == pytest.approx(rate * (1.0 + extra), rel=0.15, abs=0.15)


def test_intermittent_rate_edges_are_exact():
    assert np.all(intermittent_qf(0.0, 3.0, 1).values == 0.0)
    assert np.all(intermittent_qf(1.0, 0.0, 1).values == 1.0)     # 1 + Poisson(0)


# ------------------------------------------------------------------ random merchant

@NO_DEADLINE
@given(st.integers(0, 2**31 - 1), st.integers(1, 6), st.integers(1, 3))
def test_make_merchant_is_deterministic_and_well_formed(seed, n_skus, n_sup):
    a, b = make_merchant(n_skus, n_sup, seed=seed, weeks=4), make_merchant(n_skus, n_sup, seed=seed, weeks=4)
    assert a.skus == b.skus and len(a.skus) == n_skus and len(a.suppliers) == n_sup
    assert a.economics == b.economics and a.supply == b.supply and a.shelf == b.shelf and a.lots == b.lots
    assert [a.demand_qfs[k].fingerprint() for k in a.skus] == [b.demand_qfs[k].fingerprint() for k in b.skus]
    assert a.supplier_of == [a.supply[k].supplier for k in a.skus]
    assert set(a.supplier_of) <= set(a.suppliers)
    for k in a.skus:
        e, s = a.economics[k], a.supply[k]
        assert e.price > e.unit_cost > 0 and e.inventory_position >= 0
        assert s.case_pack >= 1 and s.moq >= s.case_pack and s.moq % s.case_pack == 0
        if k in a.shelf:
            assert a.shelf[k].sellable_window > 0
            assert e.inventory_position == pytest.approx(sum(l.units for l in a.lots[k]))
        else:
            assert e.disposal_cost == 0.0 and e.leftover_value >= 0.7 * e.unit_cost - 0.02
    for s in a.suppliers.values():
        assert s.lead_time is not None and s.mov >= 0 and s.payment_term_weeks >= 0
        assert s.tiers[0] == PriceTier(0.0, 0.0)
        assert s.tiers[1].min_qualifying > 0 and 0 < s.tiers[1].unit_discount < 1
    c = a.cash
    assert len(c.inflows) == 4 and len(c.payables) == 4 and np.all(c.inflows >= 0)
    assert c.min_balance == pytest.approx(round(0.05 * c.opening_cash, 2))


@NO_DEADLINE
@given(st.integers(0, 2**31 - 1))
def test_fraction_knobs_switch_the_merchant_kinds(seed):
    none = make_merchant(6, 2, seed=seed, perishable_frac=0.0, intermittent_frac=0.0, weeks=3)
    assert none.shelf == {} and none.lots == {}
    assert all(e.disposal_cost == 0.0 for e in none.economics.values())
    allp = make_merchant(6, 2, seed=seed, perishable_frac=1.0, intermittent_frac=1.0, weeks=3)
    assert set(allp.shelf) == set(allp.skus) and set(allp.lots) == set(allp.skus)


@NO_DEADLINE
@given(st.integers(0, 2**31 - 1), st.integers(0, 2**31 - 1))
def test_different_seeds_give_different_merchants(s1, s2):
    assume(s1 != s2)
    a, b = make_merchant(4, 2, seed=s1, weeks=3), make_merchant(4, 2, seed=s2, weeks=3)
    assert [a.demand_qfs[k].fingerprint() for k in a.skus] != [b.demand_qfs[k].fingerprint() for k in b.skus]


@NO_DEADLINE
@given(st.integers(0, 2**31 - 1))
def test_make_scenarios_auto_horizon_covers_the_lead_tail(seed):
    m = make_merchant(4, 2, seed=seed, weeks=3)
    a = m.make_scenarios(n_scenarios=32)
    assert a.fingerprint() == m.make_scenarios(n_scenarios=32).fingerprint()
    assert a.keys == m.skus and a.seed == m.seed and a.horizon > m.review_days + 1
    assert a.meta["lead_clipped_frac"] < 0.05        # ceil(L_99.5) + max(review, W) + 1 is enough
    assert m.make_scenarios(32, seed=seed + 1).fingerprint() != a.fingerprint()
    assert m.make_scenarios(32, horizon=a.horizon + 10).horizon == a.horizon + 10


def test_lead_qfs_exposes_every_supplier_and_demands_a_lead_time():
    m = three_sku_two_supplier()
    assert set(m.lead_qfs) == {"S1", "S2"} and m.supplier_of == ["S1", "S2", "S1"]
    broken = SyntheticMerchant(0, ("A",), m.economics, m.supply,
                               {"S1": SupplierTerms("S1")}, m.demand_qfs)
    with pytest.raises(ValueError, match="no lead-time quantile function"):
        _ = broken.lead_qfs


# ------------------------------------------------------------------ hand-checkable fixture

def test_three_sku_two_supplier_is_the_hand_checkable_fixture():
    m = three_sku_two_supplier()
    assert m.skus == ("A", "B", "C") and m.shelf == {} and m.lots == {}
    for k, p, c, g in (("A", 30, 12, 6), ("B", 80, 40, 20), ("C", 10, 6, 3)):
        e = m.economics[k]
        assert (e.price, e.unit_cost, e.leftover_value) == (p, c, g)
    assert (m.supply["A"].moq, m.supply["A"].case_pack) == (12, 6)
    assert (m.supply["B"].moq, m.supply["B"].case_pack) == (5, 1)
    assert (m.supply["C"].moq, m.supply["C"].case_pack) == (24, 12)
    assert m.suppliers["S1"].mov == 700.0 and m.suppliers["S2"].mov == 0.0
    assert m.suppliers["S1"].tiers == (PriceTier(0.0, 0.0), PriceTier(2000.0, 0.05))
    np.testing.assert_allclose(m.cash.capacity, [900.0, 1000.0, 1100.0, 1200.0])
    assert float(m.demand_qfs["A"].ppf(0.5)) == pytest.approx(3.0, rel=1e-9)   # exp(log 3)
    assert float(m.demand_qfs["C"].ppf(0.5)) == pytest.approx(8.0, rel=1e-9)
    other = three_sku_two_supplier()                                          # no RNG anywhere
    assert [m.demand_qfs[k].fingerprint() for k in m.skus] == \
           [other.demand_qfs[k].fingerprint() for k in other.skus]


# ------------------------------------------------------------------ history

@NO_DEADLINE
@given(st.integers(0, 2**31 - 1), st.integers(7, 200))
def test_simulate_history_is_deterministic_integral_and_non_negative(seed, days):
    m = make_merchant(4, 2, seed=seed, weeks=3)
    a, b = simulate_history(m, days), simulate_history(m, days)
    assert set(a) == set(m.skus)
    for k in m.skus:
        np.testing.assert_array_equal(a[k], b[k])
        assert a[k].shape == (days,) and a[k].dtype.kind in "iu" and np.all(a[k] >= 0)
    np.testing.assert_array_equal(simulate_history(m, days, seed=123)[m.skus[0]],
                                  simulate_history(m, days, seed=123)[m.skus[0]])
    # seed-sensitivity moved out: an all-zero intermittent week is seed-insensitive by nature


def test_simulate_history_is_seed_sensitive_on_a_non_degenerate_series():
    m = three_sku_two_supplier()          # lognormal means 3/1/8 -> never all-zero
    a, b = simulate_history(m, 60, seed=7), simulate_history(m, 60, seed=8)
    assert np.any(a["C"] > 0)
    assert not np.array_equal(a["C"], b["C"])
    

def test_history_carries_the_weekday_pattern():
    m = three_sku_two_supplier()
    h = simulate_history(m, 7 * 400, seed=5)["C"]
    by_dow = np.array([h[d::7].mean() for d in range(7)])
    assert by_dow[5] > by_dow[1]                       # 1.3 vs 0.95 before normalisation
    assert by_dow.mean() == pytest.approx(m.demand_qfs["C"].mean(), rel=0.10)


def test_shift_floors_at_the_shift_so_translation_is_exact():
    """Flooring at `shift` (not 0) is what makes Q_shift(u) == shift + Q_0(u) hold even when
    the extrapolated lower anchor dips below the shift — which happens for cv above ~16.2."""
    qf, shifted = lognormal_qf(1.0, 17.0), lognormal_qf(1.0, 17.0, 1.0)
    raw_a0 = 1.25 * float(qf.ppf(0.01)) - 0.25 * float(qf.ppf(0.05))   # l0/(l1-l0) = 0.25
    assert raw_a0 < 0
    assert float(qf.ppf(0.0)) == 0.0
    assert float(shifted.ppf(0.0)) == 1.0            # not 1 + raw_a0
    assert shifted.floor == 1.0


@NO_DEADLINE
@given(st.floats(0.5, 50.0, **finite), st.floats(0.05, 100.0, **finite), st.floats(0.0, 50.0, **finite))
def test_lognormal_never_returns_less_than_the_shift(mean, sd, shift):
    """Lead time cannot be shorter than the fixed handling component."""
    qf = lognormal_qf(mean, sd, shift)
    assert qf.floor == shift and float(qf.ppf(0.0)) >= shift


def test_history_is_crn_stable_across_sku_sets():
    """Shared uniforms: dropping an earlier SKU must not shift any later SKU's history —
    the same CRN contract scenarios.py keeps by keying streams on (seed, crc32(sku))."""
    m = three_sku_two_supplier()
    full = simulate_history(m, 30, seed=7)
    sub = SyntheticMerchant(m.seed, ("B", "C"), {k: m.economics[k] for k in ("B", "C")},
                            {k: m.supply[k] for k in ("B", "C")}, m.suppliers,
                            {k: m.demand_qfs[k] for k in ("B", "C")})
    got = simulate_history(sub, 30, seed=7)
    for k in ("B", "C"):
        np.testing.assert_array_equal(got[k], full[k])