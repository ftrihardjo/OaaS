"""Property tests for src/engine/leadtime.py (blueprint §4.3)."""
from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.leadtime import (
    CV_BOUNDS,
    DEFAULT_CV,
    DEFAULT_MEAN_DAYS,
    DEFAULT_STATED_BIAS,
    LEAD_LEVELS,
    MIN_EXCESS_DAYS,
    WEAK_TAU2_ETA,
    LeadTimeFit,
    LeadTimeObservations,
    _dist,
    _standard_errors,
    estimate_tau2,
    fit_from_stated,
    fit_hierarchy,
    fit_lead_time,
    learn_stated_bias,
    observations_from_dates,
    pooled_mean,
    prior_fit,
    shrink,
)

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=40)
SLOW = settings(deadline=None, max_examples=8)


def _receipts(rng, n, mean=14.0, cv=0.45):
    d = _dist("lognormal", np.log(mean), np.log(cv))
    return np.maximum(d.rvs(n, random_state=rng), MIN_EXCESS_DAYS)


# ------------------------------------------------------------------ observations

@NO_DEADLINE
@given(st.lists(st.floats(0.0, 500.0, **finite), min_size=1, max_size=20), st.data())
def test_observations_split_into_received_and_open(days, data):
    d = np.array(days)
    c = np.array(data.draw(st.lists(st.booleans(), min_size=len(d), max_size=len(d))))
    o = LeadTimeObservations(d, c)
    assert o.n_uncensored + o.n_censored == len(d) and o.n_censored == int(c.sum())
    assert o.days.dtype == float and o.censored.dtype == bool
    flat = LeadTimeObservations.from_array(d.reshape(1, -1), c.reshape(1, -1))
    np.testing.assert_array_equal(flat.days, o.days)          # from_array ravels


@pytest.mark.parametrize("days,cens", [
    ([1.0, 2.0], [True]), ([[1.0, 2.0]], [[False, False]]),
    ([1.0, np.nan], [False, False]), ([1.0, np.inf], [False, False]), ([-1.0], [False]),
])
def test_observations_reject_bad_input(days, cens):
    with pytest.raises(ValueError):
        LeadTimeObservations(days, cens)


def test_open_orders_are_censored_at_as_of_not_at_their_receipt():
    """No look-ahead: a receipt dated after as_of was unknown on that day (§4.3 back-tests)."""
    order = np.array(["2026-01-01"] * 3, dtype="datetime64[D]")
    receipt = np.array(["2026-01-11", "2026-02-01", "NaT"], dtype="datetime64[D]")
    o = observations_from_dates(order, receipt, "2026-01-21")
    np.testing.assert_array_equal(o.days, [10.0, 20.0, 20.0])
    np.testing.assert_array_equal(o.censored, [False, True, True])


@NO_DEADLINE
@given(st.integers(0, 60), st.integers(0, 60), st.integers(0, 60))
def test_censoring_only_resolves_as_as_of_advances(lead, t_lo, t_hi):
    order = np.array(["2026-01-01"], dtype="datetime64[D]")
    receipt = order + np.timedelta64(lead, "D")
    lo, hi = sorted((t_lo, t_hi))
    a = observations_from_dates(order, receipt, order[0] + np.timedelta64(lo, "D"))
    b = observations_from_dates(order, receipt, order[0] + np.timedelta64(hi, "D"))
    assert bool(b.censored[0]) <= bool(a.censored[0])         # never un-resolves
    assert b.days[0] >= a.days[0]
    if not a.censored[0]:
        assert not b.censored[0] and b.days[0] == a.days[0] == float(lead)


def test_observations_from_dates_rejects_impossible_history():
    o = np.array(["2026-01-10"], dtype="datetime64[D]")
    r = np.array(["2026-01-05"], dtype="datetime64[D]")
    with pytest.raises(ValueError, match="before its order"):
        observations_from_dates(o, r, "2026-02-01")
    with pytest.raises(ValueError, match="after as_of"):
        observations_from_dates(o, np.array(["NaT"], dtype="datetime64[D]"), "2026-01-01")
    with pytest.raises(ValueError, match="must not contain NaT"):
        observations_from_dates(np.array(["NaT"], dtype="datetime64[D]"), r, "2026-02-01")
    with pytest.raises(ValueError, match="same length"):
        observations_from_dates(o, np.array(["2026-01-12", "2026-01-13"], dtype="datetime64[D]"),
                                "2026-02-01")


# ------------------------------------------------------------------ parametrisation contract

@NO_DEADLINE
@given(st.sampled_from(["lognormal", "gamma"]), st.floats(0.5, 200.0, **finite),
       st.floats(0.05, 2.5, **finite))
def test_both_families_are_parametrised_by_mean_and_cv(family, mean, cv):
    """exp(eta) = mean excess, exp(zeta) = its CV, for BOTH families. Without this, shrinking
    (eta, zeta) across suppliers would mix incompatible scales."""
    d = _dist(family, np.log(mean), np.log(cv))
    assert float(d.mean()) == pytest.approx(mean, rel=1e-9)
    assert float(d.std() / d.mean()) == pytest.approx(cv, rel=1e-9)


@NO_DEADLINE
@given(st.sampled_from(["lognormal", "gamma"]), st.floats(0.5, 100.0, **finite),
       st.floats(0.05, 2.0, **finite), st.floats(0.0, 30.0, **finite))
def test_fit_moments_and_quantile_function(family, mean, cv, shift):
    f = prior_fit(shift + mean, cv, shift=shift, family=family)
    assert f.mean_days == pytest.approx(shift + mean, rel=1e-9)
    assert f.cv == pytest.approx(cv, rel=1e-9)
    assert f.sd_days == pytest.approx(mean * cv, rel=1e-9)
    u = np.linspace(0, 1, 101)
    assert np.all(np.diff(f.ppf(u)) >= -1e-9) and f.ppf(0.0) >= shift
    qf = f.quantile_function()
    assert qf.floor == shift and len(qf.levels) == len(LEAD_LEVELS)
    np.testing.assert_allclose(qf.ppf(LEAD_LEVELS), f.ppf(LEAD_LEVELS), rtol=1e-9, atol=1e-8)
    assert np.all(np.diff(qf.ppf(np.linspace(0, 1, 201))) >= -1e-9)


def test_lead_levels_extend_the_demand_grid_into_the_tail():
    assert len(LEAD_LEVELS) == 23 and 0.995 in LEAD_LEVELS and 0.999 in LEAD_LEVELS
    assert not LEAD_LEVELS.flags.writeable


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError, match="unknown family"):
        _dist("weibull", 0.0, 0.0)
    with pytest.raises(ValueError, match="unknown family"):
        fit_lead_time([5.0, 6.0, 7.0], family="weibull")


@pytest.mark.parametrize("mean,cv,shift",
                         [(0.0, 0.4, 0.0), (5.0, 0.0, 0.0), (5.0, 0.4, -1.0), (5.0, 0.4, 5.0)])
def test_prior_fit_rejects_impossible_parameters(mean, cv, shift):
    with pytest.raises(ValueError):
        prior_fit(mean, cv, shift=shift)


@NO_DEADLINE
@given(st.floats(1.0, 100.0, **finite), st.floats(0.001, 20.0, **finite))
def test_prior_fit_clips_cv_into_bounds(mean, cv):
    """zeta is clipped exactly; cv = exp(zeta) round-trips to within 1 ulp, so the bound check
    needs a relative tolerance (exp(log(3.0)) == 3.0000000000000004)."""
    f = prior_fit(mean, cv)
    lo, hi = CV_BOUNDS
    assert np.log(lo) - 1e-12 <= f.zeta <= np.log(hi) + 1e-12
    assert f.cv == pytest.approx(float(np.clip(cv, lo, hi)), rel=1e-12)
    assert lo * (1 - 1e-12) <= f.cv <= hi * (1 + 1e-12)
    assert f.shrinkage == 1.0 and f.n_obs == 0


@NO_DEADLINE
@given(st.floats(1.0, 200.0, **finite), st.floats(0.5, 3.0, **finite))
def test_stated_lead_time_is_inflated_by_the_bias(stated, bias):
    f = fit_from_stated(stated, bias=bias)
    assert f.source == "stated_prior" and f.shrinkage == 1.0
    assert f.mean_days == pytest.approx(stated * bias, rel=1e-9)
    assert (f.mean_days > stated) == (bias > 1)


@pytest.mark.parametrize("stated,bias", [(0.0, 1.25), (-1.0, 1.25), (10.0, 0.0), (10.0, -1.0)])
def test_fit_from_stated_rejects_non_positive_inputs(stated, bias):
    with pytest.raises(ValueError):
        fit_from_stated(stated, bias=bias)


# ------------------------------------------------------------------ censored MLE

@SLOW
@given(st.integers(0, 2**31 - 1))
def test_censoring_keeps_the_mean_while_naive_handling_biases_it_low(seed):
    """§4.3: an open order only tells us L > age. The censored likelihood recovers the mean;
    treating the age as a receipt, or dropping the order, understates it."""
    rng = np.random.default_rng(seed)
    x = _receipts(rng, 800, mean=14.0, cv=0.5)
    cut = float(np.quantile(x, 0.6))
    slow = x > cut
    age = np.where(slow, cut, x)
    full = fit_lead_time(x)
    cens = fit_lead_time(LeadTimeObservations(age, slow))
    naive = fit_lead_time(age)
    dropped = fit_lead_time(x[~slow])
    assert cens.mean_days > naive.mean_days
    assert cens.mean_days > dropped.mean_days
    assert cens.mean_days == pytest.approx(full.mean_days, rel=0.15)
    assert cens.n_censored == int(slow.sum())


@pytest.mark.slow
@pytest.mark.parametrize("family", ["lognormal", "gamma"])
def test_mle_recovers_the_generating_parameters(family):
    rng = np.random.default_rng(11)
    mean, cv = 12.0, 0.6
    x = np.maximum(_dist(family, np.log(mean), np.log(cv)).rvs(4000, random_state=rng),
                   MIN_EXCESS_DAYS)
    f = fit_lead_time(x, family=family)
    assert f.mean_days == pytest.approx(mean, rel=0.06)
    assert f.cv == pytest.approx(cv, rel=0.12)
    assert f.source == "data" and f.shrinkage == 0.0 and f.n_obs == 4000


@NO_DEADLINE
@given(st.integers(2, 8))
def test_too_few_receipts_returns_none(min_obs):
    x = np.arange(1, min_obs, dtype=float) + 5.0
    assert fit_lead_time(x, min_obs=min_obs) is None
    assert fit_lead_time(np.append(x, 20.0), min_obs=min_obs) is not None


def test_a_data_entry_outlier_is_trimmed_and_does_not_move_the_fit():
    rng = np.random.default_rng(3)
    x = _receipts(rng, 40, mean=10.0, cv=0.3)
    clean = fit_lead_time(x, outlier_z=0.0)
    dirty = fit_lead_time(np.append(x, 1000.0), outlier_z=4.0)
    assert dirty.n_dropped >= 1 and dirty.n_obs <= len(x)
    assert dirty.mean_days == pytest.approx(clean.mean_days, rel=0.10)
    kept = fit_lead_time(np.append(x, 1000.0), outlier_z=0.0)
    assert kept.n_dropped == 0
    # One 1000-day receipt among 40 lifts the fitted mean ~1.45x but the fitted CV ~2.7x:
    # the log-scale MLE puts the shock into dispersion, so CV is the louder alarm.
    assert kept.mean_days > clean.mean_days * 1.25
    assert kept.cv > clean.cv * 1.5


def test_auto_shift_needs_fifteen_receipts_and_stays_inside_the_data():
    x = 12.0 + np.arange(10) * 0.1
    assert fit_lead_time(x, shift="auto").shift == 0.0
    rng = np.random.default_rng(5)
    y = 5.0 + _receipts(rng, 200, mean=8.0, cv=0.3)
    f = fit_lead_time(y, shift="auto")
    assert 0.0 <= f.shift <= 0.9 * float(y.min())
    assert f.mean_days == pytest.approx(13.0, rel=0.10)
    assert f.ppf(0.0) >= f.shift


def test_auto_family_falls_back_below_ten_receipts_and_otherwise_uses_aic():
    x = np.arange(8.0, 16.0)
    assert fit_lead_time(x, family="auto").family == "lognormal"
    rng = np.random.default_rng(7)
    g = np.maximum(_dist("gamma", np.log(10.0), np.log(0.8)).rvs(1500, random_state=rng), 0.5)
    assert fit_lead_time(g, family="auto").family == "gamma"


def test_fit_lead_time_rejects_bad_shift_and_family():
    with pytest.raises(ValueError, match="shift must be non-negative"):
        fit_lead_time([5.0, 6.0], shift=-1.0)
    with pytest.raises(ValueError, match="shift must be a number or 'auto'"):
        fit_lead_time([5.0, 6.0], shift="nope")


@NO_DEADLINE
@given(st.integers(2, 200))
def test_standard_errors_shrink_with_sample_size(n):
    a, b = _standard_errors(0.0, n), _standard_errors(0.0, 2 * n)
    assert b[0] < a[0] and b[1] <= a[1]


# ------------------------------------------------------------------ empirical-Bayes blocks

@NO_DEADLINE
@given(st.lists(st.floats(-5.0, 5.0, **finite), min_size=2, max_size=8),
       st.lists(st.floats(0.01, 2.0, **finite), min_size=2, max_size=8))
def test_tau2_is_non_negative_and_zero_for_identical_estimates(theta, var):
    n = min(len(theta), len(var))
    t, v = np.array(theta[:n]), np.array(var[:n])
    assert estimate_tau2(t, v) >= 0.0
    assert estimate_tau2(np.full(n, 1.7), v) == 0.0      # Q = 0 < k-1 -> clamped


def test_tau2_hand_example_and_guards():
    # w=10 each, mean=1.5, Q=45, denom=20-200/20=10 -> (45-1)/10 = 4.4
    assert estimate_tau2([0.0, 3.0], [0.1, 0.1]) == pytest.approx(4.4)
    assert estimate_tau2([0.0, 1.0], [1.0, 1.0]) == 0.0
    assert np.isnan(estimate_tau2([1.0], [1.0]))
    with pytest.raises(ValueError):
        estimate_tau2([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        estimate_tau2([1.0, 2.0], [1.0, 0.0])


@NO_DEADLINE
@given(st.lists(st.floats(-5.0, 5.0, **finite), min_size=2, max_size=6),
       st.floats(0.0, 50.0, **finite))
def test_pooled_mean_with_equal_variances_is_the_arithmetic_mean(theta, tau2):
    t = np.array(theta)
    p = pooled_mean(t, np.ones(len(t)), tau2)
    assert p == pytest.approx(float(t.mean()), rel=1e-9, abs=1e-9)
    assert t.min() - 1e-9 <= p <= t.max() + 1e-9


def test_pooled_mean_weights_by_precision_when_tau2_is_zero():
    assert pooled_mean([0.0, 10.0], [1.0, 9.0], 0.0) == pytest.approx(1.0)


@NO_DEADLINE
@given(st.floats(-5.0, 5.0, **finite), st.floats(0.01, 10.0, **finite),
       st.floats(-5.0, 5.0, **finite), st.floats(0.01, 10.0, **finite))
def test_shrink_is_a_precision_weighted_average_with_a_smaller_variance(theta, var, pm, pv):
    post, pvar, b = shrink(theta, var, pm, pv)
    assert b == pytest.approx(var / (var + pv))
    assert post == pytest.approx(b * pm + (1 - b) * theta)
    assert pvar == pytest.approx((1 - b) * var) and pvar <= var + 1e-12
    lo, hi = sorted((theta, pm))
    assert lo - 1e-9 <= post <= hi + 1e-9


def test_shrink_limits_are_pure_data_and_pure_prior():
    assert shrink(2.0, 1e-9, 10.0, 1.0)[2] == pytest.approx(0.0, abs=1e-8)
    assert shrink(2.0, 1e9, 10.0, 1.0)[2] == pytest.approx(1.0, abs=1e-8)
    with pytest.raises(ValueError):
        shrink(1.0, 0.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        shrink(1.0, 1.0, 1.0, 0.0)


# ------------------------------------------------------------------ stated bias

def _flat_fit(mean, source="data"):
    return LeadTimeFit("lognormal", 0.0, float(np.log(mean)), 0.0, source=source)


def test_stated_bias_needs_three_suppliers_and_is_the_geometric_mean_ratio():
    fits = {k: _flat_fit(20.0) for k in "AB"}
    assert learn_stated_bias(fits, {"A": 10.0, "B": 10.0}) == (DEFAULT_STATED_BIAS, 0.25 ** 2)
    fits["C"] = _flat_fit(20.0)
    bias, var = learn_stated_bias(fits, {k: 10.0 for k in "ABC"})
    assert bias == pytest.approx(2.0) and var == pytest.approx(0.05 ** 2)


def test_only_data_source_fits_teach_the_bias():
    fits = {"A": _flat_fit(20.0), "B": _flat_fit(20.0, "shrunk"),
            "C": _flat_fit(20.0, "stated_prior")}
    assert learn_stated_bias(fits, {k: 10.0 for k in "ABC"})[0] == DEFAULT_STATED_BIAS


def test_learned_bias_is_clipped_to_a_sane_range():
    assert learn_stated_bias({k: _flat_fit(1000.0) for k in "ABC"},
                             {k: 1.0 for k in "ABC"})[0] == 4.0
    assert learn_stated_bias({k: _flat_fit(0.1) for k in "ABC"},
                             {k: 100.0 for k in "ABC"})[0] == 0.5


# ------------------------------------------------------------------ the hierarchy

@NO_DEADLINE
@given(st.integers(0, 2**31 - 1))
def test_hierarchy_covers_every_supplier_and_is_deterministic(seed):
    rng = np.random.default_rng(seed)
    data = {"rich": _receipts(rng, 60), "sparse": _receipts(rng, 2),
            "one": _receipts(rng, 1), "empty": np.array([])}
    a, b = fit_hierarchy(data), fit_hierarchy(data)
    assert set(a) == set(data)
    for k in data:
        f, g = a[k], b[k]
        assert (f.eta, f.zeta, f.source, f.shrinkage) == (g.eta, g.zeta, g.source, g.shrinkage)
        assert f.mean_days > f.shift >= 0.0 and f.cv > 0
        qf = f.quantile_function()
        assert qf.floor == f.shift and np.all(np.diff(qf.ppf(np.linspace(0, 1, 101))) >= -1e-9)
    assert a["empty"].n_obs == 0 and a["empty"].shrinkage == 1.0
    assert a["empty"].source == "global_prior"
    assert all(a[k].source == "shrunk" for k in ("rich", "sparse", "one"))


@SLOW
@given(st.integers(0, 2**31 - 1))
def test_more_receipts_mean_less_shrinkage(seed):
    rng = np.random.default_rng(seed)
    out = fit_hierarchy({"few": _receipts(rng, 5), "many": _receipts(rng, 300)})
    assert 0.0 <= out["many"].shrinkage < out["few"].shrinkage <= 1.0


def test_a_supplier_with_no_receipts_gets_a_prior_between_the_quote_and_the_portfolio():
    rng = np.random.default_rng(1)
    out = fit_hierarchy({"known": _receipts(rng, 80, mean=20.0), "new": np.array([])},
                        stated={"new": 10.0})
    f = out["new"]
    assert f.n_obs == 0 and f.shrinkage == 1.0 and f.source == "stated_prior"
    lo, hi = sorted((10.0 * DEFAULT_STATED_BIAS, out["known"].mean_days))
    assert lo - 1e-9 <= f.mean_days <= hi + 1e-9      # precision-weighted, so bracketed


def test_category_pooling_separates_fast_and_slow_categories():
    rng = np.random.default_rng(2)
    data = {"a1": _receipts(rng, 60, mean=8.0), "a2": _receipts(rng, 60, mean=9.0),
            "b1": _receipts(rng, 60, mean=30.0),
            "a_new": np.array([]), "b_new": np.array([]), "orphan": np.array([])}
    parents = {"a1": "A", "a2": "A", "b1": "B", "a_new": "A", "b_new": "B"}
    out = fit_hierarchy(data, parent_of=parents)
    assert out["a_new"].source == out["b_new"].source == "category_prior"
    assert out["orphan"].source == "global_prior"
    assert out["a_new"].mean_days < out["b_new"].mean_days


def test_sparse_suppliers_update_the_mean_but_keep_the_prior_cv():
    rng = np.random.default_rng(4)
    out = fit_hierarchy({"anchor": _receipts(rng, 100, mean=15.0, cv=0.5),
                         "sparse": _receipts(rng, 2, mean=40.0)}, min_obs=4)
    assert out["sparse"].n_obs == 2 and out["sparse"].source == "shrunk"
    assert out["sparse"].zeta == pytest.approx(out["anchor"].zeta)   # one own fit -> prior == it


def test_only_open_orders_count_as_no_receipts():
    o = LeadTimeObservations(np.array([30.0, 40.0]), np.array([True, True]))
    out = fit_hierarchy({"known": _receipts(np.random.default_rng(8), 60), "open": o})
    assert out["open"].n_obs == 0 and out["open"].shrinkage == 1.0
    assert out["open"].n_censored == 2


def test_hierarchy_respects_a_per_supplier_shift_and_rejects_a_negative_one():
    rng = np.random.default_rng(6)
    data = {"a": 5.0 + _receipts(rng, 40, mean=10.0), "b": _receipts(rng, 40)}
    out = fit_hierarchy(data, shift={"a": 5.0, "b": 0.0})
    assert out["a"].shift == 5.0 and out["b"].shift == 0.0
    assert out["a"].quantile_function().floor == 5.0
    with pytest.raises(ValueError, match="shift must be non-negative"):
        fit_hierarchy(data, shift={"a": -1.0, "b": 0.0})


def test_empty_portfolio_falls_back_to_the_documented_defaults():
    f = fit_hierarchy({"new": np.array([])})["new"]
    assert f.source == "global_prior" and f.shrinkage == 1.0
    assert f.mean_days == pytest.approx(DEFAULT_MEAN_DAYS, rel=1e-9)
    assert f.cv == pytest.approx(DEFAULT_CV, rel=1e-9)
    assert f.se_eta == pytest.approx(np.sqrt(WEAK_TAU2_ETA))


def test_identical_receipts_have_zero_mad_and_are_never_trimmed():
    """The robust z-score divides by the MAD. With >= 8 identical receipts the MAD is 0, so
    trimming is skipped — and stays skipped with a wild value alongside, because the median
    absolute deviation is still 0. Documented limit of the guard, not a bug."""
    x = np.full(12, 10.0)
    f = fit_lead_time(x, outlier_z=4.0)
    assert f.n_dropped == 0 and f.n_obs == 12
    # Zero empirical dispersion pins cv at its floor; the log-location MLE matches the geometric
    # mean, so the fitted arithmetic mean is 10 * exp(s^2/2), not 10.
    s2 = float(np.log1p(CV_BOUNDS[0] ** 2))
    assert f.cv == pytest.approx(CV_BOUNDS[0], rel=1e-6)
    assert f.mean_days == pytest.approx(10.0 * np.exp(0.5 * s2), rel=1e-6)
    g = fit_lead_time(np.append(x, 1000.0), outlier_z=4.0)
    assert g.n_dropped == 0 and g.n_obs == 13      # MAD still 0 -> the outlier survives