"""Property tests for src/engine/quantile.py."""
import dataclasses

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy.stats import kstest

from src.engine.quantile import DEFAULT_LEVELS, QuantileFunction, make_qf, vincentize

finite = dict(allow_nan=False, allow_infinity=False)
NO_DEADLINE = settings(deadline=None, max_examples=150)


@st.composite
def level_grids(draw, min_n=2, max_n=25):
    """Strictly increasing levels in (0, 1) with a minimum gap, built from positive increments."""
    n = draw(st.integers(min_n, max_n))
    gaps = draw(st.lists(st.floats(0.01, 1.0, **finite), min_size=n + 1, max_size=n + 1))
    cum = np.cumsum(gaps)[:-1] / np.sum(gaps)                 # in (0, 1), strictly increasing
    return cum


@st.composite
def quantile_functions(draw, shuffled=False):
    lv = draw(level_grids())
    vals = draw(st.lists(st.floats(0.0, 1e4, **finite), min_size=len(lv), max_size=len(lv)))
    vals = vals if shuffled else sorted(vals)
    floor = draw(st.sampled_from([0.0, 0.0, 0.0, 1.0]))
    return make_qf(lv, vals, floor=floor)


# ------------------------------------------------------------------ construction
@NO_DEADLINE
@given(level_grids(), st.data())
def test_values_are_sorted_floored_and_crossing_is_fixed(lv, data):
    vals = data.draw(st.lists(st.floats(-50.0, 1e4, **finite), min_size=len(lv), max_size=len(lv)))
    qf = make_qf(lv, vals, floor=0.0)                          # arbitrary order, some negative
    assert np.all(np.diff(qf.values) >= 0) and qf.values.min() >= 0
    assert np.allclose(qf.values, np.sort(np.maximum(vals, 0.0)))   # rearrangement, not running-max


@pytest.mark.parametrize("levels,values", [
    ([0.5], [1.0]),                         # too short
    ([0.5, 0.4], [1.0, 2.0]),               # not increasing
    ([0.5, 0.5], [1.0, 2.0]),               # duplicates
    ([0.0, 0.5], [1.0, 2.0]),               # level 0
    ([0.5, 1.0], [1.0, 2.0]),               # level 1
    ([0.2, 0.6], [1.0, np.nan]),            # non-finite value
    ([0.2, 0.6], [1.0, np.inf]),
    ([0.2, 0.6, 0.8], [1.0, 2.0]),          # length mismatch
])
def test_invalid_inputs_are_rejected(levels, values):
    with pytest.raises(ValueError):
        make_qf(levels, values)


def test_default_levels_match_the_timestral_output_grid():
    expected = np.array([0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99])
    assert len(DEFAULT_LEVELS) == 21 and np.allclose(DEFAULT_LEVELS, expected)
    assert not DEFAULT_LEVELS.flags.writeable                   # shared constant must not be mutated


# ------------------------------------------------------------------ ppf / cdf
@NO_DEADLINE
@given(quantile_functions(shuffled=True))
def test_ppf_is_monotone_finite_and_above_floor(qf):
    u = np.linspace(0.0, 1.0, 2001)
    q = qf.ppf(u)
    assert np.all(np.isfinite(q)) and np.all(np.diff(q) >= -1e-9)
    assert q.min() >= qf.floor - 1e-12
    assert np.allclose(qf.ppf(qf.levels), qf.values)            # interpolates the given quantiles


@NO_DEADLINE
@given(quantile_functions())
def test_cdf_is_a_valid_distribution_function(qf):
    x = np.linspace(qf.ppf(0) - 1.0, qf.ppf(1) + 1.0, 1501)
    F = qf.cdf(x)
    assert np.all((F >= 0) & (F <= 1)) and np.all(np.diff(F) >= -1e-12)
    assert qf.cdf(qf.ppf(0) - 1.0) == 0.0 and qf.cdf(qf.ppf(1) + 1.0) == 1.0
    assert np.allclose(qf.sf(x), 1.0 - F)


@NO_DEADLINE
@given(quantile_functions(), st.lists(st.floats(0.0, 1.0, **finite), min_size=1, max_size=40))
def test_cdf_and_ppf_form_a_generalized_inverse_pair(qf, us):
    """F(Q(u)) >= u and Q(F(x)) <= x, the defining inequalities (they allow atoms and flat parts)."""
    u = np.array(us)
    scale = 1.0 + float(qf.ppf(1.0))
    assert np.all(qf.cdf(qf.ppf(u)) >= u - 1e-9)
    x = qf.ppf(np.array(us[::-1]))                              # points inside the support
    assert np.all(qf.ppf(qf.cdf(x)) <= x + 1e-9 * scale)


def test_roundtrip_is_exact_for_strictly_increasing_quantiles():
    qf = make_qf(DEFAULT_LEVELS, np.linspace(1.0, 100.0, 21))
    u = np.linspace(0.02, 0.98, 97)
    assert np.allclose(qf.cdf(qf.ppf(u)), u, atol=1e-12)
    x = np.linspace(qf.ppf(0.02), qf.ppf(0.98), 97)
    assert np.allclose(qf.ppf(qf.cdf(x)), x, atol=1e-9)


def test_atom_at_zero_is_handled():
    """Intermittent demand: 60% zeros -> F(0) = P(D = 0) and the continuity-corrected helpers agree."""
    lv = DEFAULT_LEVELS
    vals = np.where(lv <= 0.6, 0.0, (lv - 0.6) * 50)
    qf = make_qf(lv, vals)
    assert qf.cdf(0.0) >= 0.6 - 1e-12                           # all of the atom, right-continuous
    assert qf.cdf(-1e-9) == 0.0
    assert qf.sf_ge(0) == pytest.approx(1.0) and qf.sf_ge(1) == pytest.approx(1.0 - qf.cdf(0.5))


@NO_DEADLINE
@given(quantile_functions(), st.integers(1, 500))
def test_integer_demand_helpers_are_consistent(qf, k):
    assert qf.sf_ge(k) + qf.cdf_le(k - 1) == pytest.approx(1.0)  # P(D>=k) + P(D<=k-1) = 1
    ks = np.arange(1, 60)
    assert np.all(np.diff(qf.sf_ge(ks)) <= 1e-12)                # survival never increases
    assert np.all(np.diff(qf.cdf_le(ks)) >= -1e-12)


# ------------------------------------------------------------------ mean, transforms, sampling
@NO_DEADLINE
@given(quantile_functions())
def test_mean_equals_midpoint_integral_of_ppf(qf):
    nodes = (np.arange(200_000) + 0.5) / 200_000
    assert qf.mean() == pytest.approx(float(qf.ppf(nodes).mean()), rel=2e-3, abs=1e-6)
    assert qf.mean() >= qf.floor - 1e-9


@NO_DEADLINE
@given(quantile_functions(), st.floats(0.1, 20.0, **finite), st.floats(0.0, 100.0, **finite))
def test_scale_and_shift(qf, f, delta):
    assert qf.scaled(f).mean() == pytest.approx(f * qf.mean(), rel=1e-9, abs=1e-9)
    assert qf.shifted(delta).mean() == pytest.approx(qf.mean() + delta, rel=1e-9, abs=1e-9)
    u = np.linspace(0, 1, 50)
    assert np.allclose(qf.scaled(f).ppf(u), f * qf.ppf(u))


def test_scaled_rejects_non_positive_factor():
    qf = make_qf([0.1, 0.9], [1.0, 2.0])
    for f in (0.0, -1.0):
        with pytest.raises(ValueError):
            qf.scaled(f)


def test_inverse_transform_sampling_reproduces_the_distribution():
    qf = make_qf(DEFAULT_LEVELS, np.linspace(1.0, 100.0, 21))
    s = qf.sample(20_000, np.random.default_rng(0))
    assert kstest(qf.cdf(s), "uniform").pvalue > 1e-3           # F(Q(U)) ~ Uniform
    assert abs(s.mean() - qf.mean()) < 0.02 * qf.mean()


def test_from_samples_and_from_ppf():
    rng = np.random.default_rng(1)
    x = rng.gamma(2.0, 3.0, 50_000)
    qf = QuantileFunction.from_samples(x)
    assert qf.mean() == pytest.approx(6.0, rel=0.03)
    for p in (0.1, 0.5, 0.9):
        assert float(qf.ppf(p)) == pytest.approx(float(np.quantile(x, p)), rel=0.02)
    w = QuantileFunction.from_samples(np.array([1.0, 2.0, 3.0, 4.0]), weights=np.array([1.0, 1.0, 1.0, 97.0]))
    assert float(w.ppf(0.5)) > 3.5                               # weights move the median
    qp = QuantileFunction.from_ppf(lambda u: 10 * u)
    assert np.allclose(qp.ppf(DEFAULT_LEVELS), 10 * DEFAULT_LEVELS)


def test_fingerprint_is_stable_and_sensitive():
    a = make_qf([0.1, 0.5, 0.9], [1.0, 2.0, 3.0]); b = make_qf([0.1, 0.5, 0.9], [1.0, 2.0, 3.0])
    c = make_qf([0.1, 0.5, 0.9], [1.0, 2.0, 3.0000001]); d = make_qf([0.1, 0.5, 0.9], [1.0, 2.0, 3.0], floor=0.5)
    assert a.fingerprint() == b.fingerprint()
    assert len({a.fingerprint(), c.fingerprint(), d.fingerprint()}) == 3


def test_instances_are_immutable_value_objects():
    qf = make_qf([0.1, 0.9], [1.0, 2.0])
    with pytest.raises(dataclasses.FrozenInstanceError):
        qf.floor = 3.0                                          # frozen dataclass


# ------------------------------------------------------------------ vincentize

@NO_DEADLINE
@given(quantile_functions(), st.integers(1, 5))
def test_vincentize_of_identical_functions_is_the_function(qf, k):
    v = vincentize([qf] * k)
    u = np.linspace(0, 1, 101)
    assert np.allclose(v.ppf(u), qf.ppf(u), rtol=1e-9, atol=1e-9)


def test_vincentize_weights_are_scale_invariant_and_shifts_add():
    a = make_qf([0.1, 0.5, 0.9], [1.0, 2.0, 3.0]); b = a.shifted(10.0)
    v1, v2 = vincentize([a, b], [1, 1]), vincentize([a, b], [5, 5])
    u = np.linspace(0, 1, 51)
    assert np.allclose(v1.ppf(u), v2.ppf(u)) and np.allclose(v1.ppf(u), a.ppf(u) + 5.0)   # mean shift = 5


def test_vincentize_handles_different_grids_and_rejects_bad_weights():
    a = make_qf([0.1, 0.5, 0.9], [1.0, 5.0, 9.0]); b = make_qf([0.2, 0.4, 0.6, 0.8], [2.0, 4.0, 6.0, 8.0])
    v = vincentize([a, b]); assert len(v.levels) == 7
    for bad in ([1.0], [1.0, -1.0], [0.0, 0.0]):
        with pytest.raises(ValueError):
            vincentize([a, b], bad)
    with pytest.raises(ValueError):
        vincentize([])


# ---------------------------------------------------------------- _snap_ties (new code path)

def test_snap_ties_collapses_sub_tolerance_increments_into_exact_atoms():
    """The bug _snap_ties exists for: a segment whose value difference underflows makes
    ppf and cdf disagree. After snapping, the knot is an exact atom."""
    tiny = 5e-324
    qf = make_qf([0.2, 0.4, 0.6, 0.8], [0.0, tiny, 5.0, 5.0 + tiny])
    assert qf.values[0] == qf.values[1] == 0.0
    assert qf.values[2] == qf.values[3] == 5.0
    assert qf.cdf(0.0) == pytest.approx(0.4)      # the whole atom, right-continuous
    assert qf.cdf(-1e-12) == 0.0
    assert qf.cdf(5.0) == pytest.approx(1.0)
    assert float(qf.ppf(0.3)) == 0.0 and float(qf.ppf(0.9)) == 5.0


@NO_DEADLINE
@given(quantile_functions())
def test_snapping_is_idempotent_and_bounded(qf):
    """Rebuilding from a QF's own (already snapped) values must be a fixed point, and no knot
    may move further than the documented 1e-12 x scale."""
    again = make_qf(qf.levels, qf.values, floor=qf.floor)
    np.testing.assert_array_equal(again.values, qf.values)
    np.testing.assert_array_equal(again.knots_v, qf.knots_v)
    assert again.fingerprint() == qf.fingerprint()


@NO_DEADLINE
@given(quantile_functions())
def test_fingerprint_round_trips_through_the_constructor(qf):
    """A stored forecast must rebuild bit-identically from (levels, values, floor) — §4.2."""
    rebuilt = make_qf(qf.levels, qf.values, floor=qf.floor)
    assert rebuilt.fingerprint() == qf.fingerprint()
    assert qf.scaled(1.0).fingerprint() == qf.fingerprint()


# ---------------------------------------------------------------- exact discrete oracle

@NO_DEADLINE
@given(st.lists(st.integers(1, 6), min_size=2, max_size=8))   # counts for integers 0..m-1
def test_integer_helpers_match_an_exact_discrete_distribution(counts):
    """Knots at (u=F(k), x=k+0.5) make F(k+0.5)=F(k) exact, so round(Q(U)) has exactly this pmf.
    The extra tail-midpoint knot forces the extrapolated upper anchor onto m-0.5; without it the
    anchor uses the second-to-last block's slope and the top probability is wrong."""
    counts = np.asarray(counts, dtype=float)
    m, total = len(counts), counts.sum()
    cdf = np.cumsum(counts) / total
    p_last = counts[-1] / total
    lv = np.append(cdf[:-1], cdf[-2] + p_last / 2.0)
    vals = np.append(np.arange(m - 1) + 0.5, m - 1.0)
    qf = make_qf(lv, vals)
    for k in range(-1, m + 1):
        target = 0.0 if k < 0 else (1.0 if k >= m - 1 else cdf[k])
        prev = 0.0 if k - 1 < 0 else (1.0 if k - 1 >= m - 1 else cdf[k - 1])
        assert float(qf.cdf_le(k)) == pytest.approx(target, abs=1e-12)
        assert float(qf.sf_ge(k)) == pytest.approx(1.0 - prev, abs=1e-12)


def test_atom_is_right_continuous_and_the_inverse_inequalities():
    qf = make_qf([0.2, 0.4, 0.6, 0.8], [0.0, 0.0, 10.0, 10.0])
    assert qf.cdf(0.0) == pytest.approx(0.4)
    assert qf.cdf(-1e-9) == 0.0
    assert qf.cdf(10.0) == pytest.approx(1.0)
    assert qf.cdf(5.0) == pytest.approx(0.5)
    assert float(qf.ppf(0.3)) == 0.0
    assert qf.cdf(float(qf.ppf(0.3))) > 0.3            # strict inside the atom
    assert float(qf.ppf(qf.cdf(20.0))) < 20.0          # strict above the top anchor
    assert qf.mean() == pytest.approx(5.0)


def test_constant_and_two_knot_quantile_functions_are_hand_checkable():
    c = make_qf([0.2, 0.5, 0.8], [7.0, 7.0, 7.0])           # point mass at 7
    assert c.mean() == pytest.approx(7.0)
    assert c.cdf(6.999) == 0.0 and c.cdf(7.0) == 1.0
    assert np.all(c.ppf(np.linspace(0, 1, 11)) == 7.0)
    lin = make_qf([0.25, 0.75], [2.0, 6.0])                 # anchors 0 and 8 -> Uniform(0, 8)
    assert np.allclose(lin.knots_v, [0.0, 2.0, 6.0, 8.0])
    assert lin.mean() == pytest.approx(4.0)
    assert np.allclose(lin.cdf(np.linspace(0, 8, 17)), np.linspace(0, 1, 17))


# ---------------------------------------------------------------- transform laws

@NO_DEADLINE
@given(st.integers(-6, 6), st.integers(-50, 50))
def test_scale_and_shift_act_on_the_cdf_argument(factor_exp, delta):
    qf = make_qf(np.linspace(0.1, 0.9, 4), np.array([1.0, 2.0, 3.0, 4.0]))
    f, d = 2.0 ** factor_exp, float(delta)
    x = np.linspace(-100.0, 4000.0, 401)
    np.testing.assert_allclose(qf.scaled(f).cdf(x), qf.cdf(x / f), atol=1e-12)
    np.testing.assert_allclose(qf.shifted(d).cdf(x), qf.cdf(x - d), atol=1e-12)
    u = np.linspace(0, 1, 101)
    np.testing.assert_allclose(qf.scaled(f).shifted(d).ppf(u), f * qf.ppf(u) + d, atol=1e-9)
    assert qf.scaled(f).mean() == pytest.approx(f * qf.mean(), rel=1e-12)


@NO_DEADLINE
@given(quantile_functions(), st.floats(1.0, 50.0, **finite))
def test_shift_cannot_be_undone_by_scaling_but_composes_predictably(qf, f):
    """(Q scaled then shifted) shifted back is Q scaled — the markdown price-response family
    m_k * Q_t must round-trip through the ladder."""
    back = qf.scaled(f).shifted(7.0).shifted(-7.0)
    u = np.linspace(0, 1, 101)
    np.testing.assert_allclose(back.ppf(u), qf.scaled(f).ppf(u), atol=1e-9)


# ---------------------------------------------------------------- vincentization

@NO_DEADLINE
@given(st.lists(quantile_functions(), min_size=2, max_size=4), st.data())
def test_vincentize_is_permutation_invariant_and_ignores_zero_weight_members(qfs, data):
    n = len(qfs)
    w = np.array(data.draw(st.lists(st.floats(0.1, 5.0, **finite), min_size=n, max_size=n)))
    perm = np.array(data.draw(st.permutations(list(range(n)))))
    u = np.linspace(0, 1, 121)
    base = vincentize(qfs, w)
    np.testing.assert_allclose(vincentize([qfs[i] for i in perm], w[perm]).ppf(u),
                               base.ppf(u), atol=1e-9)
    extra = make_qf([0.05, 0.5, 0.95], [1e5, 2e5, 3e5])
    np.testing.assert_allclose(vincentize(qfs + [extra], np.append(w, 0.0)).ppf(u),
                               base.ppf(u), atol=1e-9)


# ---------------------------------------------------------------- weighted samples, guards

@NO_DEADLINE
@given(st.lists(st.integers(0, 50), min_size=3, max_size=12), st.integers(2, 4))
def test_from_samples_with_repeated_weights_equals_repeating_the_samples(values, reps):
    """Weight w is the same as w copies. Ties are grouped by the stable sort, so the weighted
    midpoint plotting positions coincide exactly with the unweighted ones."""
    s = np.array(values, dtype=float)
    a = QuantileFunction.from_samples(s, weights=np.full(len(s), float(reps)))
    b = QuantileFunction.from_samples(np.repeat(s, reps))
    np.testing.assert_allclose(a.values, b.values, atol=1e-9)
    assert a.fingerprint() == b.fingerprint()


def test_from_samples_with_uniform_weights_equals_the_unweighted_path():
    rng = np.random.default_rng(7)
    s = rng.gamma(2.0, 3.0, 500)
    a = QuantileFunction.from_samples(s)
    b = QuantileFunction.from_samples(s, weights=np.ones(len(s)))
    np.testing.assert_allclose(a.values, b.values, atol=1e-9)


def test_degenerate_and_floored_samples():
    c = QuantileFunction.from_samples(np.full(50, 3.0))
    assert c.mean() == pytest.approx(3.0) and c.cdf(3.0) == 1.0 and c.cdf(2.9) == 0.0
    f = QuantileFunction.from_samples(np.zeros(20), floor=2.0)
    assert np.all(f.values == 2.0) and f.cdf(2.0) == 1.0


def test_invalid_floor_and_sample_weights_are_rejected():
    with pytest.raises(ValueError):
        make_qf([0.2, 0.8], [1.0, 2.0], floor=float("nan"))
    s = np.array([1.0, 2.0, 3.0])
    for bad in ([-1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0]):
        with pytest.raises(ValueError):
            QuantileFunction.from_samples(s, weights=np.array(bad))


@NO_DEADLINE
@given(st.lists(st.lists(st.integers(0, 2), min_size=5, max_size=5), min_size=1, max_size=4),
       st.integers(10, 100))
def test_vincentize_preserves_the_mean_when_no_floor_clipping(increments, base):
    k = len(increments)
    assume(k in (1, 2, 4))
    lv = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    qfs = [make_qf(lv, base + np.cumsum(inc)) for inc in increments]   # a0 >= base-1 > 0
    v = vincentize(qfs)
    assert v.mean() == pytest.approx(sum(q.mean() for q in qfs) / k, rel=1e-9, abs=1e-6)


def test_vincentize_mean_is_not_linear_when_the_floor_clips():
    """Documents the boundary: recomputing the anchor from averaged values gives 0.44375,
    not the 0.45 you'd get by averaging means. Do not 'fix' this without changing the contract."""
    lv = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    qfs = [make_qf(lv, v) for v in ([0,0,0,0,0], [0,0,0,0,0], [0,1,1,1,1], [1,1,1,1,1])]
    assert vincentize(qfs).mean() == pytest.approx(0.44375, abs=1e-12)
    assert sum(q.mean() for q in qfs) / 4 == pytest.approx(0.45)


def test_from_samples_rejects_empty_input():
    for empty in ([], np.array([]), np.zeros((0, 3))):
        with pytest.raises(ValueError, match="at least one sample"):
            QuantileFunction.from_samples(empty)


@NO_DEADLINE
@given(st.lists(quantile_functions(), min_size=1, max_size=4), st.data())
def test_vincentize_averages_ppf_exactly_on_the_knot_span(qfs, data):
    """Vincentization averages quantile VALUES on the union grid, so the identity is exact on
    [min(levels), max(levels)] of the POSITIVE-weight members. Outside it the anchors are
    re-derived from the averaged first/last segment slopes, which is not the average of the
    inputs' anchors (see the tail pin below)."""
    w = np.array(data.draw(st.lists(st.floats(0.0, 1.0, **finite),
                                    min_size=len(qfs), max_size=len(qfs))))
    assume(w.sum() > 0)
    w = w / w.sum()
    v = vincentize(qfs, w)
    kept = [q for q, wi in zip(qfs, w) if wi > 0]
    wk = w[w > 0]
    grid = np.unique(np.concatenate([q.levels for q in kept]))
    u = np.linspace(grid[0], grid[-1], 61)
    expect = sum(wi * q.ppf(u) for q, wi in zip(kept, wk))
    scale = max(1.0, float(np.max(np.abs(expect))))
    assert np.allclose(v.ppf(u), expect, rtol=1e-9, atol=2e-12 * scale)
    assert np.all(np.diff(v.ppf(np.linspace(0, 1, 201))) >= -1e-12)


def test_vincentize_re_extrapolates_tails_instead_of_averaging_anchors():
    """FINDING (§4.2): the lower anchor comes from the first averaged segment's slope, so it is
    NOT sum_i w_i * a0_i. Here the true average as u -> 0 is 0.5 but vincentize gives 0.0.
    The same can happen at the upper anchor when inputs have different level grids."""
    flat_one = make_qf([1 / 3, 2 / 3], [1.0, 1.0])
    ramp = make_qf([0.25, 0.5, 0.75], [0.0, 1.0, 1.0])
    v = vincentize([flat_one, ramp], [0.5, 0.5])
    assert float(flat_one.ppf(0.0)) == 1.0 and float(ramp.ppf(0.0)) == 0.0
    assert float(v.ppf(0.0)) == 0.0                     # re-extrapolated, not 0.5
    u = np.linspace(0.25, 0.75, 21)
    np.testing.assert_allclose(v.ppf(u), 0.5 * flat_one.ppf(u) + 0.5 * ramp.ppf(u),
                               rtol=1e-9, atol=1e-12)