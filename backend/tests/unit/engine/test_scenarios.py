# backend/tests/unit/engine/test_scenarios.py
"""Property-based tests for engine/scenarios.py.

Property groups
  1. Contracts: shapes, dtypes, weights, bounds, integrality, meta, sobol power-of-two rounding.
  2. CRN: byte-identical reproducibility; SKU columns invariant to add/remove/reorder of other
     SKUs and suppliers; seed sensitivity; degenerate marginals hide the seed.
  3. Dependence (exact): rho_lead=1 makes same-supplier lead columns identical; antithetic
     mirroring Q(u) + Q(1-u) = 2*mu for symmetric quantile functions; cyclic per-day QFs.
  4. Dependence (statistical, @slow): recovered-normal correlations match rho_global /
     rho_global+rho_sku; supplier lead rank-correlation; marginal KS against the QF.
  5. protection_demand: brute-force oracle, monotonicity in lead and review, horizon guard.
  6. reduce_scenarios: real-row subset, mass conservation, determinism, greedy nesting,
     Kantorovich monotonicity, k=1 independent oracle (scipy cdist), chunk/lead_weight
     invariances, protection-window locality.

Tolerance policy: statistical tests use R=4096. corr se ~ 1/sqrt(R) ~ 0.016 -> tol 0.07 (~4.5 sigma);
KS critical ~ 1.36/sqrt(R) ~ 0.021 -> tol 0.05. Failure probability per example < 1e-6.
Import root assumes `engine` is importable (pythonpath=src); adjust to your packaging.
"""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from scipy.spatial.distance import cdist
from scipy.stats import norm, spearmanr

from engine import scenarios as sc
from engine.contracts import ScenarioSet
from engine.quantile import QuantileFunction, make_qf

# --------------------------------------------------------------------------- helpers


def inc_qf(increments, lo=0.1, hi=0.9, base=0.0) -> QuantileFunction:
    """Strictly increasing QF (so cdf is an exact inverse of ppf)."""
    v = base + np.cumsum(np.asarray(increments, dtype=float))
    return make_qf(np.linspace(lo, hi, len(v)), v)


def const_qf(v: float) -> QuantileFunction:
    return make_qf([0.2, 0.8], [v, v])


def symmetric_qf(mu: float, hw: float) -> QuantileFunction:
    """Q(1-u) = 2*mu - Q(u) exactly (symmetric knots, values and anchor slopes)."""
    return make_qf([0.1, 0.3, 0.5, 0.7, 0.9], mu + hw * np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))


def recover_normals(x: np.ndarray, qf: QuantileFunction) -> np.ndarray:
    """Invert the marginal transform: x = Q(Phi(z)) -> z. Exact for strictly increasing Q."""
    u = np.clip(qf.cdf(np.asarray(x, dtype=np.float64)), 1e-12, 1.0 - 1e-12)
    return norm.ppf(u)


def ks_stat(x: np.ndarray, qf: QuantileFunction) -> float:
    xs = np.sort(np.asarray(x, dtype=np.float64))
    n = len(xs)
    F = qf.cdf(xs)
    return float(max(np.max(np.arange(1, n + 1) / n - F), np.max(F - np.arange(n) / n)))


def oracle_pd(scn: ScenarioSet, review: int) -> np.ndarray:
    """Independent brute-force protection-interval demand."""
    R, N, _ = scn.daily.shape
    out = np.zeros((R, N))
    for r in range(R):
        for i in range(N):
            out[r, i] = scn.daily[r, i, : scn.lead_days[r, i] + review].sum(dtype=np.float64)
    return out


def next_pow2(n: int) -> int:
    p = 1
    while p < max(2, n):
        p <<= 1
    return p


def lead_qfs(support=(1.0, 2.0, 2.0)) -> dict:
    q = inc_qf(support, base=1.0)
    return {"S0": q, "S1": q}


def gen(
    keys,
    suppliers,
    qfs,
    *,
    horizon=16,
    n=16,
    seed=0,
    review=3,
    sampler="mc",
    rho_global=0.15,
    rho_sku=0.25,
    rho_lead=0.8,
    antithetic=False,
    integer_demand=True,
    leads=None,
    min_lead=1,
):
    return sc.generate_scenarios(
        keys,
        qfs,
        suppliers,
        leads or lead_qfs(),
        horizon=horizon,
        n_scenarios=n,
        seed=seed,
        review_days=review,
        rho_global=rho_global,
        rho_sku=rho_sku,
        rho_lead=rho_lead,
        sampler=sampler,
        antithetic=antithetic,
        min_lead_days=min_lead,
        integer_demand=integer_demand,
    )


# --------------------------------------------------------------------------- strategies

st_seed = st.integers(0, 2**31 - 1)
st_increments = st.lists(st.floats(0.5, 15.0, allow_nan=False, allow_infinity=False), min_size=3, max_size=6)


@st.composite
def gen_params(draw, n_max=32):
    keys = draw(st.lists(st.text(alphabet="abcdefgh", min_size=1, max_size=4), min_size=1, max_size=4, unique=True))
    suppliers = draw(st.lists(st.sampled_from(["S0", "S1"]), min_size=len(keys), max_size=len(keys)))
    qfs = [inc_qf(draw(st_increments)) for _ in keys]
    n = draw(st.integers(1, n_max))
    sampler = draw(st.sampled_from(["mc", "lhs", "sobol"]))
    antithetic = draw(st.booleans())
    if antithetic:
        sampler = "mc"
        n += n % 2
    review = draw(st.integers(0, 5))
    min_lead = draw(st.integers(1, 3))
    horizon = draw(st.integers(review + min_lead + 1, review + min_lead + 15))
    g = draw(st.floats(0.0, 0.45, allow_nan=False))
    k = draw(st.floats(0.0, 0.45, allow_nan=False))
    assume(g + k < 0.95)
    return dict(
        keys=keys,
        suppliers=suppliers,
        qfs=qfs,
        horizon=horizon,
        n=n,
        seed=draw(st_seed),
        review=review,
        sampler=sampler,
        rho_global=g,
        rho_sku=k,
        rho_lead=draw(st.floats(0.0, 1.0)),
        antithetic=antithetic,
        integer_demand=draw(st.booleans()),
        min_lead=min_lead,
    )


def call(p, **over):
    kw = dict(
        horizon=p["horizon"],
        n=p["n"],
        seed=p["seed"],
        review=p["review"],
        sampler=p["sampler"],
        rho_global=p["rho_global"],
        rho_sku=p["rho_sku"],
        rho_lead=p["rho_lead"],
        antithetic=p["antithetic"],
        integer_demand=p["integer_demand"],
        min_lead=p["min_lead"],
    )
    kw.update(over)
    return gen(p["keys"], p["suppliers"], p["qfs"], **kw)


# --------------------------------------------------------------------------- 1. contracts


@given(gen_params())
@settings(max_examples=40, deadline=None)
def test_shapes_dtypes_weights_meta(p):
    scn = call(p)
    R = next_pow2(p["n"]) if p["sampler"] == "sobol" else p["n"]
    N, H = len(p["keys"]), p["horizon"]
    assert scn.daily.shape == (R, N, H) and scn.daily.dtype == np.float32
    assert scn.lead_days.shape == (R, N) and scn.lead_days.dtype == np.int32
    assert scn.weights.shape == (R,)
    np.testing.assert_allclose(scn.weights, 1.0 / R)
    assert scn.keys == tuple(p["keys"])
    assert scn.meta["requested_n"] == p["n"] and scn.meta["sampler"] == p["sampler"]
    assert 0.0 <= scn.meta["lead_clipped_frac"] <= 1.0
    assert np.isfinite(scn.daily).all()


@given(gen_params())
@settings(max_examples=40, deadline=None)
def test_bounds_and_integrality(p):
    scn = call(p)
    assert (scn.daily >= 0).all()
    if p["integer_demand"]:
        np.testing.assert_array_equal(scn.daily, np.rint(scn.daily))
    assert (scn.lead_days >= p["min_lead"]).all()
    assert (scn.lead_days <= p["horizon"] - p["review"]).all()


@given(st.integers(1, 70), st_seed)
@settings(max_examples=25, deadline=None)
def test_sobol_rounds_up_to_power_of_two(n, seed):
    scn = gen(["a"], ["S0"], [inc_qf([2, 3, 4])], n=n, seed=seed, sampler="sobol")
    assert scn.n_scenarios == next_pow2(n)


@given(gen_params())
@settings(max_examples=25, deadline=None)
def test_continuous_demand_is_not_integral(p):
    scn = call(p, integer_demand=False)
    assert not np.all(scn.daily == np.rint(scn.daily))


# --------------------------------------------------------------------------- 2. CRN


@given(gen_params())
@settings(max_examples=30, deadline=None)
def test_reproducibility_byte_identical(p):
    a, b = call(p), call(p)
    np.testing.assert_array_equal(a.daily, b.daily)
    np.testing.assert_array_equal(a.lead_days, b.lead_days)
    assert a.fingerprint() == b.fingerprint()


@given(gen_params(n_max=16))
@settings(max_examples=30, deadline=None)
def test_crn_stable_under_add_remove_reorder(p):
    """The flagship CRN property: a SKU's draws depend only on (seed, its key, horizon, R, sampler)."""
    full = call(p)
    keys, sup = p["keys"], p["suppliers"]
    keep = list(range(len(keys)))[::2] or [0]  # remove some SKUs
    sub_keys = [keys[i] for i in keep]
    sub = gen(
        sub_keys,
        [sup[i] for i in keep],
        [p["qfs"][i] for i in keep],
        horizon=p["horizon"],
        n=p["n"],
        seed=p["seed"],
        review=p["review"],
        sampler=p["sampler"],
        rho_global=p["rho_global"],
        rho_sku=p["rho_sku"],
        rho_lead=p["rho_lead"],
        antithetic=p["antithetic"],
        integer_demand=p["integer_demand"],
        min_lead=p["min_lead"],
    )
    for j, i in enumerate(keep):
        np.testing.assert_array_equal(sub.daily[:, j, :], full.daily[:, i, :])
        np.testing.assert_array_equal(sub.lead_days[:, j], full.lead_days[:, i])
    # reorder + add a brand-new SKU: existing columns untouched
    new_keys = list(reversed(keys)) + ["zz_new"]
    new_sup = list(reversed(sup)) + ["S1"]
    new_qfs = list(reversed(p["qfs"])) + [inc_qf([1, 2, 3])]
    ext = gen(
        new_keys,
        new_sup,
        new_qfs,
        horizon=p["horizon"],
        n=p["n"],
        seed=p["seed"],
        review=p["review"],
        sampler=p["sampler"],
        rho_global=p["rho_global"],
        rho_sku=p["rho_sku"],
        rho_lead=p["rho_lead"],
        antithetic=p["antithetic"],
        integer_demand=p["integer_demand"],
        min_lead=p["min_lead"],
    )
    for i, k in enumerate(keys):
        j = ext.index(k)
        np.testing.assert_array_equal(ext.daily[:, j, :], full.daily[:, i, :])
        np.testing.assert_array_equal(ext.lead_days[:, j], full.lead_days[:, i])


@given(st_seed)
@settings(max_examples=15, deadline=None)
def test_seed_changes_draws(seed):
    q = [inc_qf([2, 3, 4])]
    a = gen(["a"], ["S0"], q, seed=seed, integer_demand=False)
    b = gen(["a"], ["S0"], q, seed=seed + 1, integer_demand=False)
    assert not np.array_equal(a.daily, b.daily)
    assert not np.array_equal(a.lead_days, b.lead_days)


def test_degenerate_marginal_hides_seed_but_lead_does_not():
    a = gen(["a"], ["S0"], [const_qf(5.0)], seed=1)
    b = gen(["a"], ["S0"], [const_qf(5.0)], seed=2)
    np.testing.assert_array_equal(a.daily, b.daily)  # constant marginal
    assert not np.array_equal(a.lead_days, b.lead_days)  # non-degenerate lead QF


# --------------------------------------------------------------------------- 3. exact dependence


@given(st_seed, st.sampled_from(["mc", "lhs", "sobol"]))
@settings(max_examples=15, deadline=None)
def test_rho_lead_one_identical_supplier_leads(seed, sampler):
    scn = gen(["a", "b", "c"], ["S0", "S0", "S1"], [const_qf(4)] * 3, seed=seed, sampler=sampler, rho_lead=1.0, n=16)
    np.testing.assert_array_equal(scn.lead_days[:, 0], scn.lead_days[:, 1])
    assert not np.array_equal(scn.lead_days[:, 0], scn.lead_days[:, 2])


@given(st_seed, st.booleans())
@settings(max_examples=15, deadline=None)
def test_antithetic_mirror_symmetric_qf(seed, integer_demand):
    """All streams negate in the second half -> u' = 1-u -> Q(u)+Q(1-u) = 2*mu exactly."""
    R, mu = 64, 6.0
    scn = gen(
        ["a", "b"],
        ["S0", "S0"],
        [symmetric_qf(mu, 4.0)] * 2,
        horizon=20,
        review=7,
        n=R,
        seed=seed,
        sampler="mc",
        antithetic=True,
        integer_demand=integer_demand,
        leads={"S0": symmetric_qf(mu, 4.0), "S1": symmetric_qf(mu, 4.0)},
    )
    pair = scn.daily[: R // 2] + scn.daily[R // 2 :]
    if integer_demand:
        np.testing.assert_array_equal(pair, np.full_like(pair, 2 * mu))
        np.testing.assert_array_equal(
            scn.lead_days[: R // 2] + scn.lead_days[R // 2 :], np.full((R // 2, 2), int(2 * mu), dtype=np.int32)
        )
    else:
        np.testing.assert_allclose(pair, 2 * mu, atol=2e-3)


def test_cyclic_weekday_qfs_exact():
    scn = gen(["a"], ["S0"], [(const_qf(5.0), const_qf(9.0))], horizon=10, review=3, n=8)
    np.testing.assert_array_equal(scn.daily[:, 0, 0::2], 5.0)
    np.testing.assert_array_equal(scn.daily[:, 0, 1::2], 9.0)


@given(st_seed)
@settings(max_examples=10, deadline=None)
def test_lead_clipping_fraction(seed):
    hi = gen(
        ["a"],
        ["S0"],
        [const_qf(1)],
        horizon=12,
        review=3,
        n=8,
        seed=seed,
        leads={"S0": const_qf(1000.0), "S1": const_qf(1000.0)},
    )
    assert (hi.lead_days == 9).all() and hi.meta["lead_clipped_frac"] == 1.0
    lo = gen(
        ["a"], ["S0"], [const_qf(1)], horizon=12, review=3, n=8, seed=seed, leads={"S0": const_qf(0.0), "S1": const_qf(0.0)}
    )
    assert (lo.lead_days == 1).all() and lo.meta["lead_clipped_frac"] == 1.0
    ok = gen(["a"], ["S0"], [const_qf(1)], horizon=12, review=3, n=8, seed=seed)
    assert ok.meta["lead_clipped_frac"] == 0.0


# --------------------------------------------------------------------------- 4. statistical dependence


@pytest.mark.slow
@given(st_seed, st.floats(0.0, 0.35), st.floats(0.0, 0.35))
@settings(max_examples=6, deadline=None)
def test_copula_correlations_via_exact_inverse(seed, g, k):
    assume(g + k < 0.8)
    q = inc_qf([3, 4, 5, 6])
    scn = gen(
        ["a", "b"],
        ["S0", "S1"],
        [q, q],
        horizon=12,
        review=3,
        n=4096,
        seed=seed,
        sampler="mc",
        rho_global=g,
        rho_sku=k,
        integer_demand=False,
    )
    za = recover_normals(scn.daily[:, 0, :], q)
    zb = recover_normals(scn.daily[:, 1, :], q)
    within = np.corrcoef(za[:, 0], za[:, 1])[0, 1]
    far = np.corrcoef(za[:, 0], za[:, -1])[0, 1]
    across = np.corrcoef(za[:, 0], zb[:, 0])[0, 1]
    assert abs(within - (g + k)) < 0.07
    assert abs(far - (g + k)) < 0.07
    assert abs(across - g) < 0.07


@pytest.mark.slow
def test_zero_rho_is_uncorrelated():
    q = inc_qf([3, 4, 5, 6])
    scn = gen(
        ["a", "b"],
        ["S0", "S1"],
        [q, q],
        horizon=12,
        review=3,
        n=4096,
        seed=11,
        sampler="mc",
        rho_global=0.0,
        rho_sku=0.0,
        integer_demand=False,
    )
    za = recover_normals(scn.daily[:, 0, :], q)
    zb = recover_normals(scn.daily[:, 1, :], q)
    assert abs(np.corrcoef(za[:, 0], za[:, 1])[0, 1]) < 0.07
    assert abs(np.corrcoef(za[:, 0], zb[:, 0])[0, 1]) < 0.07


@pytest.mark.slow
@given(st_seed)
@settings(max_examples=6, deadline=None)
def test_supplier_lead_shock_shared(seed):
    lq = inc_qf([2, 2, 2], base=2.0)  # support ~[2, 10], no clipping
    scn = gen(
        ["a", "b", "c"],
        ["S0", "S0", "S1"],
        [const_qf(4)] * 3,
        horizon=24,
        review=7,
        n=4096,
        seed=seed,
        sampler="mc",
        rho_lead=0.8,
        leads={"S0": lq, "S1": lq},
    )
    same = spearmanr(scn.lead_days[:, 0], scn.lead_days[:, 1]).statistic
    diff = spearmanr(scn.lead_days[:, 0], scn.lead_days[:, 2]).statistic
    assert same > 0.5  # theory ~0.79 before rounding
    assert abs(diff) < 0.12


@pytest.mark.slow
@given(st_seed, st_increments)
@settings(max_examples=6, deadline=None)
def test_marginal_ks_and_lead_mean(seed, increments):
    q = inc_qf(increments)
    lq = inc_qf([2, 2, 2], base=2.0)
    scn = gen(
        ["a"],
        ["S0"],
        [q],
        horizon=24,
        review=7,
        n=4096,
        seed=seed,
        sampler="mc",
        integer_demand=False,
        leads={"S0": lq, "S1": lq},
    )
    assert ks_stat(scn.daily[:, 0, 0], q) < 0.05  # fixed-day column is iid across r
    assert ks_stat(scn.daily[:, 0, 5], q) < 0.05
    L = scn.lead_days[:, 0].astype(float)
    assert abs(L.mean() - lq.mean()) < 0.6 + 4.0 * L.std() / np.sqrt(len(L))


# --------------------------------------------------------------------------- 5. protection_demand


@st.composite
def small_scn(draw):
    R, N, H = draw(st.integers(1, 6)), draw(st.integers(1, 3)), draw(st.integers(3, 12))
    review = draw(st.integers(0, 3))
    daily = np.array(
        draw(
            st.lists(
                st.lists(st.lists(st.integers(0, 9), min_size=H, max_size=H), min_size=N, max_size=N), min_size=R, max_size=R
            )
        ),
        dtype=np.float32,
    )
    lead = np.array(
        draw(st.lists(st.lists(st.integers(0, H - review), min_size=N, max_size=N), min_size=R, max_size=R)), dtype=np.int32
    )
    keys = tuple(f"k{i}" for i in range(N))
    return ScenarioSet(keys, daily, lead, np.full(R, 1.0 / R)), review


@given(small_scn())
@settings(max_examples=60, deadline=None)
def test_protection_demand_matches_brute_force(arg):
    scn, review = arg
    pd = sc.protection_demand(scn, review)
    assert pd.shape == (scn.n_scenarios, scn.n_skus) and pd.dtype == np.float64
    np.testing.assert_array_equal(pd, oracle_pd(scn, review))
    assert (pd >= 0).all()
    assert (pd <= scn.daily.sum(axis=2)).all()


@given(small_scn())
@settings(max_examples=40, deadline=None)
def test_protection_demand_monotone_in_lead_and_review(arg):
    scn, review = arg
    pd = sc.protection_demand(scn, review)
    lead2 = np.minimum(scn.lead_days + 1, scn.horizon - review)
    more_lead = ScenarioSet(scn.keys, scn.daily, lead2.astype(np.int32), scn.weights)
    assert (sc.protection_demand(more_lead, review) >= pd).all()
    if review + 1 <= scn.horizon - int(scn.lead_days.max()):
        assert (sc.protection_demand(scn, review + 1) >= pd).all()


@given(small_scn())
@settings(max_examples=25, deadline=None)
def test_protection_demand_horizon_guard(arg):
    scn, _ = arg
    bad = ScenarioSet(scn.keys, scn.daily, np.full_like(scn.lead_days, scn.horizon), scn.weights)
    with pytest.raises(ValueError, match="horizon too short"):
        sc.protection_demand(bad, 1)
    # boundary idx == H is legal and equals the full-horizon sum
    edge = ScenarioSet(scn.keys, scn.daily, np.full_like(scn.lead_days, scn.horizon - 1), scn.weights)
    np.testing.assert_array_equal(sc.protection_demand(edge, 1), scn.daily.sum(axis=2, dtype=np.float64))


@given(gen_params(n_max=12))
@settings(max_examples=20, deadline=None)
def test_protection_demand_on_generated_matches_oracle(p):
    scn = call(p)
    pd = sc.protection_demand(scn, p["review"])
    np.testing.assert_array_equal(pd, oracle_pd(scn, p["review"]))
    if p["integer_demand"]:
        np.testing.assert_array_equal(pd, np.rint(pd))


# --------------------------------------------------------------------------- 6. reduce_scenarios


def base_scn(seed=0, R=16):
    return gen(
        ["a", "b"],
        ["S0", "S0"],
        [inc_qf([2, 3, 4]), inc_qf([1, 2, 3])],
        horizon=12,
        review=3,
        n=R,
        seed=seed,
        sampler="mc",
        integer_demand=False,
    )


@given(st_seed, st.integers(1, 6))
@settings(max_examples=30, deadline=None)
def test_reduction_contract_and_mass(seed, k):
    base = base_scn(seed)
    red = sc.reduce_scenarios(base, k, review_days=3)
    sel = red.meta["selected_idx"]
    assert red.n_scenarios == k and red.keys == base.keys and red.seed == base.seed
    assert list(sel) == sorted(set(sel)) and len(sel) == k
    np.testing.assert_allclose(red.weights.sum(), 1.0)
    assert (red.weights >= 0).all()
    for j, s in enumerate(sel):  # keeps REAL scenarios
        np.testing.assert_array_equal(red.daily[j], base.daily[s])
        np.testing.assert_array_equal(red.lead_days[j], base.lead_days[s])
        assert red.weights[j] >= base.weights[s] - 1e-12  # keeps its own mass
    np.testing.assert_allclose(red.weights * base.n_scenarios, np.rint(red.weights * base.n_scenarios))  # uniform -> counts/R
    np.testing.assert_array_equal(sc.protection_demand(red, 3), sc.protection_demand(base, 3)[list(sel)])
    assert red.meta["reduced_from"] == base.n_scenarios
    assert red.meta["kantorovich_distance"] >= 0.0


@given(st_seed)
@settings(max_examples=15, deadline=None)
def test_reduction_deterministic_and_chunk_invariant(seed):
    base = base_scn(seed)
    a = sc.reduce_scenarios(base, 5, 3)
    b = sc.reduce_scenarios(base, 5, 3)
    c = sc.reduce_scenarios(base, 5, 3, chunk=3)
    assert a.fingerprint() == b.fingerprint() == c.fingerprint()


@given(st_seed)
@settings(max_examples=15, deadline=None)
def test_greedy_nesting_and_kantorovich_monotone(seed):
    base = base_scn(seed)
    prev_set, prev_dist = set(), np.inf
    for k in range(1, 6):
        red = sc.reduce_scenarios(base, k, 3)
        sel = set(red.meta["selected_idx"])
        assert prev_set <= sel  # greedy selections are nested
        assert red.meta["kantorovich_distance"] <= prev_dist + 1e-9
        prev_set, prev_dist = sel, red.meta["kantorovich_distance"]


@given(st_seed)
@settings(max_examples=15, deadline=None)
def test_reduction_k1_independent_oracle(seed):
    base = base_scn(seed)
    dem = sc.protection_demand(base, 3)
    lead = base.lead_days.astype(float)

    def z(x):
        sd = x.std(axis=0)
        return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)

    D = cdist(np.hstack([z(dem), 0.5 * z(lead)]), np.hstack([z(dem), 0.5 * z(lead)]))
    expect = int(np.argmin(base.weights @ D))
    red = sc.reduce_scenarios(base, 1, 3)
    assert red.meta["selected_idx"] == (expect,)
    np.testing.assert_allclose(red.weights, [1.0])
    np.testing.assert_allclose(red.meta["kantorovich_distance"], base.weights @ D[:, expect], atol=1e-5)


@given(st_seed)
@settings(max_examples=15, deadline=None)
def test_reduction_identity_and_invalid_k(seed):
    base = base_scn(seed)
    assert sc.reduce_scenarios(base, base.n_scenarios, 3) is base
    assert sc.reduce_scenarios(base, base.n_scenarios + 5, 3) is base
    with pytest.raises(ValueError):
        sc.reduce_scenarios(base, 0, 3)


@given(st_seed)
@settings(max_examples=10, deadline=None)
def test_reduction_ignores_demand_beyond_protection_window(seed):
    base = base_scn(seed)  # lead+review <= 12, idx small
    tail = base.daily.copy()
    idx_max = int((base.lead_days + 3).max())
    tail[:, :, idx_max:] += 7.0
    other = ScenarioSet(base.keys, tail, base.lead_days, base.weights)
    a = sc.reduce_scenarios(base, 5, 3)
    b = sc.reduce_scenarios(other, 5, 3)
    assert a.meta["selected_idx"] == b.meta["selected_idx"]
    np.testing.assert_array_equal(a.weights, b.weights)


@given(st_seed)
@settings(max_examples=10, deadline=None)
def test_constant_lead_makes_lead_weight_irrelevant(seed):
    base = gen(
        ["a", "b"],
        ["S0", "S0"],
        [inc_qf([2, 3, 4])] * 2,
        horizon=12,
        review=3,
        n=16,
        seed=seed,
        integer_demand=False,
        leads={"S0": const_qf(2.0), "S1": const_qf(2.0)},
    )
    a = sc.reduce_scenarios(base, 5, 3, lead_weight=0.0)
    b = sc.reduce_scenarios(base, 5, 3, lead_weight=2.0)
    assert a.fingerprint() == b.fingerprint()


# --------------------------------------------------------------------------- 7. validation errors


@given(gen_params())
@settings(max_examples=20, deadline=None)
def test_invalid_inputs_raise(p):
    with pytest.raises(ValueError):
        call(p, rho_global=-0.1)
    with pytest.raises(ValueError):
        call(p, rho_sku=-0.1)
    with pytest.raises(ValueError):
        call(p, rho_global=0.7, rho_sku=0.4)
    with pytest.raises(ValueError):
        call(p, rho_lead=1.5)
    with pytest.raises(ValueError):
        call(p, horizon=p["review"] + p["min_lead"])  # boundary: must be strictly greater
    with pytest.raises(ValueError):
        gen(p["keys"], p["suppliers"], p["qfs"][:-1] or [], horizon=p["horizon"], n=p["n"])
    with pytest.raises(ValueError):
        gen(p["keys"], ["NOPE"] * len(p["keys"]), p["qfs"], horizon=p["horizon"], n=p["n"])
    with pytest.raises(ValueError):
        call(p, sampler="bogus")
    with pytest.raises(ValueError):
        call(p, antithetic=True, sampler="sobol")
    with pytest.raises(ValueError):
        call(p, antithetic=True, sampler="mc", n=7)


def test_invalid_scenario_dimensions_fail_before_sampling():
    """Invalid numerical dimensions must fail before RNG or array allocation."""
    with pytest.raises(ValueError, match="n_scenarios must be a positive integer"):
        gen(["a"], ["S0"], [inc_qf([1, 2, 3])], n=0)
    with pytest.raises(ValueError, match="n_scenarios must be a positive integer"):
        gen(["a"], ["S0"], [inc_qf([1, 2, 3])], n=-1)
    with pytest.raises(ValueError, match="at least one SKU is required"):
        gen([], [], [], n=4)
    with pytest.raises(ValueError, match="horizon must be positive"):
        gen(["a"], ["S0"], [inc_qf([1, 2, 3])], n=4, horizon=0)
    with pytest.raises(ValueError, match="review_days and min_lead_days"):
        gen(["a"], ["S0"], [inc_qf([1, 2, 3])], n=4, review=-1)


# --------------------------------------------------------------------------- 8. sampler internals


@given(st_seed)
@settings(max_examples=15, deadline=None)
def test_lhs_stratification(seed):
    n = 17
    u = sc._uniform_block("lhs", n, 5, np.random.default_rng(seed))
    assert u.shape == (n, 5) and ((u > 0) & (u < 1)).all()
    for j in range(5):
        np.testing.assert_array_equal(np.sort(np.floor(u[:, j] * n).astype(int)), np.arange(n))  # exactly one draw per stratum


@given(st_seed, st.integers(2, 6))
@settings(max_examples=15, deadline=None)
def test_sobol_dyadic_balance(seed, m):
    n = 1 << m
    u = sc._uniform_block("sobol", n, 4, np.random.default_rng(seed))
    assert u.shape == (n, 4) and ((u > 0) & (u < 1)).all()
    for k in range(1, min(m, 4) + 1):  # net property survives row permutation
        counts = np.floor(u * (1 << k)).astype(int)
        for j in range(4):
            np.testing.assert_array_equal(np.bincount(counts[:, j], minlength=1 << k), np.full(1 << k, n >> k))


@given(st_seed, st.text(alphabet="abcdefghij", min_size=1, max_size=8))
@settings(max_examples=15, deadline=None)
def test_stream_keying(seed, tag):
    a = sc._stream(seed, tag).random(8)
    b = sc._stream(seed, tag).random(8)
    c = sc._stream(seed, tag + "x").random(8)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_unknown_sampler_rejected():
    with pytest.raises(ValueError, match="unknown sampler"):
        sc._uniform_block("nope", 8, 2, np.random.default_rng(0))
