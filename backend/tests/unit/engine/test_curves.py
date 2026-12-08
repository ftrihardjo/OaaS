"""Property tests for src/engine/curves.py.

Concavity is an invariant the type guarantees (ValueCurve.__post_init__ rejects increasing p_sell and
non-positive gain); these tests check that the guarantee really carries through to every derived array.
"""
import math
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from src.engine.contracts import SkuEconomics
from src.engine.curves import (
    ValueCurve,
    build_value_curve,
    candidate_cap,
    candidate_quantities,
    critical_ratio,
    order_up_to_level,
    service_level,  # <-- add this
    value_curve_from_phi,
    value_curve_from_qf,
)
from src.engine.synth import lognormal_qf

finite = dict(allow_nan=False, allow_infinity=False)
decreasing_probs = (st.lists(st.floats(0.0, 1.0, **finite), min_size=1, max_size=200)
                    .map(lambda xs: sorted(xs, reverse=True)))


def is_non_increasing(val: np.ndarray) -> bool:        # test oracle lives here, not in curves.py
    return bool(np.all(np.diff(val) <= 0.0))

def is_concave(val: np.ndarray, tol: float) -> bool:
    return bool(np.all(np.diff(val,2) <= tol))

@given(decreasing_probs, st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite), st.floats(0.0, 1e4, **finite))
def test_curve_is_concave_and_non_increasing_everywhere(p_sell, gain, base, unit_cost):
    vc = ValueCurve(p_sell=p_sell, gain=gain, base=base, unit_cost=unit_cost)      # lists are accepted
    q = np.arange(len(p_sell) + 1)
    # round-off in cumulative sums scales with the magnitude of the sums, so cum-based checks need a tolerance
    tol = 1e-9 * (1.0 + np.abs(vc.gross_cum).max() + np.abs(vc.net_cum).max())
    assert is_non_increasing(vc.gross_marginal)     # monotone float ops: exactly non-increasing
    assert is_non_increasing(vc.net_marginal)
    assert is_concave(vc.gross_cum,tol)             # gross Phi concave (second difference <= 0)
    assert is_concave(vc.net_cum,tol)               # net V concave
    assert np.allclose(vc.net_cum, vc.gross_cum - unit_cost * q, atol=tol)           # V = Phi - c*q
    assert vc.net_cum[0] == 0.0 and vc.gross_cum[0] == 0.0
    assert vc.profitable_cap() == int(np.count_nonzero(vc.net_marginal > 0))


@given(decreasing_probs, st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite), st.floats(0.0, 1e4, **finite))
def test_argmax_is_first_maximum_and_matches_profitable_cap(p_sell, gain, base, unit_cost):
    vc = ValueCurve(p_sell, gain, base, unit_cost)
    q = vc.argmax_q()
    assert vc.net_cum[q] >= vc.net_cum.max() - 1e-9 * (1 + np.abs(vc.net_cum).max())
    assert q <= vc.profitable_cap() + int(np.sum(np.isclose(vc.net_marginal, 0.0)))  # zero-gain units may follow


# ------------------------------------------------------------------ invalid-input strategies
# One strategy per precondition ValueCurve.__post_init__ enforces:
#   0: p_sell not 1-D
#   1: p_sell contains a non-finite value
#   2: p_sell contains a value outside [0, 1]
#   3: p_sell is not non-increasing
#   4: gain not finite or not strictly positive
#   5: base or unit_cost not finite
_finite = {"allow_nan": False, "allow_infinity": False}
_prob = st.floats(min_value=0.0, max_value=1.0, **_finite)
_non_finite = st.sampled_from([float("nan"), float("inf"), float("-inf")])
_bad_gain = st.one_of(st.floats(max_value=0.0, **_finite), _non_finite)


@st.composite
def _valid_p_sell(draw):
    """A non-increasing list of probabilities in [0, 1] (the only accepted shape)."""
    n = draw(st.integers(min_value=2, max_value=8))
    return sorted(draw(st.lists(_prob, min_size=n, max_size=n)), reverse=True)


@st.composite
def _increasing_p_sell(draw):
    """Probabilities in [0, 1] with at least one strict increase."""
    a = draw(st.floats(min_value=0.0, max_value=1.0 - 1e-9, **_finite))
    b = draw(st.floats(min_value=a + 1e-9, max_value=1.0, **_finite))
    return [a, b]


@st.composite
def _out_of_range_p_sell(draw):
    """Valid list with one element moved outside [0, 1] (finite)."""
    p = draw(_valid_p_sell())
    p[draw(st.integers(min_value=0, max_value=len(p) - 1))] = draw(st.one_of(
        st.floats(min_value=1.0 + 1e-6, max_value=1e6, **_finite),
        st.floats(min_value=-1e6, max_value=-1e-6, **_finite),
    ))
    return p


@st.composite
def _non_finite_p_sell(draw):
    """Valid list with one element replaced by NaN or ±inf."""
    p = draw(_valid_p_sell())
    p[draw(st.integers(min_value=0, max_value=len(p) - 1))] = draw(_non_finite)
    return p


@st.composite
def _higher_dim_p_sell(draw):
    """A 2-D list; np.array(..., dtype=float) then has ndim=2."""
    m = draw(st.integers(min_value=2, max_value=3))
    n = draw(st.integers(min_value=2, max_value=5))
    return draw(st.lists(st.lists(_prob, min_size=n, max_size=n),
                         min_size=m, max_size=m))


@st.composite
def _invalid_value_curve_args(draw):
    """Pick exactly one precondition to violate; the other three args stay valid.

    Keeping the other args valid ensures the ValueError is caused by the
    precondition we intended, not by a side effect. It also means a
    regression that removes a check will surface as "this mode stopped
    raising" — the shrinker will hand you the minimal input that
    previously triggered it.
    """
    mode = draw(st.integers(min_value=0, max_value=5))
    if mode == 0:
        return draw(_higher_dim_p_sell()), 1.0, 0.0, 0.0
    if mode == 1:
        return draw(_non_finite_p_sell()), 1.0, 0.0, 0.0
    if mode == 2:
        return draw(_out_of_range_p_sell()), 1.0, 0.0, 0.0
    if mode == 3:
        return draw(_increasing_p_sell()), 1.0, 0.0, 0.0
    if mode == 4:
        return draw(_valid_p_sell()), draw(_bad_gain), 0.0, 0.0
    # mode 5: base or unit_cost not finite
    bad = draw(_non_finite)
    if draw(st.booleans()):
        return draw(_valid_p_sell()), 1.0, bad, 0.0
    return draw(_valid_p_sell()), 1.0, 0.0, bad


@given(_invalid_value_curve_args())
def test_invalid_inputs_are_rejected(args):
    p_sell, gain, base, unit_cost = args
    with pytest.raises(ValueError):
        ValueCurve(p_sell, gain, base, unit_cost)


# ---------------------------------------------------------------- strategies
@st.composite
def _noisy_probabilities(draw):
    """A non-increasing list of probabilities in [0, 1] with sub-1e-9 noise.

    The base is sorted descending (so the sequence is monotone *before* noise),
    then each element gets a perturbation of at most 5e-10 — half the 1e-9
    tolerance that build_value_curve allows, so float rounding in the addition
    cannot push any adjacent diff past the threshold. `np.minimum.accumulate`
    in build_value_curve is what makes the result exactly non-increasing; the
    noise is precisely the disturbance it must zero out.
    """
    base = sorted(
        draw(st.lists(st.floats(0.0, 1.0, **finite), min_size=2, max_size=10)),
        reverse=True,
    )
    noise = draw(st.lists(st.floats(0.0, 5e-10, **finite),
                          min_size=len(base), max_size=len(base)))
    return [a + b for a, b in zip(base, noise)]


@st.composite
def _sorted_probabilities_with_strict_increase(draw):
    """Sorted list of probabilities with at least one gap strictly above 1e-9.

    This is the only input the *invalid* branch can consume: `build_value_curve`
    raises iff `np.any(np.diff(ps) > 1e-9)`. Sorting a singleton or a list of
    identical values silently produces no diff, so we force one.
    """
    a = draw(st.floats(0.0, 1.0 - 1e-3, **finite))
    b = draw(st.floats(a + 1e-3, 1.0, **finite))
    extras = draw(st.lists(st.floats(0.0, 1.0, **finite),
                           min_size=0, max_size=5))
    return sorted([a, b, *extras])


@st.composite
def valid_cases_for_test_build_value_curve_tolerates_float_noise_but_not_real_increases(draw):
    noisy = draw(_noisy_probabilities())
    price = draw(st.floats(0.001, 1000, **finite))
    unit_cost = draw(st.floats(0.0, 1000, **finite))
    p = draw(_sorted_probabilities_with_strict_increase())
    return noisy, price, unit_cost, p


# ---------------------------------------------------------------- test
@given(valid_cases_for_test_build_value_curve_tolerates_float_noise_but_not_real_increases())
def test_build_value_curve_tolerates_float_noise_but_not_real_increases(val):
    """A monotone p_sell perturbed by ≤ 5e-10 of float noise is accepted and
    sanitised by np.minimum.accumulate; any genuine increase above the 1e-9
    tolerance is rejected by the validation branch. Both claims exercise the
    same two lines in build_value_curve, so a regression in either branch is
    pinpointed by which half of the test breaks.
    """
    noisy, price, unit_cost, p = val
    econ = SkuEconomics(price, unit_cost)

    assert is_non_increasing(build_value_curve(noisy, econ).net_marginal)

    with pytest.raises(ValueError):
        build_value_curve(p, econ)


def _case(rng):
    cost = rng.uniform(1, 50); price = cost * rng.uniform(1.2, 2.5)
    econ = SkuEconomics(price, cost, leftover_value=cost * rng.uniform(0, 1), holding_cost=cost * rng.uniform(0, .05),
                        lost_sale_penalty=price * rng.uniform(0, .2), disposal_cost=cost * rng.uniform(0, .1),
                        inventory_position=float(rng.integers(0, 60)))
    return econ, lognormal_qf(rng.uniform(20, 200), rng.uniform(5, 60))


@st.composite
def valid_cases_for_test_argmax_equals_closed_form_order_up_to_level(draw):
    rng = np.random.default_rng(
        draw(
            st.integers(
                min_value=0,
                max_value=2 ** 32 - 1,
            )
        )
    )

    econ, qf = _case(rng)

    lam = draw(st.floats(min_value=0.0,**finite))

    kmax = draw(st.integers(800,1000))

    assume(0 < critical_ratio(econ, lam) < 1)

    return econ, qf, lam, kmax

@given(valid_cases_for_test_argmax_equals_closed_form_order_up_to_level())
def test_argmax_equals_closed_form_order_up_to_level(val):
    econ, qf, lam, kmax = val
    vc = value_curve_from_qf(qf, econ, kmax, cash_price=lam)
    assert is_non_increasing(vc.gross_marginal)
    assert is_non_increasing(vc.net_marginal)
    tol = 1e-9 * (1.0 + np.abs(vc.gross_cum).max() + np.abs(vc.net_cum).max())
    assert is_concave(vc.gross_cum, tol)
    assert is_concave(vc.net_cum, tol)
    assert vc.argmax_q() == max(0, order_up_to_level(qf, econ, lam) - int(econ.inventory_position))


'''def test_perishable_variant_matches_closed_form_when_expiry_does_not_bind():
    rng = np.random.default_rng(5); used = 0
    for _ in range(200):
        econ, qf = _case(rng)
        econ = SkuEconomics(econ.price, econ.unit_cost, econ.leftover_value, econ.holding_cost,
                            econ.lost_sale_penalty, econ.disposal_cost, 0.0)
        if not 0 < critical_ratio(econ, 0.0, perishable=True) < 1:
            continue
        vc = value_curve_from_phi(qf.sf_ge(np.arange(1, 801)), econ)
        assert vc.argmax_q() == order_up_to_level(qf, econ, 0.0, perishable=True)
        used += 1
    assert used > 100'''


@st.composite
def valid_cases_for_test_perishable_variant_matches_closed_form_when_expiry_does_not_bind(draw):
    rng = np.random.default_rng(
        draw(
            st.integers(
                min_value=0,
                max_value=2 ** 32 - 1,
            )
        )
    )
    econ, qf = _case(rng)
    econ = SkuEconomics(econ.price, econ.unit_cost, econ.leftover_value, econ.holding_cost,
                        econ.lost_sale_penalty, econ.disposal_cost, econ.inventory_position)
    assume(0 < critical_ratio(econ, perishable=True) < 1)
    end = draw(st.integers(1001,2000))
    return qf, econ, end


@given(valid_cases_for_test_perishable_variant_matches_closed_form_when_expiry_does_not_bind())
def test_perishable_variant_matches_closed_form_when_expiry_does_not_bind(val):
    qf, econ, end = val
    vc = value_curve_from_phi(qf.sf_ge(np.arange(1, end)), econ)
    assert vc.argmax_q() == order_up_to_level(qf, econ, perishable=True)


@st.composite
def valid_cases_for_test_cash_price_lowers_the_order_up_to_level(draw):
    """With u = h = e = 0, CR = (p - c) / (p - g), so 0 < CR < 1  iff  g < c < p.
    Build that ordering from two positive gaps rather than drawing p, c, g
    independently and filtering (which rejects nearly every example)."""
    leftover_value = draw(st.floats(0.0, 900.0, **finite))
    unit_cost = leftover_value + draw(st.floats(1e-3, 1000.0, **finite))   # c > g  =>  CR < 1
    price = unit_cost + draw(st.floats(1e-3, 1000.0, **finite))            # p > c  =>  CR > 0
    mean = draw(st.floats(100.0, 1000.0, **finite))
    sd = draw(st.floats(1.0, 30.0, **finite))
    lam = draw(st.lists(st.floats(0.0, 10.0, **finite),
                        min_size=5, max_size=10, unique=True))
    econ = SkuEconomics(price, unit_cost, leftover_value)
    assert 0.0 < critical_ratio(econ) < 1.0    # invariant of the construction, never a filter
    return econ, mean, sd, lam


@given(valid_cases_for_test_cash_price_lowers_the_order_up_to_level())
def test_cash_price_lowers_the_order_up_to_level(val):
    econ, mean, sd, lam = val
    qf = lognormal_qf(mean, sd)
    lam = np.sort(np.asarray(lam, dtype=float))

    # layer 1: the cash-priced critical ratio falls as cash gets dearer  (§12.6 CR_cash)
    crs = np.vectorize(critical_ratio)(econ,lam)
    assert is_non_increasing(crs)

    # layer 2: and so does the level it maps to through the quantile function
    s = np.vectorize(order_up_to_level)(qf,econ,lam)
    assert is_non_increasing(s)


# ------------------------------------------------------------------ strategies
# `finite` and `price_above_leftover` are the ones already used by
# test_cash_price_lowers_the_order_up_to_level; reuse them unchanged.
@st.composite
def price_above_leftover(draw):
    leftover_value = draw(st.floats(0, 900, **finite))
    gap = draw(st.floats(1e-3, 1000, **finite))
    price = leftover_value + gap
    return price, leftover_value

# ------------------------------------------------------------------ candidate_cap
@given(
    price_and_leftover_value=price_above_leftover(),
    unit_cost=st.floats(0, 1000, **finite),
    inventory_position=st.floats(0, 200, **finite),
    mean=st.floats(0.001, 100, **finite),
    sd=st.floats(0.001, 30, **finite),
    moq=st.integers(0, 1000),
    case_pack=st.integers(1, 50),
    cash_cap=st.floats(0, 10_000, **finite),
)
def test_candidate_cap_invariants(
        price_and_leftover_value, unit_cost, inventory_position,
        mean, sd, moq, case_pack, cash_cap,
):
    """candidate_cap always returns a whole-case-pack quantity, never below
    MOQ, and never above ceil(max(MOQ, floor(cash_cap / unit_cost)) / case_pack) * case_pack
    whenever that ratio is representable as a finite double."""
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, unit_cost, leftover_value,
                        inventory_position=inventory_position)
    qf = lognormal_qf(mean, sd)

    k = candidate_cap(econ, qf, moq=moq, case_pack=case_pack, cash_cap=cash_cap)

    assert k % case_pack == 0                 # (1) whole case packs
    assert k >= moq                           # (2) MOQ is a floor (kept even above S*)
    assert k >= 0                             # (3) non-negative

    # (4) cash-cap upper bound. Skip when unit_cost == 0 (the guard inside
    # candidate_cap disables the cap), or when cash_cap / unit_cost overflows
    # (i.e. cash cannot bind; any finite upper bound would be vacuous). All
    # arithmetic stays in Python ints after the floor so the ceil cannot
    # overflow either.
    if unit_cost > 0:
        ratio = cash_cap / unit_cost
        if math.isfinite(ratio):
            upper_k = max(int(moq), math.floor(ratio))
            assert k <= math.ceil(upper_k / case_pack) * case_pack


@given(
    price_and_leftover_value=price_above_leftover(),
    unit_cost=st.floats(0, 1000, **finite),
    mean=st.floats(0.001, 100, **finite),
    sd=st.floats(0.001, 30, **finite),
    moq_lo=st.integers(0, 500),
    moq_hi=st.integers(0, 500),
    case_pack=st.integers(1, 20),
    cash_cap_lo=st.floats(0, 5_000, **finite),
    cash_cap_hi=st.floats(0, 5_000, **finite),
)
def test_candidate_cap_monotone_in_moq_and_cash(
        price_and_leftover_value, unit_cost, mean, sd,
        moq_lo, moq_hi, case_pack, cash_cap_lo, cash_cap_hi,
):
    """Candidate cap is non-decreasing in MOQ and non-decreasing in cash_cap
    (raising either can only widen the feasible region; floor and ceil preserve
    the direction)."""
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, unit_cost, leftover_value)
    qf = lognormal_qf(mean, sd)

    moq_lo, moq_hi = sorted((moq_lo, moq_hi))
    cash_cap_lo, cash_cap_hi = sorted((cash_cap_lo, cash_cap_hi))

    k_lo = candidate_cap(econ, qf, moq=moq_lo, case_pack=case_pack, cash_cap=cash_cap_hi)
    k_hi = candidate_cap(econ, qf, moq=moq_hi, case_pack=case_pack, cash_cap=cash_cap_hi)
    assert k_lo <= k_hi                                    # monotone in MOQ

    k_lo = candidate_cap(econ, qf, moq=moq_lo, case_pack=case_pack, cash_cap=cash_cap_lo)
    k_hi = candidate_cap(econ, qf, moq=moq_lo, case_pack=case_pack, cash_cap=cash_cap_hi)
    assert k_lo <= k_hi                                    # monotone in cash_cap


# ------------------------------------------------------------------ candidate_quantities
@given(
    cap=st.integers(0, 2_000),
    moq=st.integers(0, 1_000),
    case_pack=st.integers(1, 50),
    max_points=st.integers(2, 20),
    must_include=st.lists(st.integers(0, 2_000), max_size=5),
)
def test_candidate_quantities_invariants(cap, moq, case_pack, max_points, must_include):
    """The breakpoint list is strictly increasing, starts at 0, contains only
    whole case packs in [max(MOQ, one pack), cap], always anchors the extremes
    lo and hi, and collapses to [0] when no case pack fits. When there is room
    under max_points, every pack in [lo, hi] is present. Any case-pack multiple
    in must_include that lands in [lo, hi] is included."""
    qs = candidate_quantities(cap, moq, case_pack,
                              max_points=max_points, must_include=must_include)

    assert qs[0] == 0                                      # (1)
    assert qs == sorted(set(qs))                           # (2) strictly increasing

    lo = max(1, int(np.ceil(moq / case_pack)))
    hi = int(cap // case_pack)

    if hi < lo:                                            # (3) no pack fits
        assert qs == [0]
        return

    non_zero = qs[1:]
    assert all(q % case_pack == 0 for q in non_zero)       # (4a) whole packs
    assert all(q >= moq for q in non_zero)                 # (4b) >= MOQ
    assert all(lo * case_pack <= q <= hi * case_pack for q in non_zero)   # (4c) in range

    assert qs[1] == lo * case_pack                         # (5a) first pack
    assert qs[-1] == hi * case_pack                        # (5b) last pack

    if hi - lo + 1 <= max_points - 1:                      # (6) not budgeted down
        assert qs == [0] + [p * case_pack for p in range(lo, hi + 1)]

    for q in must_include:                                 # (7) must_include coverage
        if q % case_pack == 0 and lo <= q // case_pack <= hi:
            assert q in qs, f"must_include={q} missing from {qs}"


@st.composite
def _degenerate_economics(draw):
    """g >= p + u + e + h  =>  gain <= 0 in BOTH variants: a leftover unit is worth
    more than a sale, so the critical fractile has a non-positive denominator."""
    p = draw(st.floats(0.01, 100, **finite))
    c = draw(st.floats(0.0, 100, **finite))
    u = draw(st.floats(0.0, 10, **finite))
    h = draw(st.floats(0.0, 10, **finite))
    e = draw(st.floats(0.0, 10, **finite))
    g = p + u + h + e + draw(st.floats(0.0, 100, **finite))
    return SkuEconomics(p, c, g, h, u, e, 0.0)


@given(st.floats(0.5, 1e6, **finite), st.floats(0.0, 1e6, **finite))
def test_salvage_above_price_is_refused_despite_rounding(p, h):
    """g = p + h is the degenerate arbitrage boundary; fl(p+h) rounds, so G can land at +1e-16."""
    econ = SkuEconomics(price=p, unit_cost=0.0, leftover_value=p + h, holding_cost=h)
    with pytest.raises(ValueError, match="sell gain"):
        critical_ratio(econ)


@st.composite
def _perishable_cash_case(draw):
    rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
    econ, qf = _case(rng)
    econ = SkuEconomics(econ.price, econ.unit_cost, econ.leftover_value, econ.holding_cost,
                        econ.lost_sale_penalty, econ.disposal_cost, 0.0)
    lam = draw(st.floats(0.0, 2.0, **finite))
    assume(0 < critical_ratio(econ, lam, perishable=True) < 1)
    return econ, qf, lam


@given(_perishable_cash_case())
def test_perishable_fractile_identity_holds_with_a_cash_price(val):
    """§12.2 perishable m(k) with c -> c(1+Lambda): the cumulative value still peaks at F^-1(CR_cash)."""
    econ, qf, lam = val
    phi = qf.sf_ge(np.arange(1, 1500))
    gain = econ.price + econ.lost_sale_penalty - econ.leftover_value + econ.disposal_cost + econ.holding_cost
    base = econ.leftover_value - econ.disposal_cost - econ.holding_cost
    vc = ValueCurve(phi, gain, base, econ.unit_cost * (1 + lam))   # independent oracle from §12.2
    assert vc.argmax_q() == order_up_to_level(qf, econ, lam, perishable=True)


@given(st.integers(20, 45))
def test_build_value_curve_tolerance_boundary(k):
    """0.5 + 2**-k is exact in binary64, so the diff is exactly 2**-k.
    k >= 30 -> 9.31e-10 <= 1e-9 (accept + sanitise); k <= 29 -> 1.86e-9 > 1e-9 (reject)."""
    delta = 2.0 ** -k
    econ = SkuEconomics(10.0, 6.0)
    if delta <= 1e-9:
        vc = build_value_curve([0.5, 0.5 + delta], econ)
        assert is_non_increasing(vc.p_sell) and vc.p_sell[1] == 0.5
    else:
        with pytest.raises(ValueError):
            build_value_curve([0.5, 0.5 + delta], econ)


@given(st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite), st.floats(0, 1e4, **finite))
def test_empty_p_sell_cannot_produce_an_order(gain, base, unit_cost):
    try:
        vc = ValueCurve([], gain, base, unit_cost)
    except ValueError:
        return                                   # a guard is the right answer
    assert vc.argmax_q() == 0 and vc.profitable_cap() == 0
    assert vc.net_cum.tolist() == [0.0]


@given(st.integers(0, 1))
def test_zero_and_one_unit_curves(kmax):
    econ = SkuEconomics(10.0, 6.0, leftover_value=6.0, holding_cost=0.1)
    vc = value_curve_from_qf(lognormal_qf(100.0, 20.0), econ, kmax)
    assert len(vc.net_cum) == kmax + 1 and vc.net_cum[0] == 0.0


@given(
    price_and_leftover_value=price_above_leftover(),
    unit_cost=st.one_of(st.just(0.0), st.just(5e-324), st.floats(0, 1000, **finite)),
    cash_cap=st.one_of(st.just(1e300), st.floats(0, 10_000, **finite)),
    moq=st.integers(0, 500), case_pack=st.integers(1, 50),
    mean=st.floats(0.001, 100, **finite), sd=st.floats(0.001, 30, **finite),
)
def test_candidate_cap_with_free_or_overflowing_cost(
    price_and_leftover_value, unit_cost, cash_cap, moq, case_pack, mean, sd
):
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, unit_cost, leftover_value)
    k = candidate_cap(econ, lognormal_qf(mean, sd), moq=moq, case_pack=case_pack, cash_cap=cash_cap)
    assert k >= moq and k >= 0 and k % case_pack == 0    # cash cannot bind; MOQ still floors


# ------------------------------------------------------------------ gross(q) / net(q)  [98, 101]

@given(decreasing_probs, st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite),
       st.floats(0.0, 1e4, **finite), st.data())
def test_gross_and_net_index_by_quantity(p_sell, gain, base, unit_cost, data):
    """The accessors are quantity-indexed views of the cumulative arrays: net(q) must equal
    the sum of the first q marginals, so an off-by-one shows up in the telescoping check."""
    vc = ValueCurve(p_sell, gain, base, unit_cost)
    qs = data.draw(st.lists(st.integers(0, len(p_sell)), min_size=1, max_size=25))
    arr = np.asarray(qs, dtype=int)
    np.testing.assert_array_equal(vc.gross(arr), vc.gross_cum[arr])
    np.testing.assert_array_equal(vc.net(arr), vc.net_cum[arr])
    np.testing.assert_array_equal(vc.net(qs), vc.net(arr))          # list form
    assert vc.net(qs[0]) == vc.net_cum[qs[0]]                       # scalar form
    tol = 1e-9 * (1.0 + np.abs(vc.gross_cum).max() + np.abs(vc.net_cum).max())
    np.testing.assert_allclose(vc.net(arr), vc.gross(arr) - unit_cost * arr, atol=tol)
    uq = sorted(set(qs))
    if len(uq) > 1:
        want = np.array([vc.net_marginal[a:b].sum() for a, b in zip(uq[:-1], uq[1:])])
        np.testing.assert_allclose(np.diff(vc.net(uq)), want, atol=tol)
    full = np.arange(len(p_sell) + 1)
    assert int(full[np.argmax(vc.net(full))]) == vc.argmax_q()


# ------------------------------------------------------------------ service_level  [142]

@given(
    price_and_leftover_value=price_above_leftover(),
    unit_cost=st.floats(0, 1000, **finite),
    inventory_position=st.floats(0, 200, **finite),
    mean=st.floats(1, 200, **finite), sd=st.floats(0.5, 60, **finite),
    q=st.integers(0, 400),
)
def test_service_level_complements_the_sell_probability(
    price_and_leftover_value, unit_cost, inventory_position, mean, sd, q
):
    """SL_o = P(D <= ip+q) and the curve's p_sell[k-1] = P(D >= ip+k) are the same event
    split two ways, computed by different helpers in quantile.py (cdf_le vs sf_ge)."""
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, unit_cost, leftover_value, inventory_position=inventory_position)
    qf = lognormal_qf(mean, sd)
    sl = service_level(qf, econ, q)
    assert 0.0 <= sl <= 1.0
    assert sl == pytest.approx(1.0 - float(qf.sf_ge(inventory_position + q + 1)), abs=1e-9)
    vc = value_curve_from_qf(qf, econ, 25)
    prev = np.array([service_level(qf, econ, k - 1) for k in range(1, 26)])
    np.testing.assert_allclose(vc.p_sell, 1.0 - prev, atol=1e-9)


@given(valid_cases_for_test_argmax_equals_closed_form_order_up_to_level(),
       st.integers(0, 400), st.integers(0, 400))
def test_service_level_monotone_and_achieves_the_critical_ratio(val, q_a, q_b):
    """The newsvendor guarantee: ordering up to S* attains at least CR. Also monotone in q."""
    econ, qf, lam, _ = val
    lo, hi = sorted((q_a, q_b))
    assert service_level(qf, econ, lo) <= service_level(qf, econ, hi)
    cr = critical_ratio(econ, lam)
    q = max(0, order_up_to_level(qf, econ, lam) - int(econ.inventory_position))
    assert service_level(qf, econ, q) >= cr - 1e-9


# ------------------------------------------------------------------ G <= 0 guards  [44, 116 / 43, 115]

@st.composite
def _non_positive_sell_gain(draw):
    """g >= p + u + h + e: a leftover unit is worth more than a sold one, so G <= 0 in BOTH
    variants and CR = 1 - C/G is undefined. Refusing is the correct behaviour, not a corner case."""
    price = draw(st.floats(0.01, 1000, **finite))
    unit_cost = draw(st.floats(0, 1000, **finite))
    u = draw(st.floats(0, 100, **finite))
    h = draw(st.floats(0, 100, **finite))
    e = draw(st.floats(0, 100, **finite))
    g = price + u + h + e + draw(st.floats(0, 1000, **finite))
    assume(price + u - g + h <= 0.0 and price + u - g + h + e <= 0.0)   # independent of sell_gain()
    return SkuEconomics(price, unit_cost, g, h, u, e, 0.0)


@given(_non_positive_sell_gain(), st.floats(0, 5, **finite), st.booleans())
def test_non_positive_sell_gain_is_refused_everywhere(econ, lam, perishable):
    qf = lognormal_qf(50.0, 10.0)
    with pytest.raises(ValueError, match="sell gain"):
        critical_ratio(econ, lam, perishable)
    with pytest.raises(ValueError, match="sell gain"):
        build_value_curve([1.0, 0.5, 0.0], econ, perishable=perishable)
    with pytest.raises(ValueError, match="sell gain"):
        order_up_to_level(qf, econ, lam, perishable)
    with pytest.raises(ValueError, match="sell gain"):
        candidate_cap(econ, qf, perishable=perishable)
    with pytest.raises(ValueError, match="sell gain"):
        value_curve_from_qf(qf, econ, 8)           # always non-perishable
    with pytest.raises(ValueError, match="sell gain"):
        value_curve_from_phi([1.0, 0.5], econ)     # always perishable


@given(st.integers(-10, 10), st.integers(-10, 10))
def test_exactly_zero_sell_gain_is_refused(i, j):
    """Powers of two make G = (p+u) - g exactly 0.0, pinning `not G > 0` against `G < 0`."""
    p, u = 2.0 ** i, 2.0 ** j
    econ = SkuEconomics(price=p, unit_cost=p / 2, leftover_value=p + u, lost_sale_penalty=u)
    with pytest.raises(ValueError, match="sell gain"):
        critical_ratio(econ)
    with pytest.raises(ValueError, match="sell gain"):
        build_value_curve([1.0, 0.0], econ)


# ------------------------------------------------------------------ storage / shelf caps  [159, 161 / 158, 160]

@given(
    price_and_leftover_value=price_above_leftover(),
    unit_cost=st.floats(0.01, 1000, **finite),
    inventory_position=st.floats(0, 200, **finite),
    mean=st.floats(1, 200, **finite), sd=st.floats(0.5, 60, **finite),
    moq=st.integers(0, 500), case_pack=st.integers(1, 50),
    cap_a=st.floats(0, 2000, **finite), cap_b=st.floats(0, 2000, **finite),
)
def test_storage_and_shelf_caps_only_shrink_the_candidate_cap(
    price_and_leftover_value, unit_cost, inventory_position, mean, sd, moq, case_pack, cap_a, cap_b
):
    """§12.2 K = max(MOQ, min(S*-ip, cash/c, storage, shelf)) rounded up to a pack:
    extra caps only shrink K, both enter the same min(), and MOQ still floors it."""
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, unit_cost, leftover_value, inventory_position=inventory_position)
    qf = lognormal_qf(mean, sd)
    kw = dict(moq=moq, case_pack=case_pack)
    free = candidate_cap(econ, qf, **kw)
    only_a = candidate_cap(econ, qf, storage_cap=cap_a, **kw)
    only_b = candidate_cap(econ, qf, shelf_cap=cap_b, **kw)
    both = candidate_cap(econ, qf, storage_cap=cap_a, shelf_cap=cap_b, **kw)
    assert both <= only_a <= free
    assert both <= only_b <= free
    assert both >= moq and both % case_pack == 0
    assert candidate_cap(econ, qf, storage_cap=cap_b, shelf_cap=cap_a, **kw) == both   # symmetric
    lo, hi = sorted((cap_a, cap_b))
    assert candidate_cap(econ, qf, storage_cap=lo, **kw) <= candidate_cap(econ, qf, storage_cap=hi, **kw)
    if moq <= cap_a <= max(0.0, order_up_to_level(qf, econ) - inventory_position):
        assert only_a == math.ceil(cap_a / case_pack) * case_pack                      # binds exactly


@given(price_above_leftover(), st.floats(0.01, 1000, **finite),
       st.integers(0, 500), st.integers(1, 50))
def test_zero_shelf_cap_voids_the_order_unless_moq_forces_it(
    price_and_leftover_value, unit_cost, moq, case_pack
):
    """§12.2: W <= 0 voids the option, but MOQ stays in the max so a forced order is still priced."""
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, unit_cost, leftover_value)
    k = candidate_cap(econ, lognormal_qf(50.0, 10.0),
                      moq=moq, case_pack=case_pack, shelf_cap=0.0)
    assert k == math.ceil(moq / case_pack) * case_pack


@given(
    price_and_leftover_value=price_above_leftover(),
    list_cost=st.floats(0.01, 1000, **finite), tier_cost=st.floats(0.01, 1000, **finite),
    mean=st.floats(1, 200, **finite), sd=st.floats(0.5, 60, **finite),
    lam=st.floats(0, 2, **finite), perishable=st.booleans(),
    moq=st.integers(0, 200), case_pack=st.integers(1, 20),
    cash_cap=st.floats(0, 10_000, **finite),
)
def test_tier_unit_cost_override_is_exact_substitution(
    price_and_leftover_value, list_cost, tier_cost, mean, sd, lam, perishable,
    moq, case_pack, cash_cap
):
    """Passing the tier price must be bit-identical to substituting it into SkuEconomics,
    and a deeper tier must never lower the order-up-to level (§5.1a)."""
    price, leftover_value = price_and_leftover_value
    econ = SkuEconomics(price, list_cost, leftover_value)
    econ_t = SkuEconomics(price, tier_cost, leftover_value)
    qf = lognormal_qf(mean, sd)
    assert critical_ratio(econ, lam, perishable, unit_cost=tier_cost) == critical_ratio(econ_t, lam, perishable)
    assert order_up_to_level(qf, econ, lam, perishable, unit_cost=tier_cost) == \
           order_up_to_level(qf, econ_t, lam, perishable)
    np.testing.assert_array_equal(
        value_curve_from_qf(qf, econ, 64, cash_price=lam, unit_cost=tier_cost).net_cum,
        value_curve_from_qf(qf, econ_t, 64, cash_price=lam).net_cum)
    phi = qf.sf_ge(np.arange(1, 65))
    np.testing.assert_array_equal(
        value_curve_from_phi(phi, econ, cash_price=lam, unit_cost=tier_cost).net_cum,
        value_curve_from_phi(phi, econ_t, cash_price=lam).net_cum)
    kw = dict(moq=moq, case_pack=case_pack, cash_cap=cash_cap, cash_price=lam, perishable=perishable)
    assert candidate_cap(econ, qf, unit_cost=tier_cost, **kw) == candidate_cap(econ_t, qf, **kw)
    lo, hi = sorted((list_cost, tier_cost))
    assert order_up_to_level(qf, econ, lam, unit_cost=lo) >= order_up_to_level(qf, econ, lam, unit_cost=hi)


# ============================================================================
# Enhanced properties: economics, invariances, and the new guards
# ============================================================================

@st.composite
def _econ_case(draw):
    """Well-conditioned economics: G = p+u-g+h >= 0.2*c, far above the 1e-12*scale guard."""
    c = draw(st.floats(1.0, 50.0, **finite))
    p = c * draw(st.floats(1.2, 2.5, **finite))
    return SkuEconomics(
        price=p, unit_cost=c,
        leftover_value=c * draw(st.floats(0.0, 1.0, **finite)),
        holding_cost=c * draw(st.floats(0.0, 0.05, **finite)),
        lost_sale_penalty=p * draw(st.floats(0.0, 0.2, **finite)),
        disposal_cost=c * draw(st.floats(0.0, 0.1, **finite)),
        inventory_position=float(draw(st.integers(0, 60))),
    )


# ---------------------------------------------------------------- 1. closed-form oracle

@given(_econ_case(), st.floats(0.0, 3.0, **finite), st.booleans())
def test_critical_ratio_matches_the_blueprint_fraction(econ, lam, perishable):
    """§12.2 writes CR = (p+u-c_eff)/(p+u-g+e+h); curves.py computes 1 - C/G.
    Same number, different algebra — so this is an oracle, not a restatement."""
    num = econ.price + econ.lost_sale_penalty - econ.unit_cost * (1.0 + lam)
    den = (econ.price + econ.lost_sale_penalty - econ.leftover_value + econ.holding_cost
           + (econ.disposal_cost if perishable else 0.0))
    got = critical_ratio(econ, lam, perishable)
    assert 0.0 <= got <= 1.0
    assert got == pytest.approx(min(1.0, max(0.0, num / den)), rel=1e-12, abs=1e-12)
    if num <= 0.0:                      # c_eff covers the whole sale => order nothing
        assert got == 0.0
    if num >= den:                      # leftover worth more than cost => saturate
        assert got == 1.0


# ---------------------------------------------------------------- 2. comparative statics

_SIGNS = {"price": +1, "lost_sale_penalty": +1, "leftover_value": +1,
          "unit_cost": -1, "holding_cost": -1, "disposal_cost": -1}


@given(_econ_case(), st.sampled_from(sorted(_SIGNS)),
       st.floats(0.01, 0.5, **finite), st.booleans())
def test_order_up_to_level_comparative_statics(econ, field, frac, perishable):
    """CR = (p+u-c_eff)/G. Raising p, u or g raises it; raising c, h or e lowers it.
    S* = F^-1(CR) inherits the sign; clipping only flattens it, never reverses it."""
    assume(perishable or field != "disposal_cost")     # e enters only the perishable variant
    qf = lognormal_qf(100.0, 20.0)
    if field == "leftover_value":
        G = (econ.price + econ.lost_sale_penalty - econ.leftover_value + econ.holding_cost
             + (econ.disposal_cost if perishable else 0.0))
        delta = frac * G                               # keeps G strictly positive
    else:
        delta = frac * econ.price                      # these raise G or leave it unchanged
    econ2 = replace(econ, **{field: getattr(econ, field) + delta})
    s1 = order_up_to_level(qf, econ, 0.0, perishable)
    s2 = order_up_to_level(qf, econ2, 0.0, perishable)
    assert (s2 - s1) * _SIGNS[field] >= 0


# ---------------------------------------------------------------- 3. currency invariance

@given(_econ_case(), st.integers(-20, 20), st.integers(1, 64))
def test_currency_rescaling_changes_no_decision(econ, k, kmax):
    """Changing the money unit (USD -> IDR) must not move a single order.
    2**k scaling is exact in binary64, so every equality here is bit-exact."""
    f = 2.0 ** k
    econ2 = replace(econ, **{n: getattr(econ, n) * f for n in
                             ("price", "unit_cost", "leftover_value",
                              "holding_cost", "lost_sale_penalty", "disposal_cost")})
    qf = lognormal_qf(100.0, 20.0)
    assert critical_ratio(econ) == critical_ratio(econ2)
    assert order_up_to_level(qf, econ) == order_up_to_level(qf, econ2)
    a = value_curve_from_qf(qf, econ, kmax)
    b = value_curve_from_qf(qf, econ2, kmax)
    assert a.argmax_q() == b.argmax_q()
    np.testing.assert_allclose(b.net_cum, f * a.net_cum, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------- 4. constructor equivalence

@given(_econ_case(), st.floats(0.0, 2.0, **finite), st.integers(1, 128))
def test_phi_and_qf_constructors_agree_when_disposal_is_zero(econ, lam, kmax):
    """With e = 0 the perishable and non-perishable formulas coincide term for term,
    so feeding the same sell probabilities through either path must be identical."""
    econ = replace(econ, disposal_cost=0.0)
    qf = lognormal_qf(100.0, 20.0)
    phi = qf.sf_ge(econ.inventory_position + np.arange(1, kmax + 1))
    a = value_curve_from_qf(qf, econ, kmax, cash_price=lam)
    b = value_curve_from_phi(phi, econ, cash_price=lam)
    np.testing.assert_array_equal(a.p_sell, b.p_sell)
    np.testing.assert_array_equal(a.net_cum, b.net_cum)


# ---------------------------------------------------------------- 5. curve rescaling

@given(decreasing_probs, st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite),
       st.floats(0.0, 1e4, **finite), st.integers(-12, 12))
def test_positive_rescaling_preserves_the_decision(p_sell, gain, base, unit_cost, k):
    """V is positively homogeneous: scaling money by f scales V by f and moves nothing."""
    f = 2.0 ** k
    vc = ValueCurve(p_sell, gain, base, unit_cost)
    vc2 = ValueCurve(p_sell, gain * f, base * f, unit_cost * f)
    assert vc2.argmax_q() == vc.argmax_q()
    assert vc2.profitable_cap() == vc.profitable_cap()
    np.testing.assert_allclose(vc2.net_cum, f * vc.net_cum, rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------- 6. quantity range guard

@given(decreasing_probs, st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite),
       st.floats(0.0, 1e4, **finite), st.data())
def test_quantity_accessors_reject_out_of_range(p_sell, gain, base, unit_cost, data):
    """numpy indexes -1 as the LAST element: without the guard, 'order nothing' would be
    priced as the largest order and feed a wrong V_o straight into the master objective."""
    vc = ValueCurve(p_sell, gain, base, unit_cost)
    K = len(p_sell)
    bad = data.draw(st.one_of(st.integers(-1000, -1), st.integers(K + 1, K + 1000)))
    for accessor in (vc.gross, vc.net):
        with pytest.raises(ValueError, match="out of range"):
            accessor(bad)
        with pytest.raises(ValueError, match="out of range"):
            accessor([0, bad])          # one bad element in an array must also raise
    assert vc.net(0) == 0.0 and vc.net(K) == vc.net_cum[K]      # both ends stay legal


# ---------------------------------------------------------------- 7. grid bracketing

@given(cap=st.integers(0, 2000), moq=st.integers(0, 1000), case_pack=st.integers(1, 50),
       max_points=st.integers(2, 20),
       must_include=st.lists(st.integers(0, 2000), max_size=5))
def test_candidate_quantities_brackets_every_must_include(cap, moq, case_pack,
                                                          max_points, must_include):
    """§12.2 keeps the packs AROUND each must_include quantity, not just exact multiples,
    so the grid never straddles the unconstrained optimum without both neighbours."""
    qs = candidate_quantities(cap, moq, case_pack,
                              max_points=max_points, must_include=must_include)
    lo, hi = max(1, math.ceil(moq / case_pack)), cap // case_pack
    if hi < lo:
        assert qs == [0]
        return
    packs = {q // case_pack for q in qs[1:]}
    for q in must_include:
        for pk in (math.floor(q / case_pack), math.ceil(q / case_pack)):
            if lo <= pk <= hi:
                assert pk in packs, f"pack {pk} (around {q}) missing from {qs}"
    # the docstring allows a small overshoot; bound it rather than leaving it unbounded
    assert len(qs) - 1 <= max(max_points - 1, 2 + 2 * len(must_include))


# ---------------------------------------------------------------- 8. cap vs price of cash

@given(_econ_case(), st.floats(0.0, 2.0, **finite), st.floats(0.0, 2.0, **finite),
       st.booleans(), st.integers(0, 200), st.integers(1, 20))
def test_candidate_cap_shrinks_as_cash_gets_dearer(econ, lam_a, lam_b, perishable,
                                                   moq, case_pack):
    """cash_price must reach order_up_to_level inside candidate_cap; MOQ still floors K
    so a forced order above the profitable point stays priceable (§12.2)."""
    qf = lognormal_qf(100.0, 20.0)
    lo, hi = sorted((lam_a, lam_b))
    kw = dict(moq=moq, case_pack=case_pack, perishable=perishable)
    k_lo = candidate_cap(econ, qf, cash_price=lo, **kw)
    k_hi = candidate_cap(econ, qf, cash_price=hi, **kw)
    assert k_hi <= k_lo
    assert k_hi >= moq and k_hi % case_pack == 0


# ---------------------------------------------------------------- 9. scale-free gain guard

@given(st.floats(1.0, 9.0, **finite), st.floats(1.0, 9.0, **finite), st.integers(-12, 12))
def test_gain_guard_is_scale_free(a, b, k):
    """g = fl(p+h) is the degenerate arbitrage boundary at ANY magnitude: the residue is
    ~1 ulp of g, so only a relative threshold refuses it. 2**k spans 1e-4 .. 1e4."""
    s = 2.0 ** k
    p, h = a * s, b * s
    econ = SkuEconomics(price=p, unit_cost=0.0, leftover_value=p + h, holding_cost=h)
    with pytest.raises(ValueError, match="sell gain"):
        critical_ratio(econ)


@given(decreasing_probs, st.floats(1e-3, 1e4, **finite), st.floats(-1e4, 1e4, **finite),
       st.floats(0.0, 1e4, **finite))
def test_quantity_accessors_refuse_out_of_range(p_sell, gain, base, unit_cost):
    """numpy indexes -1 as the LAST element: without the guard, 'order nothing' would be
    priced as the largest order and feed a wrong V_o into the master objective."""
    vc = ValueCurve(p_sell, gain, base, unit_cost)
    K = len(p_sell)
    for bad in (-1, -5, K + 1, K + 100):
        with pytest.raises(ValueError, match="out of range"):
            vc.gross(bad)
        with pytest.raises(ValueError, match="out of range"):
            vc.net(bad)
    with pytest.raises(ValueError, match="out of range"):
        vc.net([0, K, K + 1])
    assert vc.net(0) == 0.0 and vc.gross(0) == 0.0