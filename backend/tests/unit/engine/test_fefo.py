"""Property tests for src/engine/fefo.py, checked against an independent scalar reference simulator."""
import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.engine.contracts import Lot, ShelfLifeSpec
from src.engine.fefo import fefo_phi, simulate_fefo

NO_DEADLINE = settings(deadline=None, max_examples=120)
UNLIMITED = 1e12


# ------------------------------------------------------------------ independent oracle
def reference(dem, lead, shelf, lots, q):
    """Scalar FEFO for ONE scenario. Returns per-lot (units sold, [(day, units), ...])."""
    W = shelf.sellable_window
    book = [dict(u=l.units, a=l.available_from, e=l.available_from + l.sellable_days, sales=[]) for l in lots]
    book.append(dict(u=q, a=lead, e=lead + W, sales=[]))
    for d, x in enumerate(dem):
        x = float(x)
        for lot in sorted(book, key=lambda t: t["e"]):             # stable sort: existing lots win ties
            if lot["a"] <= d < lot["e"] and x > 0 and lot["u"] > 0:
                take = min(lot["u"], x)
                lot["u"] -= take; x -= take; lot["sales"].append((d, take))
    return [(sum(t for _, t in b["sales"]), b["sales"]) for b in book], book


@st.composite
def cases(draw):
    R = draw(st.integers(1, 4)); H = draw(st.integers(16, 40))
    daily = np.array(draw(st.lists(st.lists(st.integers(0, 15), min_size=H, max_size=H), min_size=R, max_size=R)), dtype=float)
    lead = np.array(draw(st.lists(st.integers(0, 6), min_size=R, max_size=R)))
    W = draw(st.integers(1, 9)); lmin = draw(st.integers(0, 3))
    lots = draw(st.lists(st.builds(Lot, units=st.integers(0, 30).map(float), available_from=st.integers(0, 5),
                                   sellable_days=st.integers(0, 12)), max_size=3))
    q = draw(st.integers(0, 80))
    return daily, lead, ShelfLifeSpec(W + lmin, lmin), lots, q


# ------------------------------------------------------------------ simulator vs oracle
@NO_DEADLINE
@given(cases())
def test_simulation_matches_the_reference(case):
    daily, lead, shelf, lots, q = case
    got = simulate_fefo(daily, lead, shelf, lots, q)
    for r in range(len(daily)):
        ref, _ = reference(daily[r], lead[r], shelf, lots, q)
        assert np.allclose(got[r], [t for t, _ in ref])


@NO_DEADLINE
@given(cases())
def test_no_sales_outside_the_window_and_demand_is_conserved(case):
    daily, lead, shelf, lots, q = case
    for r in range(len(daily)):
        _, book = reference(daily[r], lead[r], shelf, lots, q)      # properties of the oracle the simulator matches
        for lot in book:
            assert all(lot["a"] <= d < lot["e"] for d, _ in lot["sales"])       # never before arrival / past expiry
        for d in range(daily.shape[1]):
            assert sum(t for lot in book for dd, t in lot["sales"] if dd == d) <= daily[r, d] + 1e-9
        assert book[-1]["u"] >= -1e-9 and sum(t for _, t in book[-1]["sales"]) <= q + 1e-9


@NO_DEADLINE
@given(cases())
def test_sold_from_a_delivery_is_min_of_q_and_what_an_unlimited_lot_would_sell(case):
    daily, lead, shelf, lots, q = case
    sold_q = simulate_fefo(daily, lead, shelf, lots, q)[:, -1]
    n_unlimited = simulate_fefo(daily, lead, shelf, lots, None)[:, -1]
    assert np.allclose(sold_q, np.minimum(q, n_unlimited))


# ------------------------------------------------------------------ phi
@NO_DEADLINE
@given(cases(), st.integers(1, 120))
def test_phi_is_a_non_increasing_probability_and_matches_the_oracle(case, kmax):
    daily, lead, shelf, lots, _ = case
    res = fefo_phi(daily, lead, shelf, kmax, lots)
    assert res.valid and res.phi.shape == (kmax,)
    assert np.all((res.phi >= 0) & (res.phi <= 1)) and np.all(np.diff(res.phi) <= 1e-12)
    n_ref = np.array([reference(daily[r], lead[r], shelf, lots, UNLIMITED)[0][-1][0] for r in range(len(daily))])
    k = np.arange(1, kmax + 1)
    assert np.allclose(res.phi, (n_ref[:, None] >= k[None, :]).mean(axis=0))


@NO_DEADLINE
@given(cases(), st.integers(0, 100))
def test_expected_sold_and_expired_are_consistent(case, q):
    daily, lead, shelf, lots, _ = case
    res = fefo_phi(daily, lead, shelf, 100, lots)
    assert res.expected_sold(q) + res.expected_expired(q) == pytest.approx(min(q, 100) if q <= 100 else q)
    curve = res.expected_expired_curve
    assert curve[0] == 0 and np.all(np.diff(curve) >= -1e-12) and np.all(np.diff(curve) <= 1 + 1e-12)
    assert curve[q] == pytest.approx(res.expected_expired(q))
    sold = simulate_fefo(daily, lead, shelf, lots, q)[:, -1]            # phi sums to the simulated mean sales
    assert sold.mean() == pytest.approx(res.expected_sold(q), abs=1e-9)


# ------------------------------------------------------------------ monotonicity in the inputs
@NO_DEADLINE
@given(cases(), st.integers(0, 3))
def test_longer_window_never_reduces_sales_when_nothing_else_is_in_stock(case, extra):
    """Holds only for a lone delivery. With other stock a longer-lived batch becomes the YOUNGER lot and FEFO sells
    the older lot first, so its sales can fall (see the next test)."""
    daily, lead, shelf, _, _ = case
    longer = ShelfLifeSpec(shelf.life_at_receipt_days + extra, shelf.min_remaining_days)
    a = fefo_phi(daily, lead, shelf, 60, [], allow_truncation=True).phi
    b = fefo_phi(daily, lead, longer, 60, [], allow_truncation=True).phi
    assert np.all(b >= a - 1e-12)


def test_a_longer_window_can_lower_sales_when_it_makes_the_delivery_the_younger_lot():
    """Found by Hypothesis: the existing lot expires on day 16. A delivery arriving on day 6 with W=9 expires on day 15
    (older, so it sells first); with W=10 it ties at day 16 and the existing lot wins the tie, so demand on day 14
    goes to the existing lot and the delivery sells nothing. This is correct FEFO behaviour, pinned here on purpose."""
    daily = np.zeros((1, 27)); daily[0, 14] = 1.0
    lot = [Lot(1.0, 4, 12)]
    short = fefo_phi(daily, np.array([6]), ShelfLifeSpec(9, 0), 1, lot).phi[0]
    long_ = fefo_phi(daily, np.array([6]), ShelfLifeSpec(10, 0), 1, lot).phi[0]
    assert short == 1.0 and long_ == 0.0


@NO_DEADLINE
@given(cases(), st.lists(st.integers(0, 6), min_size=4, max_size=4))
def test_more_demand_never_reduces_sales(case, bump):
    daily, lead, shelf, lots, _ = case
    more = daily + np.array(bump)[: daily.shape[0], None] * (np.arange(daily.shape[1]) % 2)[None, :]
    a = fefo_phi(daily, lead, shelf, 60, lots, allow_truncation=True).phi
    b = fefo_phi(more, lead, shelf, 60, lots, allow_truncation=True).phi
    assert np.all(b >= a - 1e-12)


@NO_DEADLINE
@given(cases(), st.integers(1, 40), st.integers(0, 40))
def test_more_older_stock_never_increases_sales_of_the_delivery(case, units, extra):
    daily, lead, shelf, _, _ = case
    early = Lot(float(units), 0, 2)                                   # expires before any delivery can (lead + W >= 1)
    older_small = fefo_phi(daily, np.zeros_like(lead), shelf, 60, [early], allow_truncation=True).phi
    older_big = fefo_phi(daily, np.zeros_like(lead), shelf, 60, [Lot(float(units + extra), 0, 2)], allow_truncation=True).phi
    assert np.all(older_big <= older_small + 1e-12)


@NO_DEADLINE
@given(cases(), st.integers(2, 5))
def test_duplicating_scenarios_with_matching_weights_changes_nothing(case, reps):
    daily, lead, shelf, lots, _ = case
    base = fefo_phi(daily, lead, shelf, 50, lots).phi
    dup = fefo_phi(np.repeat(daily, reps, axis=0), np.repeat(lead, reps), shelf, 50, lots).phi
    assert np.allclose(base, dup)
    w = np.arange(1, len(daily) + 1, dtype=float); w /= w.sum()
    weighted = fefo_phi(daily, lead, shelf, 50, lots, weights=w).phi
    n = simulate_fefo(daily, lead, shelf, lots, None)[:, -1]
    assert np.allclose(weighted, (w[:, None] * (n[:, None] >= np.arange(1, 51)[None, :])).sum(axis=0))


# ------------------------------------------------------------------ hand-checkable cases and edges
def test_constant_demand_hand_example():
    daily = np.ones((3, 20)); lead = np.full(3, 2)
    res = fefo_phi(daily, lead, ShelfLifeSpec(3, 0), 6)            # sells on days 2, 3, 4 -> exactly 3 units
    assert np.allclose(res.phi, [1, 1, 1, 0, 0, 0])
    assert res.expected_expired(5) == pytest.approx(2.0)            # 5 units, 3 sell, 2 expire


def test_existing_stock_that_expires_first_is_sold_first():
    daily = np.full((1, 30), 2.0); lead = np.array([0])
    old = [Lot(10.0, 0, 3)]                                          # sellable on days 0-2 only: 6 units sell, 4 expire
    sold = simulate_fefo(daily, lead, ShelfLifeSpec(10, 0), old, 100)
    assert sold[0, 0] == pytest.approx(6.0)                          # the older lot absorbs demand on days 0-2
    assert sold[0, 1] == pytest.approx(14.0)                         # the delivery sells days 3-9: 7 days x 2 units


def test_delivery_that_expires_first_is_sold_before_longer_lived_stock():
    daily = np.full((1, 30), 2.0); lead = np.array([0])
    long_lived = [Lot(100.0, 0, 30)]
    sold = simulate_fefo(daily, lead, ShelfLifeSpec(4, 0), long_lived, 100)   # delivery sellable days 0-3
    assert sold[0, 1] == pytest.approx(8.0)                           # it takes all demand while it can be sold
    assert sold[0, 0] == pytest.approx(2.0 * 30 - 8.0)                # the long-lived stock sells afterwards


def test_ties_in_expiry_sell_existing_stock_first():
    daily = np.full((1, 20), 1.0); lead = np.array([0])
    sold = simulate_fefo(daily, lead, ShelfLifeSpec(5, 0), [Lot(3.0, 0, 5)], 100)     # same expiry day (5)
    assert sold[0, 0] == pytest.approx(3.0) and sold[0, 1] == pytest.approx(2.0)


def test_min_remaining_life_shortens_the_window():
    daily = np.ones((1, 30)); lead = np.array([0])
    full = fefo_phi(daily, lead, ShelfLifeSpec(10, 0), 20)
    cut = fefo_phi(daily, lead, ShelfLifeSpec(10, 4), 20)             # W = 6
    assert full.phi.sum() == pytest.approx(10.0) and cut.phi.sum() == pytest.approx(6.0)


def test_void_window_and_truncation():
    daily = np.ones((5, 30)); lead = np.full(5, 3)
    for shelf in (ShelfLifeSpec(5, 5), ShelfLifeSpec(3, 9)):                  # W = 0 and W < 0
        res = fefo_phi(daily, lead, shelf, 10)
        assert not res.valid and res.phi.sum() == 0 and res.expected_expired(10) == pytest.approx(10.0)
        assert simulate_fefo(daily, lead, shelf, [], 10).sum() == 0
    with pytest.raises(ValueError):
        fefo_phi(daily, lead, ShelfLifeSpec(40, 0), 10)                       # lead + W exceeds the horizon
    assert fefo_phi(daily, lead, ShelfLifeSpec(40, 0), 10, allow_truncation=True).valid


def test_zero_demand_sells_nothing_and_everything_expires():
    res = fefo_phi(np.zeros((4, 20)), np.full(4, 1), ShelfLifeSpec(5, 0), 8)
    assert np.all(res.phi == 0) and res.expected_expired(8) == pytest.approx(8.0)


def test_phi_does_not_depend_on_kmax():
    rng = np.random.default_rng(0); daily = rng.poisson(5, (60, 40)).astype(float); lead = rng.integers(1, 8, 60)
    shelf = ShelfLifeSpec(10, 2); lots = [Lot(15.0, 0, 6)]
    small = fefo_phi(daily, lead, shelf, 30, lots).phi
    large = fefo_phi(daily, lead, shelf, 90, lots).phi
    assert np.allclose(small, large[:30])


# ---------------------------------------------------------------- the min(q, N_r) lemma

@NO_DEADLINE
@given(cases(), st.integers(0, 80))
def test_other_lots_sales_do_not_depend_on_the_new_delivery_size(case, q2):
    """The lemma the vectorisation rests on, in its valid form: when the delivery is the YOUNGEST
    lot (expires no earlier than every existing lot, ties going to existing stock), existing lots
    are served first and their columns cannot depend on q. W = H+5 >= 21 exceeds the largest
    possible existing expiry (available_from <= 5 + sellable_days <= 12 = 17)."""
    daily, lead, _, lots, q = case
    shelf = ShelfLifeSpec(daily.shape[1] + 5, 0)
    kw = dict(allow_truncation=True)
    a = simulate_fefo(daily, lead, shelf, lots, q, **kw)
    b = simulate_fefo(daily, lead, shelf, lots, q2, **kw)
    np.testing.assert_array_equal(a[:, :-1], b[:, :-1])
    n = simulate_fefo(daily, lead, shelf, lots, None, **kw)[:, -1]
    np.testing.assert_allclose(a[:, -1], np.minimum(q, n))
    np.testing.assert_allclose(b[:, -1], np.minimum(q2, n))


def test_a_sooner_expiring_delivery_displaces_older_stock():
    """Hypothesis counterexample, pinned: the delivery expires day 1, the existing lot day 2, so
    FEFO serves the delivery FIRST and growing q steals the existing lot's sale. min(q, N_r) still
    holds for the delivery; 'other columns unchanged' does not."""
    daily = np.zeros((1, 27)); daily[0, 0] = 1.0
    old, lead, shelf = [Lot(1.0, 0, 2)], np.array([0]), ShelfLifeSpec(1, 0)
    a = simulate_fefo(daily, lead, shelf, old, 0)
    b = simulate_fefo(daily, lead, shelf, old, 1)
    assert a[0, 0] == 1.0 and b[0, 0] == 0.0
    n = simulate_fefo(daily, lead, shelf, old, None)[0, -1]
    assert n == 1.0 and a[0, -1] == 0.0 and b[0, -1] == 1.0


@NO_DEADLINE
@given(cases())
def test_sales_are_bounded_by_stock_and_by_demand(case):
    daily, lead, shelf, lots, q = case
    sold = simulate_fefo(daily, lead, shelf, lots, q)
    stock = np.array([l.units for l in lots] + [float(q)])
    assert (sold >= -1e-12).all()
    assert (sold <= stock[None, :] + 1e-9).all()                 # never sells stock it lacks
    assert (sold.sum(axis=1) <= daily.sum(axis=1) + 1e-9).all()  # lost sales, no backlogging


@NO_DEADLINE
@given(cases())
def test_a_lot_covering_the_whole_horizon_sells_min_of_stock_and_demand(case):
    """Hand-checkable identity: one delivery, available day 0, never expires inside H."""
    daily, lead, _, _, q = case
    H = daily.shape[1]
    shelf = ShelfLifeSpec(H, 0)
    sold = simulate_fefo(daily, np.zeros(len(daily), dtype=int), shelf, [], q)[:, -1]
    np.testing.assert_allclose(sold, np.minimum(q, daily.sum(axis=1)))


# ---------------------------------------------------------------- scenario-set invariants

@NO_DEADLINE
@given(cases(), st.data())
def test_permuting_scenarios_permutes_the_result(case, data):
    """CRN contract: a scenario is a row, and rows carry no cross-talk."""
    daily, lead, shelf, lots, _ = case
    R = len(daily)
    perm = np.array(data.draw(st.permutations(list(range(R)))))
    base = fefo_phi(daily, lead, shelf, 40, lots)
    moved = fefo_phi(daily[perm], lead[perm], shelf, 40, lots)
    np.testing.assert_allclose(moved.phi, base.phi)
    np.testing.assert_allclose(moved.new_lot_demand, base.new_lot_demand[perm])


@NO_DEADLINE
@given(cases())
def test_a_zero_weight_scenario_changes_nothing(case):
    daily, lead, shelf, lots, _ = case
    R = len(daily)
    base = fefo_phi(daily, lead, shelf, 40, lots)
    padded = fefo_phi(np.vstack([daily, np.full((1, daily.shape[1]), 7.0)]),
                      np.append(lead, 0), shelf, 40, lots,
                      weights=np.append(np.full(R, 1.0 / R), 0.0))
    np.testing.assert_allclose(padded.phi, base.phi)
    np.testing.assert_allclose(padded.new_lot_demand[:R], base.new_lot_demand)


@NO_DEADLINE
@given(cases(), st.integers(0, 10))
def test_extending_the_horizon_with_zero_demand_changes_nothing(case, extra):
    """H only truncates sales; padding with zero-demand days must be a no-op."""
    daily, lead, shelf, lots, q = case
    pad = np.zeros((len(daily), extra))
    a = simulate_fefo(daily, lead, shelf, lots, q)
    b = simulate_fefo(np.hstack([daily, pad]), lead, shelf, lots, q)
    np.testing.assert_allclose(a, b)


# ---------------------------------------------------------------- guards (need the patch)

@NO_DEADLINE
@given(cases(), st.integers(1, 60))
def test_expected_sold_and_expired_refuse_quantities_beyond_kmax(case, kmax):
    """phi covers k = 1..kmax only. expected_sold(kmax+1) used to return the same number as
    expected_sold(kmax) while expected_expired(kmax+1) grew by 1 — phantom sales out of thin air."""
    daily, lead, shelf, lots, _ = case
    res = fefo_phi(daily, lead, shelf, kmax, lots)
    assert res.expected_sold(kmax) + res.expected_expired(kmax) == pytest.approx(kmax)
    for bad in (kmax + 1, kmax + 50, -1):
        with pytest.raises(ValueError, match="out of range"):
            res.expected_sold(bad)
        with pytest.raises(ValueError, match="out of range"):
            res.expected_expired(bad)


def test_fefo_rejects_bad_weights_and_negative_quantity():
    daily = np.ones((3, 20)); lead = np.full(3, 1); shelf = ShelfLifeSpec(5, 0)
    for bad in ([-1.0, 1.0, 1.0], [0.0, 0.0, 0.0], [1.0, 1.0]):
        with pytest.raises(ValueError):
            fefo_phi(daily, lead, shelf, 10, weights=np.array(bad))
    with pytest.raises(ValueError):
        simulate_fefo(daily, lead, shelf, [], -5)