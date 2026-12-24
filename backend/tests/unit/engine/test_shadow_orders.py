import numpy as np
import pytest

from src.engine.evaluation import EvaluationConfig
from src.engine.shadow import simulate_decided_orders, simulate_order, simulate_replenishment

CONFIG = EvaluationConfig(horizon=2, min_train=4)


def test_a_decided_order_matches_the_forecast_that_implies_it():
    actual = [3.0, 4.0]
    # ceil(sum(forecast) - 0) == 7, so both paths must agree unit for unit
    assert simulate_order(actual, 7) == simulate_replenishment(actual, [3.0, 4.0])


def test_no_order_is_a_real_decision_not_a_missing_one():
    m = simulate_order([5.0, 5.0], 0)
    assert m.order_qty == 0 and m.stockout_units == pytest.approx(10.0)
    assert m.service_level == pytest.approx(0.0) and m.contribution == pytest.approx(0.0)


@pytest.mark.parametrize("qty", [1.5, "6", None, True])
def test_a_quantity_that_is_not_whole_units_is_refused(qty):
    with pytest.raises(ValueError, match="whole number"):
        simulate_order([1.0], qty)


def test_a_negative_quantity_is_refused():
    with pytest.raises(ValueError, match="non-negative"):
        simulate_order([1.0], -1)


def test_negative_economics_are_refused():
    with pytest.raises(ValueError, match="non-negative"):
        simulate_order([1.0], 1, unit_cost=-1.0)


def test_decided_replay_reports_both_sides_and_the_delta():
    series = {("A", "L1"): [1.0] * 8}
    out = simulate_decided_orders(
        series, ("plan", {4: 4, 5: 4, 6: 4}), ("merchant", {4: 0, 5: 0, 6: 0}), CONFIG
    )[("A", "L1")]
    assert len(out) == 3
    assert all(r.candidate.stockout_units < r.baseline.stockout_units for r in out)
    assert out[0].as_dict()["delta"]["spend"] > 0


def test_a_missing_origin_is_refused_on_either_side():
    series = {("A", "L1"): [1.0] * 8}
    with pytest.raises(ValueError, match="no decided quantity"):
        simulate_decided_orders(series, ("plan", {4: 1}), ("merchant", {4: 1, 5: 1, 6: 1}), CONFIG)
    with pytest.raises(ValueError, match="no decided quantity"):
        simulate_decided_orders(series, ("plan", {4: 1, 5: 1, 6: 1}), ("merchant", {4: 1}), CONFIG)


def test_empty_series_and_short_history_are_refused():
    with pytest.raises(ValueError, match="at least one series"):
        simulate_decided_orders({}, ("plan", {}), ("merchant", {}), CONFIG)
    with pytest.raises(ValueError, match="complete rolling-origin"):
        simulate_decided_orders({("A", "L1"): [1.0] * 3}, ("plan", {}), ("merchant", {}), CONFIG)