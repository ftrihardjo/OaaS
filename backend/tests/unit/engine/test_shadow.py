import numpy as np
import pytest

from src.engine.evaluation import EvaluationConfig
from src.engine.forecast import ForecastResult, classify_demand, naive_forecast
from src.engine.shadow import simulate_replenishment, simulate_shadow_dataset
from src.engine.evaluation import EvaluationConfig


def test_shadow_rejects_misaligned_windows():
    with pytest.raises(ValueError, match="align"):
        simulate_replenishment([1, 2, 3], [1, 2])


@pytest.mark.parametrize("kwargs", [
    {"initial_inventory": -1.0}, {"unit_cost": -1.0}, {"unit_margin": -1.0},
])
def test_shadow_rejects_negative_parameters(kwargs):
    with pytest.raises(ValueError):
        simulate_replenishment([1, 2], [1, 2], **kwargs)


def test_shadow_dataset_requires_a_series():
    with pytest.raises(ValueError, match="at least one series"):
        simulate_shadow_dataset({}, ("c", None), ("b", None), EvaluationConfig(horizon=2, min_train=5))


def test_shadow_dataset_requires_a_complete_origin():
    with pytest.raises(ValueError, match="complete rolling-origin"):
        simulate_shadow_dataset({("A", "L1"): [1.0, 2.0]}, ("c", None), ("b", None),
                                EvaluationConfig(horizon=2, min_train=5))

def constant_result(train, horizon):
    point = np.full(horizon, float(train[-1]))
    return ForecastResult(
        point=point,
        lower=point,
        upper=point,
        profile=classify_demand(train),
        method="constant",
        fallback=False,
        model_version="test-v1",
        data_hash="test",
    )


def test_order_is_based_on_forecast_not_future_actuals():
    metrics = simulate_replenishment([100, 100], [2, 2], initial_inventory=0)
    assert metrics.order_qty == 4
    assert metrics.stockout_units == 196


def test_shadow_simulation_does_not_pass_future_to_forecast():
    values = np.arange(1.0, 11.0)
    seen = []

    def guarded(train, horizon):
        seen.append(len(train))
        assert np.array_equal(train, values[: len(train)])
        assert not np.any(np.isin(train, values[len(train) :]))
        return constant_result(train, horizon)

    result = simulate_shadow_dataset(
        {("sku-1", "loc-1"): values},
        ("candidate", guarded),
        ("baseline", guarded),
        EvaluationConfig(horizon=2, min_train=5),
    )
    assert len(result[("sku-1", "loc-1")]) == 4
    assert seen == [5, 5, 6, 6, 7, 7, 8, 8]


def test_shadow_comparison_contains_candidate_and_baseline_metrics():
    result = simulate_shadow_dataset(
        {("sku-1", "loc-1"): [1, 1, 1, 1, 5, 5, 5]},
        ("candidate", constant_result),
        ("baseline", lambda train, horizon: constant_result(train, horizon)),
        EvaluationConfig(horizon=2, min_train=3),
    )
    comparison = result[("sku-1", "loc-1")][0]
    assert comparison.candidate_model == "candidate"
    assert comparison.baseline_model == "baseline"
    assert "delta" in comparison.as_dict()


@pytest.mark.parametrize("bad", [([-1], [1]), ([1], [-1])])
def test_shadow_rejects_negative_actual_or_forecast(bad):
    actual, forecast = bad
    with pytest.raises(ValueError):
        simulate_replenishment(actual, forecast)


def test_shadow_forecast_can_use_existing_naive_policy():
    result = simulate_shadow_dataset(
        {("sku-1", "loc-1"): [1, 2, 3, 4, 5, 6]},
        ("naive", lambda train, horizon: _naive_result(train, horizon)),
        ("constant", lambda train, horizon: _naive_result(train, horizon)),
        EvaluationConfig(horizon=1, min_train=3),
    )
    assert len(result[("sku-1", "loc-1")]) == 3


def _naive_result(train, horizon):
    point = naive_forecast(train, horizon)
    return ForecastResult(
        point=point,
        lower=point,
        upper=point,
        profile=classify_demand(train),
        method="naive",
        fallback=False,
        model_version="test-v1",
        data_hash="test",
    )
