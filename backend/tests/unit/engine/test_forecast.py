import numpy as np
import pytest

from src.engine.forecast import (
    DemandClass,
    baseline_forecast,
    classify_demand,
    evaluate_baseline,
    interval_coverage,
    naive_forecast,
    naive_reference_forecast,
    pinball_loss,
    rolling_origin,
    seasonal_naive,
)


@pytest.mark.parametrize(
    "series,kind,adi",
    [
        ([1, 2, 3, 4], DemandClass.SMOOTH, 1.0),
        ([0, 2, 0, 2, 0, 2], DemandClass.INTERMITTENT, 2.0),
        ([1, 1, 1, 10], DemandClass.ERRATIC, 1.0),
        ([0, 1, 0, 10, 0, 1], DemandClass.LUMPY, 2.0),
        ([0, 0, 0], DemandClass.NO_DEMAND, float("inf")),
    ],
)
def test_classification_quadrants(series, kind, adi):
    p = classify_demand(series)
    assert p.kind is kind and p.adi == pytest.approx(adi)


def test_classification_rejects_bad_series():
    for bad in ([], [-1.0], [float("nan")]):
        with pytest.raises(ValueError):
            classify_demand(bad)


def test_pinball_is_asymmetric():
    assert pinball_loss([10], [8], 0.9) == pytest.approx(1.8)
    assert pinball_loss([10], [8], 0.1) == pytest.approx(0.2)
    with pytest.raises(ValueError):
        pinball_loss([1], [1], 1.0)


def test_coverage_counts_inside_only():
    assert interval_coverage([5, 10], [4, 11], [6, 12]) == pytest.approx(0.5)


def test_baselines():
    np.testing.assert_array_equal(naive_forecast([1, 2, 9], 3), [9, 9, 9])
    np.testing.assert_array_equal(seasonal_naive([1, 2, 3, 4, 5, 6, 7], 3, 7), [1, 2, 3])
    with pytest.raises(ValueError):
        seasonal_naive([1, 2], 2, 7)


def test_naive_reference_is_the_last_value_with_the_baselines_width():
    """The merchant-rule reference in shadow comparisons: last value forward, intervals as wide
    as the statistical baseline's and never below zero."""
    result = naive_reference_forecast([1.0, 2.0, 9.0, 9.0], 3)
    np.testing.assert_array_equal(result.point, [9.0, 9.0, 9.0])
    assert result.method == "naive"
    baseline = baseline_forecast([1.0, 2.0, 9.0, 9.0], 3)
    width = float(np.max(np.maximum(baseline.upper - baseline.point, 0.0)))
    np.testing.assert_allclose(result.upper, result.point + width)
    np.testing.assert_allclose(result.lower, np.maximum(result.point - width, 0.0))


def test_naive_reference_lower_bound_is_clipped_at_zero():
    """A last value smaller than the interval width must not forecast negative demand."""
    result = naive_reference_forecast([5.0, 4.0, 0.0, 50.0, 1.0], 4)
    assert result.lower.min() >= 0.0
    np.testing.assert_array_equal(result.point, np.full(4, 1.0))
    assert (result.upper >= result.point).all() and (result.lower <= result.point).all()


def test_rolling_origin_never_leaks_the_future():
    y = np.arange(10.0)
    runs = rolling_origin(y, naive_forecast, horizon=2, min_train=5)
    assert [o for o, _, _ in runs] == [5, 6, 7, 8]
    for origin, actual, pred in runs:
        np.testing.assert_array_equal(actual, y[origin : origin + 2])
        np.testing.assert_array_equal(pred, np.full(2, y[origin - 1]))  # last value strictly before origin


def test_a_single_nonzero_observation_has_no_size_variation():
    p = classify_demand([0, 0, 5])
    assert p.n_nonzero == 1 and p.cv2 == 0.0
    assert p.adi == pytest.approx(3.0) and p.kind is DemandClass.INTERMITTENT


def test_pinball_rejects_misaligned_shapes():
    with pytest.raises(ValueError):
        pinball_loss([1, 2], [1], 0.5)


def test_coverage_rejects_misaligned_shapes():
    with pytest.raises(ValueError):
        interval_coverage([1, 2], [0], [3, 4])

    with pytest.raises(ValueError):
        interval_coverage([1], [2], [1])


@pytest.mark.parametrize("horizon", [0, -1])
def test_naive_rejects_a_non_positive_horizon(horizon):
    with pytest.raises(ValueError):
        naive_forecast([1, 2, 3], horizon)


@pytest.mark.parametrize("horizon,season", [(0, 7), (2, 0)])
def test_seasonal_naive_rejects_bad_horizon_or_season(horizon, season):
    with pytest.raises(ValueError):
        seasonal_naive([1, 2, 3, 4, 5, 6, 7], horizon, season)


@pytest.mark.parametrize("horizon,min_train,step", [(0, 5, 1), (2, 0, 1), (2, 5, 0)])
def test_rolling_origin_rejects_bad_parameters(horizon, min_train, step):
    with pytest.raises(ValueError):
        rolling_origin(np.arange(10.0), naive_forecast, horizon, min_train, step)


def test_rolling_origin_rejects_a_forecast_of_the_wrong_length():
    with pytest.raises(ValueError):
        rolling_origin(np.arange(10.0), lambda train, h: np.zeros(h + 1), horizon=2, min_train=5)


def test_rolling_origin_rejects_invalid_forecast_values():
    with pytest.raises(ValueError, match="finite, non-negative"):
        rolling_origin(np.arange(10.0), lambda train, h: np.full(h, -1.0), horizon=2, min_train=5)


def test_baseline_uses_explicit_sparse_and_no_demand_fallbacks():
    no_demand = baseline_forecast([0, 0, 0], 2)
    np.testing.assert_array_equal(no_demand.point, [0, 0])
    assert no_demand.method == "zero" and no_demand.fallback
    assert no_demand.data_hash == baseline_forecast([0, 0, 0], 2).data_hash

    sparse = baseline_forecast([0, 4, 0, 0], 2)
    np.testing.assert_allclose(sparse.point, [1, 1])
    assert sparse.method == "intermittent-rate" and sparse.fallback
    assert np.all(sparse.lower >= 0) and np.all(sparse.lower <= sparse.upper)


def test_baseline_routes_dense_history_to_seasonal_or_naive():
    seasonal = baseline_forecast(list(range(1, 15)), 3, season=7, min_history=7)
    np.testing.assert_array_equal(seasonal.point, [8, 9, 10])
    assert seasonal.method == "seasonal-naive" and not seasonal.fallback

    short = baseline_forecast([1, 2, 3], 2, season=7, min_history=14)
    np.testing.assert_array_equal(short.point, [3, 3])
    assert short.method == "naive" and short.fallback


def test_baseline_rejects_invalid_configuration_and_evaluates_history():
    for kwargs in ({"season": 0}, {"min_history": 0}, {"level": 1.0}):
        with pytest.raises(ValueError):
            baseline_forecast([1, 2, 3], 2, **kwargs)

    evaluation = evaluate_baseline(np.arange(1.0, 13.0), horizon=2, min_train=5, step=2)
    assert evaluation.n_origins == 3
    assert evaluation.n_observations == 6
    assert 0.0 <= evaluation.coverage <= 1.0
    assert evaluation.model_version == "statistical-baseline-v1"

    with pytest.raises(ValueError, match="complete rolling-origin"):
        evaluate_baseline([1, 2, 3], horizon=2, min_train=3)
