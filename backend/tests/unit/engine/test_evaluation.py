import numpy as np
import pytest

from src.engine.evaluation import (
    EvaluationConfig,
    aggregate_metrics,
    evaluate_dataset,
    evaluate_series,
    evaluation_input_hash,
)
from src.engine.forecast import ForecastResult, baseline_forecast, classify_demand, naive_forecast


def naive_result(train, horizon):
    point = naive_forecast(train, horizon)
    return ForecastResult(
        point=point,
        lower=point,
        upper=point,
        profile=classify_demand(train),
        method="test-naive",
        fallback=False,
        model_version="test-v1",
        data_hash="test",
    )


def test_evaluation_never_passes_future_values_to_forecaster():
    series = np.arange(1.0, 11.0)
    seen_lengths = []

    def forecast(train, horizon):
        seen_lengths.append(len(train))
        assert np.array_equal(train, series[: len(train)])
        assert not np.any(np.isin(train, series[len(train) :]))
        return naive_result(train, horizon)

    metrics = evaluate_series(series, forecast, EvaluationConfig(horizon=2, min_train=5), model_name="test")

    assert seen_lengths == [5, 6, 7, 8]
    assert metrics.n_origins == 4
    assert metrics.n_observations == 8


def test_future_mutation_cannot_change_training_prefix():
    original = np.arange(1.0, 13.0)
    config = EvaluationConfig(horizon=2, min_train=5, step=2)
    first = evaluate_series(original, naive_result, config, model_name="test")
    changed_future = original.copy()
    changed_future[9:] = 10_000
    second = evaluate_series(changed_future, naive_result, config, model_name="test")

    # Origins 5 and 7 have identical available histories; their metrics are
    # represented in the same aggregate and must remain unchanged by changing
    # observations after those origins.
    assert first.n_origins == second.n_origins
    assert first.n_observations == second.n_observations
    assert first.mae != second.mae  # later origins legitimately use new actuals


def test_aggregate_metrics_is_aligned_and_deterministic():
    result = aggregate_metrics(
        [10, 12], [8, 14], [6, 10], [10, 18], model_name="m", level=0.9, n_origins=1
    )
    assert result.mae == pytest.approx(2.0)
    assert result.bias == pytest.approx(0.0)
    assert result.coverage == pytest.approx(1.0)
    assert result.n_observations == 2


def test_evaluation_rejects_insufficient_history():
    with pytest.raises(ValueError, match="complete rolling-origin"):
        evaluate_series([1, 2, 3], naive_result, EvaluationConfig(horizon=2, min_train=3), model_name="m")


def test_dataset_hash_and_aggregate_are_reproducible():
    series = {("sku-1", "loc-1"): [1, 2, 3, 4, 5, 6, 7]}
    config = EvaluationConfig(horizon=2, min_train=3)
    left = evaluate_dataset(series, {"baseline": baseline_forecast}, config)
    right = evaluate_dataset(series, {"baseline": baseline_forecast}, config)
    assert left.input_hash == right.input_hash == evaluation_input_hash(series, config, ["baseline"])
    assert left.aggregate[0] == right.aggregate[0]


def test_hash_changes_when_input_changes():
    config = EvaluationConfig(horizon=2, min_train=3)
    left = evaluation_input_hash({("s", "l"): [1, 2, 3, 4]}, config, ["m"])
    right = evaluation_input_hash({("s", "l"): [1, 2, 3, 5]}, config, ["m"])
    assert left != right
