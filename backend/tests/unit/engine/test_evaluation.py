"""Evaluation contracts: leakage, alignment, reproducibility, and the pooled-mean invariant."""

from dataclasses import fields
from types import SimpleNamespace

import numpy as np
import pytest

from src.engine.evaluation import (
    EvaluationConfig,
    ForecastMetrics,
    _validate_forecast,
    aggregate_metrics,
    evaluate_dataset,
    evaluate_series,
    evaluation_input_hash,
)
from src.engine.forecast import ForecastResult, baseline_forecast, classify_demand, naive_forecast

NON_MEAN_FIELDS = {"model_name", "n_origins", "n_observations", "level"}
MEAN_FIELDS = tuple(f.name for f in fields(ForecastMetrics) if f.name not in NON_MEAN_FIELDS)

# Deliberately unequal lengths (4, 2, 3) and very different error levels, so an unweighted
# mean of means would give a different answer from the pooled mean.
BLOCKS = [
    (
        np.array([5.0, 5.0, 5.0, 5.0]),
        np.array([4.0, 6.0, 5.0, 5.0]),
        np.array([3.0, 4.0, 4.0, 4.0]),
        np.array([7.0, 8.0, 7.0, 7.0]),
    ),
    (np.array([0.0, 9.0]), np.array([2.0, 3.0]), np.array([0.0, 0.0]), np.array([5.0, 6.0])),
    (np.array([1.0, 2.0, 7.0]), np.array([1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0]), np.array([3.0, 3.0, 3.0])),
]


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


def _fr(point, lower, upper):
    return SimpleNamespace(
        point=np.asarray(point, float),
        lower=np.asarray(lower, float),
        upper=np.asarray(upper, float),
    )


# ---------------------------------------------------------------- the pooled-mean invariant


def test_metric_fields_are_the_documented_set():
    """Pinned literally, not derived: adding a field forces a decision about whether it is a mean."""
    assert {f.name for f in fields(ForecastMetrics)} == {
        "model_name",
        "pinball",
        "coverage",
        "mae",
        "bias",
        "n_origins",
        "n_observations",
        "level",
    }


def test_weighted_mean_of_means_equals_the_pooled_mean_for_every_mean_field():
    """The identity evaluate_dataset relies on. If a new metric is not a mean, this fails."""
    per = [aggregate_metrics(y, p, lo, hi, model_name="m", level=0.9, n_origins=1) for y, p, lo, hi in BLOCKS]
    pooled = aggregate_metrics(
        *(np.concatenate([b[i] for b in BLOCKS]) for i in range(4)),
        model_name="m",
        level=0.9,
        n_origins=len(BLOCKS),
    )
    total = sum(m.n_observations for m in per)
    assert pooled.n_observations == total
    for name in MEAN_FIELDS:
        weighted = sum(getattr(m, name) * m.n_observations for m in per) / total
        assert getattr(pooled, name) == pytest.approx(weighted, abs=1e-12), (
            f"{name} is not an observation-weighted mean; aggregate it from pooled observations"
        )
        unweighted = sum(getattr(m, name) for m in per) / len(per)
        assert weighted != pytest.approx(unweighted, abs=1e-9), "test data no longer distinguishes the two"


def test_dataset_aggregate_is_the_pooled_mean_not_a_mean_of_means():
    """Unequal lengths and error levels: A contributes 18 observations of zero error, B 2 of large
    error, so weighting by observations differs from weighting by series."""
    series = {
        ("A", "L1"): [5.0] * 14,  # 9 origins, 18 observations, no error
        ("B", "L1"): [0.0, 9.0, 1.0, 8.0, 2.0, 7.0],  # 1 origin, 2 observations, large error
    }
    config = EvaluationConfig(horizon=2, min_train=4)
    result = evaluate_dataset(series, {"m": naive_result}, config)
    per = [r.metrics for r in result.series if r.metrics.model_name == "m"]
    agg = next(a for a in result.aggregate if a.model_name == "m")

    assert agg.n_observations == sum(m.n_observations for m in per)
    assert agg.n_origins == sum(m.n_origins for m in per)
    for name in MEAN_FIELDS:
        weighted = sum(getattr(m, name) * m.n_observations for m in per) / agg.n_observations
        assert getattr(agg, name) == pytest.approx(weighted, abs=1e-12)
        unweighted = sum(getattr(m, name) for m in per) / len(per)
        assert weighted != pytest.approx(unweighted, abs=1e-9), "fixture no longer distinguishes the two"


# ---------------------------------------------------------------- configuration and shape guards


@pytest.mark.parametrize(
    "kwargs",
    [
        {"horizon": 0, "min_train": 5},
        {"horizon": 2, "min_train": 0},
        {"horizon": 2, "min_train": 5, "step": 0},
        {"horizon": 2, "min_train": 5, "level": 0.0},
        {"horizon": 2, "min_train": 5, "level": 1.0},
    ],
)
def test_config_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        EvaluationConfig(**kwargs)


def test_metrics_as_dict_is_the_persisted_shape():
    m = aggregate_metrics([1.0, 2.0], [1.0, 2.0], [0.0, 1.0], [2.0, 3.0], model_name="naive", level=0.9, n_origins=1)
    d = m.as_dict()
    assert d["model_name"] == "naive" and d["n_observations"] == 2 and d["n_origins"] == 1
    assert set(d) == {"model_name", "pinball", "coverage", "mae", "bias", "n_origins", "n_observations", "level"}


@pytest.mark.parametrize(
    "result",
    [
        _fr([1, 2], [0, 0], [2, 2]),  # wrong length for horizon 3
        _fr([1, float("nan"), 1], [0, 0, 0], [2, 2, 2]),  # non-finite
        _fr([-1, 1, 1], [0, 0, 0], [2, 2, 2]),  # negative
        _fr([1, 1, 1], [2, 2, 2], [1, 1, 1]),  # lower above upper
    ],
)
def test_validate_forecast_rejects_bad_results(result):
    with pytest.raises(ValueError):
        _validate_forecast(result, 3)


def test_validate_forecast_accepts_a_well_formed_result():
    _validate_forecast(_fr([1, 1, 1], [0, 0, 0], [2, 2, 2]), 3)


def test_aggregate_rejects_misaligned_or_empty():
    with pytest.raises(ValueError):
        aggregate_metrics([1, 2], [1], [0, 0], [2, 2], model_name="m", level=0.9, n_origins=1)
    with pytest.raises(ValueError):
        aggregate_metrics([], [], [], [], model_name="m", level=0.9, n_origins=1)


def test_aggregate_rejects_zero_origins_and_bad_actuals():
    with pytest.raises(ValueError):
        aggregate_metrics([1], [1], [0], [2], model_name="m", level=0.9, n_origins=0)
    with pytest.raises(ValueError):
        aggregate_metrics([-1], [1], [0], [2], model_name="m", level=0.9, n_origins=1)
    with pytest.raises(ValueError):
        aggregate_metrics([float("nan")], [1], [0], [2], model_name="m", level=0.9, n_origins=1)


def test_evaluate_dataset_requires_at_least_one_series():
    with pytest.raises(ValueError, match="at least one series"):
        evaluate_dataset({}, {}, EvaluationConfig(horizon=2, min_train=5))


# ---------------------------------------------------------------- leakage and reproducibility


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
    # Origins 5 and 7 see identical histories; later origins legitimately see new actuals.
    assert first.n_origins == second.n_origins
    assert first.n_observations == second.n_observations
    assert first.mae != second.mae


def test_aggregate_metrics_is_aligned_and_deterministic():
    result = aggregate_metrics([10, 12], [8, 14], [6, 10], [10, 18], model_name="m", level=0.9, n_origins=1)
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
