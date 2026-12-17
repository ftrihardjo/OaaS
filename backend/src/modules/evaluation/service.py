"""Application service for bounded, read-only forecast backtests."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ...engine.evaluation import EvaluationConfig, ForecastFn, evaluate_dataset, evaluation_input_hash
from ...engine.forecast import ForecastResult, baseline_forecast, naive_forecast
from ...engine.shadow import simulate_shadow_dataset
from .models import EvaluationMetric, EvaluationRun, ShadowPlanComparison

MAX_SERIES = 500
MAX_PERIODS = 10_000


def _naive_with_interval(values, horizon: int, *, level: float = 0.9) -> ForecastResult:
    """Use the naive point forecast with a conservative baseline interval."""
    baseline = baseline_forecast(values, horizon, level=level)
    point = naive_forecast(values, horizon)
    width = np_max_nonnegative(baseline.upper - baseline.point)
    return replace(baseline, point=point, lower=(point - width).clip(min=0), upper=point + width, method="naive")


def np_max_nonnegative(values) -> float:
    # Kept local to avoid making the application service depend on NumPy directly.
    return max(0.0, *(float(value) for value in values))


def default_forecasts(level: float) -> dict[str, ForecastFn]:
    return {
        "statistical-baseline-v1": lambda values, horizon: baseline_forecast(values, horizon, level=level),
        "naive-v1": lambda values, horizon: _naive_with_interval(values, horizon, level=level),
    }


def _request_hash(
    series: Mapping[tuple[str, str], Sequence[float]],
    config: EvaluationConfig,
    model_names: Sequence[str],
) -> str:
    return evaluation_input_hash(series, config, model_names)


class EvaluationService:
    """Runs only bounded, read-only evaluations supplied by the pilot adapter."""

    async def run_backtest(
        self,
        session: AsyncSession,
        tenant_id: UUID,
        *,
        request_key: str,
        as_of: date,
        series: Mapping[tuple[str, str], Sequence[float]],
        horizon: int,
        min_train: int,
        step: int = 1,
        level: float = 0.9,
        forecasts: Mapping[str, ForecastFn] | None = None,
    ) -> EvaluationRun:
        if not request_key or len(request_key) > 128:
            raise ValueError("request_key must be non-empty and at most 128 characters")
        if not series or len(series) > MAX_SERIES:
            raise ValueError(f"series count must be between 1 and {MAX_SERIES}")
        if any(len(values) > MAX_PERIODS for values in series.values()):
            raise ValueError(f"each series may contain at most {MAX_PERIODS} periods")
        config = EvaluationConfig(horizon=horizon, min_train=min_train, step=step, level=level)
        model_map = forecasts or default_forecasts(level)
        if len(model_map) < 2:
            raise ValueError("at least two forecast models are required for shadow comparison")
        input_hash = _request_hash(series, config, tuple(model_map))
        existing = await session.scalar(
            select(EvaluationRun).where(
                EvaluationRun.tenant_id == tenant_id,
                EvaluationRun.input_hash == input_hash,
                EvaluationRun.request_key == request_key,
            )
        )
        if existing is not None:
            return existing

        model_version = ",".join(sorted(model_map))
        baseline_version = "naive-v1"
        try:
            result = evaluate_dataset(series, model_map, config)
        except (ValueError, TypeError) as exc:
            run = EvaluationRun(
                request_key=request_key,
                as_of=as_of,
                status="failed",
                input_hash=input_hash,
                model_version=model_version,
                baseline_version=baseline_version,
                horizon=horizon,
                min_train=min_train,
                step=step,
                level=level,
                series_count=len(series),
                diagnostics={"reason": "evaluation_error"},
                error_message=str(exc),
            )
            run.tenant_id = tenant_id
            session.add(run)
            await self._commit_idempotently(session, run, tenant_id, input_hash, request_key)
            return run

        run = EvaluationRun(
            request_key=request_key,
            as_of=as_of,
            status="completed",
            input_hash=result.input_hash,
            model_version=model_version,
            baseline_version=baseline_version,
            horizon=horizon,
            min_train=min_train,
            step=step,
            level=level,
            series_count=len(series),
            diagnostics={"aggregate": [metric.as_dict() for metric in result.aggregate]},
        )
        run.tenant_id = tenant_id
        session.add(run)
        await session.flush()
        for item in result.series:
            metric = item.metrics
            metric_row = EvaluationMetric(
                    evaluation_run_id=run.id,
                    sku_code=item.sku_code,
                    location_code=item.location_code,
                    model_name=metric.model_name,
                    pinball=metric.pinball,
                    coverage=metric.coverage,
                    mae=metric.mae,
                    bias=metric.bias,
                    n_origins=metric.n_origins,
                    n_observations=metric.n_observations,
                    level=metric.level,
            )
            metric_row.tenant_id = tenant_id
            session.add(metric_row)
        candidate_name = "statistical-baseline-v1" if "statistical-baseline-v1" in model_map else sorted(model_map)[0]
        baseline_name = "naive-v1" if "naive-v1" in model_map else next(
            name for name in sorted(model_map) if name != candidate_name
        )
        shadow_rows = simulate_shadow_dataset(
            dict(series),
            (candidate_name, model_map[candidate_name]),
            (baseline_name, model_map[baseline_name]),
            config,
        )
        shadow_count = 0
        for (sku_code, location_code), comparisons in shadow_rows.items():
            for comparison in comparisons:
                shadow = ShadowPlanComparison(
                    evaluation_run_id=run.id,
                    cutoff=as_of + timedelta(days=7 * comparison.origin),
                    sku_code=sku_code,
                    location_code=location_code,
                    status="completed",
                    model_name=comparison.candidate_model,
                    baseline_name=comparison.baseline_model,
                    metrics=comparison.as_dict(),
                    diagnostics={"input_hash": result.input_hash, "read_only": True},
                )
                shadow.tenant_id = tenant_id
                session.add(shadow)
                shadow_count += 1
        run.diagnostics = {
            **run.diagnostics,
            "shadow_comparisons": shadow_count,
            "shadow_candidate": candidate_name,
            "shadow_baseline": baseline_name,
        }
        await self._commit_idempotently(session, run, tenant_id, result.input_hash, request_key)
        return run

    @staticmethod
    async def _commit_idempotently(
        session: AsyncSession,
        run: EvaluationRun,
        tenant_id: UUID,
        input_hash: str,
        request_key: str,
    ) -> None:
        try:
            await session.commit()
        except IntegrityError:
            await session.rollback()
            existing = await session.scalar(
                select(EvaluationRun).where(
                    EvaluationRun.tenant_id == tenant_id,
                    EvaluationRun.input_hash == input_hash,
                    EvaluationRun.request_key == request_key,
                )
            )
            if existing is None:
                raise
            # Copy the database identity/state into the caller's object so callers
            # receive the canonical idempotent result.
            run.id = existing.id
            run.status = existing.status


service = EvaluationService()
