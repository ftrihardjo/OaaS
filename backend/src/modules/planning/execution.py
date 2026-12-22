"""Application adapter for executing a reviewable replenishment plan.

The engine remains pure. This module is the narrow application boundary that loads canonical
merchant inputs, converts them into engine contracts, runs the solver, and persists the result.
Daily demand history is supplied by the pilot request until the sales-history integration lands.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ...engine.contracts import CashInputs, PriceTier, SkuEconomics, SkuSupply, SupplierTerms
from ...engine.evaluation import EvaluationConfig
from ...engine.explain import explain_action
from ...engine.forecast import ForecastResult, baseline_forecast, naive_reference_forecast
from ...engine.imports import GateResult, gate_sku
from ...engine.ledger import build_ledger
from ...engine.milp.runner import run_solve
from ...engine.options import generate_options
from ...engine.quantile import QuantileFunction
from ...engine.scenarios import generate_scenarios, protection_demand
from ...engine.shadow import simulate_shadow_dataset
from ...engine.synth import lognormal_qf
from ..catalog.models import (
    CashBudget,
    InventorySnapshot,
    Location,
    Sku,
    Supplier,
    SupplierOrderTier,
    SupplierSku,
)
from . import service
from .models import PlanRun
from .schemas import PlanCreateIn


@dataclass(frozen=True)
class _ExecutionInputs:
    location_code: str
    as_of: date
    sku_codes: tuple[str, ...]
    histories: Mapping[str, tuple[float, ...]]
    economics: Mapping[str, SkuEconomics]
    supply: Mapping[str, SkuSupply]
    suppliers: Mapping[str, SupplierTerms]
    forecasts: Mapping[str, ForecastResult]
    gates: Mapping[str, GateResult]
    action_constraints: Mapping[tuple[str, str], tuple[int, int]]
    cash: CashInputs
    horizon_weeks: int
    review_days: int
    scenario_seed: int
    n_scenarios: int
    max_points: int
    solver_time_limit_seconds: float
    solver_hard_timeout_seconds: float | None


def _latest_inventory(rows: list[InventorySnapshot], sku_ids: Mapping[int, str]) -> dict[str, int]:
    latest: dict[str, InventorySnapshot] = {}
    for row in rows:
        code = sku_ids[row.sku_id]
        current = latest.get(code)
        if current is None or row.as_of > current.as_of:
            latest[code] = row
    return {code: int(row.on_hand) for code, row in latest.items()}


async def _load_inputs(session: AsyncSession, tenant_id, request: PlanCreateIn) -> _ExecutionInputs:
    location = await session.scalar(
        select(Location).where(Location.tenant_id == tenant_id, Location.code == request.location_code)
    )
    if location is None:
        raise LookupError(f"location {request.location_code!r} was not found")

    skus = list(
        await session.scalars(select(Sku).where(Sku.tenant_id == tenant_id, Sku.discontinued.is_(False)).order_by(Sku.code))
    )
    if not skus:
        raise ValueError("the tenant has no active SKUs")

    budget = await session.scalar(
        select(CashBudget)
        .where(CashBudget.tenant_id == tenant_id, CashBudget.as_of <= request.as_of)
        .order_by(CashBudget.as_of.desc(), CashBudget.id.desc())
    )
    if budget is None:
        raise LookupError("no cash budget exists on or before the requested as-of date")
    if budget.horizon_weeks < request.horizon_weeks:
        raise ValueError("requested horizon exceeds the latest cash budget horizon")

    inventory_rows = list(
        await session.scalars(
            select(InventorySnapshot).where(
                InventorySnapshot.tenant_id == tenant_id,
                InventorySnapshot.location_id == location.id,
                InventorySnapshot.as_of <= request.as_of,
            )
        )
    )
    sku_ids = {sku.id: sku.code for sku in skus}
    inventory = _latest_inventory([row for row in inventory_rows if row.sku_id in sku_ids], sku_ids)

    suppliers = {
        supplier.id: supplier for supplier in await session.scalars(select(Supplier).where(Supplier.tenant_id == tenant_id))
    }
    supplier_skus = list(await session.scalars(select(SupplierSku).where(SupplierSku.tenant_id == tenant_id)))
    tiers = list(await session.scalars(select(SupplierOrderTier).where(SupplierOrderTier.tenant_id == tenant_id)))
    tiers_by_supplier: dict[int, list[SupplierOrderTier]] = {}
    for tier in tiers:
        tiers_by_supplier.setdefault(tier.supplier_id, []).append(tier)

    supply_rows: dict[str, SupplierSku] = {}
    for assignment in supplier_skus:
        code = sku_ids.get(assignment.sku_id)
        if code is None or assignment.supplier_id not in suppliers:
            continue
        current: SupplierSku | None = supply_rows.get(code)
        if current is None or assignment.is_primary:
            supply_rows[code] = assignment

    missing_history = [sku.code for sku in skus if sku.code not in request.demand_history]
    if missing_history:
        raise ValueError(f"demand_history is missing active SKUs: {', '.join(missing_history)}")

    economics: dict[str, SkuEconomics] = {}
    supply: dict[str, SkuSupply] = {}
    supplier_terms: dict[str, SupplierTerms] = {}
    forecasts: dict[str, ForecastResult] = {}
    gates: dict[str, GateResult] = {}
    constraints: dict[tuple[str, str], tuple[int, int]] = {}

    horizon_days = request.horizon_weeks * 7
    for sku in skus:
        code = sku.code
        row: SupplierSku | None = supply_rows.get(code)
        if row is None:
            raise ValueError(f"SKU {code!r} has no supplier assignment")
        supplier = suppliers[row.supplier_id]
        unit_cost = row.unit_cost if row.unit_cost is not None else sku.unit_cost
        if unit_cost is None or unit_cost <= 0:
            raise ValueError(f"SKU {code!r} has no positive unit cost")
        lead_days = row.stated_lead_time_days or supplier.stated_lead_time_days
        if lead_days is None or lead_days <= 0:
            raise ValueError(f"supplier {supplier.code!r} has no positive lead time")
        tiers_for_supplier = sorted(tiers_by_supplier.get(supplier.id, []), key=lambda item: item.tier)
        price_tiers = tuple(
            [PriceTier(0.0, 0.0)]
            + [PriceTier(float(item.min_qualifying), float(item.unit_discount)) for item in tiers_for_supplier]
        )
        supplier_terms[supplier.code] = SupplierTerms(
            supplier=supplier.code,
            mov=float(supplier.mov),
            fixed_fee=float(supplier.fixed_fee),
            payment_term_weeks=int(supplier.payment_term_weeks),
            tiers=price_tiers,
            lead_time=lognormal_qf(float(lead_days), max(1.0, float(lead_days) * 0.25)),
        )
        on_hand = inventory.get(code, 0)
        economics[code] = SkuEconomics(
            price=float(sku.price),
            unit_cost=float(unit_cost),
            leftover_value=float(sku.leftover_value),
            holding_cost=float(sku.holding_cost),
            lost_sale_penalty=float(sku.lost_sale_penalty),
            disposal_cost=float(sku.disposal_cost),
            inventory_position=float(on_hand),
        )
        supply[code] = SkuSupply(code, supplier.code, int(row.moq), int(row.case_pack))
        constraints[(code, location.code)] = (int(row.moq), int(row.case_pack))
        history = tuple(float(value) for value in request.demand_history[code])
        forecasts[code] = baseline_forecast(history, horizon_days)
        gates[code] = gate_sku(
            history_days=_history_days(history),
            cost=float(unit_cost),
            supplier=supplier.code,
            moq=int(row.moq),
            case_pack=int(row.case_pack),
            lead_time_days=float(lead_days),
            stockout_contaminated=any((request.stockout_flags or {}).get(code, ())),
        )

    inflows = np.asarray(list(budget.inflows)[: request.horizon_weeks], dtype=float)
    payables = np.asarray(list(budget.payables)[: request.horizon_weeks], dtype=float)
    if len(inflows) != request.horizon_weeks or len(payables) != request.horizon_weeks:
        raise ValueError("cash budget inflows and payables do not cover the requested horizon")

    return _ExecutionInputs(
        location_code=location.code,
        as_of=request.as_of,
        sku_codes=tuple(sku.code for sku in skus),
        histories={code: tuple(float(value) for value in request.demand_history[code]) for code in request.demand_history},
        economics=economics,
        supply=supply,
        suppliers=supplier_terms,
        forecasts=forecasts,
        gates=gates,
        action_constraints=constraints,
        cash=CashInputs(float(budget.opening_cash), float(budget.min_balance), inflows, payables),
        horizon_weeks=request.horizon_weeks,
        review_days=request.review_days,
        scenario_seed=request.scenario_seed,
        n_scenarios=request.n_scenarios,
        max_points=request.max_points,
        solver_time_limit_seconds=request.solver_time_limit_seconds,
        solver_hard_timeout_seconds=request.solver_hard_timeout_seconds,
    )


def _run_engine(inputs: _ExecutionInputs):
    demand_qfs = [QuantileFunction.from_samples(inputs.histories[code]) for code in inputs.sku_codes]
    supplier_of = [inputs.supply[code].supplier for code in inputs.sku_codes]
    lead_qfs = {name: terms.require_lead_time() for name, terms in inputs.suppliers.items()}
    horizon_days = inputs.horizon_weeks * 7
    scenarios = generate_scenarios(
        inputs.sku_codes,
        demand_qfs,
        supplier_of,
        lead_qfs,
        horizon=horizon_days,
        n_scenarios=inputs.n_scenarios,
        seed=inputs.scenario_seed,
        review_days=inputs.review_days,
    )
    # E[D] over lead time + review, per SKU. This is what "covers the protection period" means;
    # expected sales of the delivery is a different quantity and is zero for the null option.
    prot = protection_demand(scenarios, inputs.review_days)
    options = generate_options(
        scenarios,
        inputs.economics,
        inputs.supply,
        inputs.suppliers,
        weeks=inputs.horizon_weeks,
        review_days=inputs.review_days,
        max_points=inputs.max_points,
    )
    ledger = build_ledger(inputs.cash)
    plan = run_solve(
        options,
        inputs.suppliers,
        ledger,
        scenarios.weights,
        time_limit=inputs.solver_time_limit_seconds,
        hard_timeout_s=inputs.solver_hard_timeout_seconds,
        scenario_seed=inputs.scenario_seed,
    )
    payment_prices = plan.payment_prices
    explanations = {}
    for code in inputs.sku_codes:
        i = scenarios.index(code)
        sku_options = options[code].options
        selected = plan.chosen.get(code, sku_options[0])
        selected_index = next((index for index, option in enumerate(sku_options) if option is selected), 0)
        null = sku_options[0]
        sell_through = None
        if selected.stock_units > 0 and selected.scenario_sold is not None:
            sell_through = float(np.dot(scenarios.weights, selected.scenario_sold) / selected.stock_units)
        explanations[(code, inputs.location_code)] = explain_action(
            selected,
            null,
            payment_prices=payment_prices,
            reduced_cost=plan.reduced_costs.get((code, selected_index)),
            sell_through=sell_through,
            forecast_method=inputs.forecasts[code].method,
            forecast_fallback=(
                inputs.gates[code].fallback.value
                if not inputs.gates[code].ready
                else "fallback"
                if inputs.forecasts[code].fallback
                else "none"
            ),
            gate_state=inputs.gates[code].state.value,
            gate_reasons=inputs.gates[code].reasons,
            protection_demand=float(np.dot(scenarios.weights, prot[:, i])),
            inventory_position=inputs.economics[code].inventory_position,
        )
    forecast_rows = []
    for code in inputs.sku_codes:
        forecast = inputs.forecasts[code]
        forecast_rows.append(
            {
                "sku_code": code,
                "location_code": inputs.location_code,
                "history_periods": len(inputs.histories[code]),
                "horizon_weeks": inputs.horizon_weeks,
                "method": forecast.method,
                "fallback_state": (
                    inputs.gates[code].state.value
                    if not inputs.gates[code].ready
                    else "fallback"
                    if forecast.fallback
                    else "none"
                ),
                "data_hash": forecast.data_hash,
                "model_version": forecast.model_version,
                "values": [float(np.sum(forecast.point[index : index + 7])) for index in range(0, len(forecast.point), 7)],
                "lower": [float(np.sum(forecast.lower[index : index + 7])) for index in range(0, len(forecast.lower), 7)],
                "upper": [float(np.sum(forecast.upper[index : index + 7])) for index in range(0, len(forecast.upper), 7)],
                "interval_level": 0.9,
                "gate_state": inputs.gates[code].state.value,
                "backtest": {},
            }
        )
    return plan, scenarios, ledger, explanations, forecast_rows


def _run_planning(inputs: _ExecutionInputs):
    """Both CPU-bound halves in one worker thread: the shadow replay and the solve."""
    return _shadow_summary(inputs), _run_engine(inputs)


async def execute_plan(session: AsyncSession, tenant_id, request: PlanCreateIn) -> PlanRun:
    inputs = await _load_inputs(session, tenant_id, request)
    (beats_baseline, baseline_note), engine = await asyncio.to_thread(_run_planning, inputs)
    plan, scenarios, ledger, explanations, forecast_rows = engine
    return await service.persist_plan(
        session,
        tenant_id,
        as_of=inputs.as_of,
        plan=plan,
        scenario_seed=inputs.scenario_seed,
        scenario_fingerprint=scenarios.fingerprint(),
        ledger_capacity=ledger.capacity,
        explanations=explanations,
        forecasts=forecast_rows,
        action_constraints=dict(inputs.action_constraints),
        beats_baseline=beats_baseline,
        baseline_note=baseline_note,
    )


SHADOW_HORIZON_DAYS = 7
SHADOW_MIN_TRAIN_DAYS = 28
SHADOW_STEP_DAYS = 7


def _shadow_summary(inputs: _ExecutionInputs) -> tuple[bool | None, str]:
    """Compare the plan's forecast against a naive reorder rule on the pilot's own history.

    This is a forecast-policy comparison, not the solved plan against the merchant's rule:
    it runs from the inputs alone, before the solve, so two plans with different cash budgets
    or seeds on the same inputs share one verdict. Phase 2's plan-versus-baseline criterion
    needs the selected quantities replayed, which is a separate change.
    Rolling-origin and read-only: at each historical origin both rules order for the coming
    week from the SKU's own stock and economics, and realised contribution decides the
    comparison. A SKU whose history cannot fill a single origin contributes nothing rather
    than a guess, and `None` means no SKU could be compared at all. The note states the
    comparison, so a plan shown as a loss against the rule is a visible trade-off.
    """
    config = EvaluationConfig(
        horizon=SHADOW_HORIZON_DAYS,
        min_train=SHADOW_MIN_TRAIN_DAYS,
        step=SHADOW_STEP_DAYS,
    )
    candidate = ("statistical-baseline-v1", lambda values, horizon: baseline_forecast(values, horizon))
    baseline = ("naive-v1", naive_reference_forecast)
    candidate_total = 0.0
    baseline_total = 0.0
    origins = 0
    for code in inputs.sku_codes:
        econ = inputs.economics[code]
        try:
            rows = simulate_shadow_dataset(
                {(code, inputs.location_code): inputs.histories[code]},
                candidate,
                baseline,
                config,
                initial_inventory=max(0.0, float(econ.inventory_position)),
                unit_cost=float(econ.unit_cost),
                unit_margin=float(econ.unit_margin),
            )[(code, inputs.location_code)]
        except ValueError:
            continue
        candidate_total += sum(row.candidate.contribution for row in rows)
        baseline_total += sum(row.baseline.contribution for row in rows)
        origins += len(rows)
    if origins == 0:
        return None, (
            "No shadow comparison was possible: no SKU had the "
            f"{SHADOW_MIN_TRAIN_DAYS} days of history a {SHADOW_HORIZON_DAYS}-day rolling-origin "
            "evaluation needs. beats_baseline is unset rather than guessed."
        )
    beats = candidate_total >= baseline_total
    note = (
        f"Shadow comparison over {origins} rolling origins: statistical baseline contribution "
        f"{candidate_total:.2f} against the naive reorder rule at {baseline_total:.2f}. "
        "This compares forecast policies on history, not the solved plan against the merchant's rule."
    )
    return beats, note


def _history_days(history: Sequence[float]) -> int:
    """`demand_history` is a DAILY series, oldest first.

    It seeds the daily demand quantile function in `_run_engine`, and `baseline_forecast` output
    is aggregated into weeks in 7-day blocks. Its length is therefore already days; multiplying
    by 7 inflated the history gate sevenfold and let 8 days of data pass a 56-day minimum.
    """
    return len(history)
