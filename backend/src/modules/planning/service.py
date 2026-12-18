"""Persist a solved plan, review it, and export it. Idempotent on (inputs, seed, model version)."""

from __future__ import annotations

import uuid as uuid_pkg
from dataclasses import asdict
from datetime import date
from typing import cast

from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from .export import purchase_order_csv
from .models import ForecastArtifact, PlanAction, PlanAuditEvent, PlanRun

REVIEW_STATES = frozenset({"proposed", "approved", "edited", "rejected"})
DECISIONS = frozenset({"approve", "edit", "reject"})


async def persist_plan(
    session: AsyncSession,
    tenant_id: uuid_pkg.UUID,
    *,
    as_of: date,
    plan,  # engine PlanResult
    scenario_seed: int,
    scenario_fingerprint: str,
    ledger_capacity,
    explanations: dict,  # (sku, location) -> ActionExplanation
    forecasts: list[dict],  # one per SKU-location, keys matching ForecastArtifact
    action_constraints: dict[tuple[str, str], tuple[int, int]] | None = None,
    beats_baseline: bool | None = None,
    baseline_note: str | None = None,
) -> PlanRun:
    existing = await session.scalar(
        select(PlanRun).where(
            PlanRun.tenant_id == tenant_id,
            PlanRun.input_hash == plan.input_hash,
            PlanRun.scenario_seed == scenario_seed,
            PlanRun.model_version == plan.model_version,
        )
    )
    if existing is not None:
        return existing  # same inputs + seed + model is the same plan

    run = PlanRun(
        as_of=as_of,
        horizon_weeks=len(ledger_capacity),
        status=plan.status.value,
        input_hash=plan.input_hash,
        model_version=plan.model_version,
        scenario_seed=scenario_seed,
        scenario_fingerprint=scenario_fingerprint,
        objective=plan.objective,
        best_bound=plan.best_bound,
        lp_objective=plan.lp_objective,
        gap=plan.gap,
        solver_seconds=plan.solver_seconds,
        wall_seconds=plan.wall_seconds,
        beats_baseline=beats_baseline,
        baseline_note=baseline_note,
        cash_duals=[] if plan.cash_duals is None else [float(x) for x in plan.cash_duals],
        payment_prices=[] if plan.payment_prices is None else [float(x) for x in plan.payment_prices],
        ledger_capacity=[float(x) for x in ledger_capacity],
        diagnostics=list(plan.diagnostics),
    )
    run.tenant_id = tenant_id
    session.add(run)
    await session.flush()

    for (sku, location), exp in explanations.items():
        option = plan.chosen[sku]
        moq, case_pack = (action_constraints or {}).get((sku, location), (0, 1))
        action = PlanAction(
            plan_run_id=run.id,
            sku_code=sku,
            location_code=location,
            kind=str(option.kind),
            qty=int(option.qty),
            value=float(option.value),
            service_level=float(option.service_level),
            supplier_code=option.supplier,
            tier=option.tier,
            moq=moq,
            case_pack=case_pack,
            cash_by_week=[float(x) for x in option.cash],
            spend=float(option.spend),
            qual=float(option.qual),
            vol=float(option.vol),
            expected_waste=float(option.expected_waste),
            sell_through=exp.sell_through,
            reduced_cost=exp.reduced_cost,
            is_no_order=exp.is_no_order,
            gate_state=exp.gate_state,
            explanation=asdict(exp),
        )
        action.tenant_id = tenant_id
        session.add(action)

    for f in forecasts:
        artifact = ForecastArtifact(plan_run_id=run.id, **f)
        artifact.tenant_id = tenant_id
        session.add(artifact)

    event = PlanAuditEvent(
        plan_run_id=run.id, event="created", actor="system", payload={"status": run.status, "actions": len(explanations)}
    )
    event.tenant_id = tenant_id
    session.add(event)
    await session.commit()
    return run


def validate_edited_qty(qty: int, *, moq: int, case_pack: int) -> None:
    """An edit must still be a legal order. It also voids the solve's optimality/feasibility claim."""
    if qty < 0:
        raise ValueError("quantity must be non-negative")
    if qty == 0:
        return
    if case_pack < 1 or qty % case_pack:
        raise ValueError("quantity must be a whole number of case packs")
    if qty < moq:
        raise ValueError("quantity is below the supplier MOQ")


def validate_review_decision(row, decision: str) -> None:
    """Validate that a persisted action can receive a merchant decision.

    Gate-blocked actions remain visible in the queue for explanation, but cannot be
    converted into an order through approval or editing. Rejected actions may be
    reconsidered while the run remains under review.
    """
    if row.review_state not in REVIEW_STATES:
        raise ValueError(f"unknown review state: {row.review_state}")
    if decision not in DECISIONS:
        raise ValueError("decision must be approve, edit or reject")
    if decision in {"approve", "edit"} and row.gate_state != "ready":
        raise ValueError(f"cannot {decision} an action with gate state {row.gate_state}")


async def decide_action(
    session: AsyncSession,
    tenant_id: uuid_pkg.UUID,
    action_id: int,
    *,
    plan_run_id: int,
    decision: str,
    actor: str,
    qty: int | None = None,
    reason: str | None = None,
) -> PlanAction:
    row = await session.get(PlanAction, action_id, with_for_update=True)
    if row is None or row.tenant_id != tenant_id or row.plan_run_id != plan_run_id:
        raise LookupError("action not found")
    validate_review_decision(row, decision)
    if decision == "approve":
        row.review_state = "approved"
        row.edited_qty = None
        row.rejection_reason = None
    elif decision == "edit":
        if qty is None:
            raise ValueError("an edit needs a quantity")
        validate_edited_qty(qty, moq=row.moq, case_pack=row.case_pack)
        row.review_state, row.edited_qty, row.rejection_reason = "edited", qty, None
    elif decision == "reject":
        if not reason:
            raise ValueError("a rejection needs a reason")
        row.review_state, row.edited_qty, row.rejection_reason = "rejected", None, reason.strip()
    event = PlanAuditEvent(
        plan_run_id=row.plan_run_id, event=decision, actor=actor, action_id=row.id, payload={"qty": qty, "reason": reason}
    )
    event.tenant_id = tenant_id
    session.add(event)
    await session.commit()
    return row


async def export_plan(session: AsyncSession, tenant_id: uuid_pkg.UUID, plan_run_id: int) -> str:
    rows = (
        await session.scalars(
            select(PlanAction).where(PlanAction.tenant_id == tenant_id, PlanAction.plan_run_id == plan_run_id)
        )
    ).all()
    export_rows = []
    for row in rows:
        quantity = row.edited_qty if row.edited_qty is not None else row.qty
        unit_cost = float(row.spend) / row.qty if row.qty else 0.0
        export_rows.append(
            {
                "supplier": row.supplier_code,
                "sku": row.sku_code,
                "location": row.location_code,
                "qty": quantity,
                "tier": row.tier,
                # A merchant edit is not re-solved in P0. Preserve the
                # solver unit economics and recompute the operational line.
                "spend": unit_cost * quantity,
                "cash_by_week": row.cash_by_week,
                "is_no_order": row.is_no_order or row.review_state not in {"approved", "edited"},
            }
        )
    return purchase_order_csv(export_rows)


async def list_runs(session: AsyncSession, tenant_id: uuid_pkg.UUID, *, offset: int, limit: int) -> list[PlanRun]:
    result = await session.scalars(
        select(PlanRun)
        .where(PlanRun.tenant_id == tenant_id)
        .order_by(desc(PlanRun.created_at), desc(PlanRun.id))
        .offset(offset)
        .limit(limit)
    )
    return list(result)


async def get_run(session: AsyncSession, tenant_id: uuid_pkg.UUID, plan_run_id: int) -> PlanRun | None:
    return cast(
        PlanRun | None,
        await session.scalar(select(PlanRun).where(PlanRun.tenant_id == tenant_id, PlanRun.id == plan_run_id)),
    )


async def list_actions(
    session: AsyncSession,
    tenant_id: uuid_pkg.UUID,
    plan_run_id: int,
    *,
    offset: int,
    limit: int,
) -> list[PlanAction]:
    result = await session.scalars(
        select(PlanAction)
        .where(PlanAction.tenant_id == tenant_id, PlanAction.plan_run_id == plan_run_id)
        .order_by(PlanAction.gate_state.desc(), PlanAction.review_state, PlanAction.sku_code)
        .offset(offset)
        .limit(limit)
    )
    return list(result)


async def list_forecasts(
    session: AsyncSession,
    tenant_id: uuid_pkg.UUID,
    plan_run_id: int,
    *,
    offset: int,
    limit: int,
) -> list[ForecastArtifact]:
    result = await session.scalars(
        select(ForecastArtifact)
        .where(ForecastArtifact.tenant_id == tenant_id, ForecastArtifact.plan_run_id == plan_run_id)
        .order_by(ForecastArtifact.sku_code, ForecastArtifact.location_code)
        .offset(offset)
        .limit(limit)
    )
    return list(result)
