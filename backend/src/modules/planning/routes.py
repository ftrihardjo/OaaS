from typing import Annotated, Any, cast

from fastapi import APIRouter, HTTPException, Path
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastcrud import PaginatedListResponse, compute_offset, paginated_response

from ...infrastructure.auth.deps import CurrentUserDep
from ...infrastructure.dependencies import AsyncSessionDep
from ..common.pagination import MAX_INTEGER_ID, ItemsPerPageDep, PageDep
from . import service
from .dependencies import TenantIdDep
from .execution import execute_plan
from .schemas import (
    ApproveActionIn,
    DecisionIn,
    EditActionIn,
    ForecastArtifactRead,
    PlanActionRead,
    PlanCreateIn,
    PlanRunRead,
    RejectActionIn,
)
from .ui import render_review_page

router = APIRouter(prefix="/plans", tags=["Plans"])

PlanRunIdDep = Annotated[int, Path(ge=1, le=MAX_INTEGER_ID, description="Plan run ID")]
ActionIdDep = Annotated[int, Path(ge=1, le=MAX_INTEGER_ID, description="Plan action ID")]


@router.post(
    "",
    response_model=PlanRunRead,
    status_code=201,
    summary="Execute a weekly replenishment plan",
    description=(
        "Loads tenant-scoped catalog, supplier, inventory and cash inputs, combines them with "
        "the supplied pilot demand history, runs the forecast/scenario/MILP pipeline, and "
        "persists a proposed review queue. No purchase order is created or sent."
    ),
    responses={
        404: {"description": "Location or cash budget not found"},
        422: {"description": "Canonical planning inputs are incomplete or invalid"},
    },
)
async def create_plan(
    values: PlanCreateIn,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict:
    try:
        run = await execute_plan(db, tenant_id, values)
        return cast(dict[str, Any], run)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get(
    "",
    response_model=PaginatedListResponse[PlanRunRead],
    summary="List plan runs",
    responses={401: {"description": "Not authenticated"}, 403: {"description": "No tenant bound"}},
)
async def list_plan_runs(
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    page: PageDep = 1,
    items_per_page: ItemsPerPageDep = 10,
) -> dict:
    runs = await service.list_runs(db, tenant_id, offset=compute_offset(page, items_per_page), limit=items_per_page)
    return paginated_response(crud_data=cast(Any, runs), page=page, items_per_page=items_per_page)


@router.get(
    "/{plan_run_id}",
    response_model=PlanRunRead,
    summary="Get a plan run",
    responses={404: {"description": "Plan run not found"}},
)
async def get_plan_run(
    plan_run_id: PlanRunIdDep,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict:
    run = await service.get_run(db, tenant_id, plan_run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Plan run not found")
    return cast(dict[str, Any], run)


@router.get(
    "/{plan_run_id}/actions",
    response_model=PaginatedListResponse[PlanActionRead],
    summary="The action queue, including SKUs routed to review",
    description=(
        "Every SKU-location in the run, not only the ones with an order. A gate-blocked SKU "
        "carries its gate_state and reasons so 'no order needed' is never confused with "
        "'we could not price this item'."
    ),
)
async def list_plan_actions(
    plan_run_id: PlanRunIdDep,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    page: PageDep = 1,
    items_per_page: ItemsPerPageDep = 50,
) -> dict:
    if await service.get_run(db, tenant_id, plan_run_id) is None:
        raise HTTPException(status_code=404, detail="Plan run not found")
    actions = await service.list_actions(
        db, tenant_id, plan_run_id, offset=compute_offset(page, items_per_page), limit=items_per_page
    )
    return paginated_response(crud_data=cast(Any, actions), page=page, items_per_page=items_per_page)


@router.get(
    "/{plan_run_id}/forecasts",
    response_model=PaginatedListResponse[ForecastArtifactRead],
    summary="Forecast artifacts behind the run",
    description=(
        "Method, fallback state, data hash and model version per SKU-location. Intervals are "
        "labelled as a historical uncertainty range; coverage is measured in backtests, not promised."
    ),
)
async def list_plan_forecasts(
    plan_run_id: PlanRunIdDep,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    page: PageDep = 1,
    items_per_page: ItemsPerPageDep = 50,
) -> dict:
    if await service.get_run(db, tenant_id, plan_run_id) is None:
        raise HTTPException(status_code=404, detail="Plan run not found")
    forecasts = await service.list_forecasts(
        db, tenant_id, plan_run_id, offset=compute_offset(page, items_per_page), limit=items_per_page
    )
    return paginated_response(crud_data=cast(Any, forecasts), page=page, items_per_page=items_per_page)


@router.get(
    "/{plan_run_id}/review",
    response_class=HTMLResponse,
    summary="Open the merchant review page for a plan",
    responses={404: {"description": "Plan run not found"}},
)
async def review_plan_page(
    plan_run_id: PlanRunIdDep,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> HTMLResponse:
    run = await service.get_run(db, tenant_id, plan_run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Plan run not found")
    actions = await service.list_actions(db, tenant_id, plan_run_id, offset=0, limit=1000)
    return HTMLResponse(
        render_review_page(run, actions, tenant_id),
        headers={
            "Cache-Control": "no-store",
            "Pragma": "no-cache",
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "same-origin",
            "Content-Security-Policy": (
                "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; "
                "script-src 'unsafe-inline'; base-uri 'none'; frame-ancestors 'none'"
            ),
        },
    )


@router.post(
    "/{plan_run_id}/actions/{action_id}/decision",
    response_model=PlanActionRead,
    summary="Approve, edit or reject an action",
    responses={
        404: {"description": "Action not found in this run"},
        422: {"description": "Illegal edit (MOQ/case pack) or missing reason"},
    },
)
async def decide_plan_action(
    plan_run_id: PlanRunIdDep,
    action_id: ActionIdDep,
    values: DecisionIn,
    db: AsyncSessionDep,
    principal: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict:
    try:
        return cast(
            dict[str, Any],
            await service.decide_action(
                db,
                tenant_id,
                action_id,
                plan_run_id=plan_run_id,
                decision=values.decision,
                actor=str(getattr(principal, "id", "user")),
                qty=values.qty,
                reason=values.reason,
            ),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _apply_decision(
    db: AsyncSessionDep,
    tenant_id,
    principal,
    *,
    plan_run_id: int,
    action_id: int,
    decision: str,
    qty: int | None = None,
    reason: str | None = None,
) -> dict:
    try:
        return cast(
            dict[str, Any],
            await service.decide_action(
                db,
                tenant_id,
                action_id,
                plan_run_id=plan_run_id,
                decision=decision,
                actor=str(getattr(principal, "id", "user")),
                qty=qty,
                reason=reason,
            ),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/{plan_run_id}/actions/{action_id}/approve",
    response_model=PlanActionRead,
    summary="Approve the solver quantity for an action",
)
async def approve_plan_action(
    plan_run_id: PlanRunIdDep,
    action_id: ActionIdDep,
    _: ApproveActionIn,
    db: AsyncSessionDep,
    principal: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict:
    return await _apply_decision(db, tenant_id, principal, plan_run_id=plan_run_id, action_id=action_id, decision="approve")


@router.post(
    "/{plan_run_id}/actions/{action_id}/edit",
    response_model=PlanActionRead,
    summary="Approve a merchant-edited action quantity",
)
async def edit_plan_action(
    plan_run_id: PlanRunIdDep,
    action_id: ActionIdDep,
    values: EditActionIn,
    db: AsyncSessionDep,
    principal: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict:
    return await _apply_decision(
        db,
        tenant_id,
        principal,
        plan_run_id=plan_run_id,
        action_id=action_id,
        decision="edit",
        qty=values.qty,
    )


@router.post(
    "/{plan_run_id}/actions/{action_id}/reject",
    response_model=PlanActionRead,
    summary="Reject an action with a merchant reason",
)
async def reject_plan_action(
    plan_run_id: PlanRunIdDep,
    action_id: ActionIdDep,
    values: RejectActionIn,
    db: AsyncSessionDep,
    principal: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict:
    return await _apply_decision(
        db,
        tenant_id,
        principal,
        plan_run_id=plan_run_id,
        action_id=action_id,
        decision="reject",
        reason=values.reason,
    )


@router.get(
    "/{plan_run_id}/export.csv",
    response_class=PlainTextResponse,
    summary="Export approved purchase orders as CSV",
    responses={404: {"description": "Plan run not found"}},
)
async def export_plan_csv(
    plan_run_id: PlanRunIdDep,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> PlainTextResponse:
    if await service.get_run(db, tenant_id, plan_run_id) is None:
        raise HTTPException(status_code=404, detail="Plan run not found")
    csv_text = await service.export_plan(db, tenant_id, plan_run_id)
    return PlainTextResponse(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="plan-{plan_run_id}-po.csv"'},
    )
