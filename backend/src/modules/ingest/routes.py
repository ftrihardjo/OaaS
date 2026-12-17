"""CSV-first pilot import and data-quality review routes."""

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Query

from ...infrastructure.auth.deps import CurrentUserDep
from ...infrastructure.dependencies import AsyncSessionDep
from ..planning.dependencies import TenantIdDep
from . import import_service
from .csv_import import ImportKind

router = APIRouter(prefix="/imports", tags=["Imports"])


def _run_payload(run: Any) -> dict[str, Any]:
    return {
        "id": run.id,
        "kind": run.kind,
        "source_name": run.source_name,
        "source_hash": run.source_hash,
        "status": run.status,
        "accepted_count": run.accepted_count,
        "rejected_count": run.rejected_count,
        "created_at": run.created_at,
    }


@router.post("/{kind}", status_code=201, summary="Import a canonical CSV dataset")
async def import_csv(
    kind: ImportKind,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    content: str = Body(..., media_type="text/csv"),
    source_name: str | None = Query(default=None, max_length=255),
) -> dict[str, Any]:
    try:
        run = await import_service.persist_csv_import(
            db, tenant_id, kind=kind, text=content, source_name=source_name
        )
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _run_payload(run)


@router.get("", summary="List CSV import runs")
async def list_imports(
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    runs = await import_service.list_import_runs(db, tenant_id, limit=limit)
    return [_run_payload(run) for run in runs]


@router.get("/{run_id}/rejected", summary="Review rejected CSV rows")
async def rejected_rows(
    run_id: int,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> list[dict[str, Any]]:
    if await import_service.get_import_run(db, tenant_id, run_id) is None:
        raise HTTPException(status_code=404, detail="Import run not found")
    rows = await import_service.list_rejected_rows(db, tenant_id, run_id)
    return [
        {
            "id": row.id,
            "import_run_id": row.import_run_id,
            "line": row.line,
            "message": row.message,
            "raw_row": row.raw_row,
        }
        for row in rows
    ]


@router.post("/{run_id}/apply", summary="Apply a staged import to normalized tables")
async def apply_import(
    run_id: int,
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
) -> dict[str, Any]:
    try:
        run = await import_service.apply_import_run(db, tenant_id, run_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (ValueError, TypeError) as error:
        await db.rollback()
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _run_payload(run)
