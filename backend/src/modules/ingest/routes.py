"""CSV-first pilot import and data-quality review routes."""

from typing import Any

from fastapi import APIRouter, Body, HTTPException, Path, Query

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
    kind: str,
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
    except import_service.UnsupportedImportKindError as error:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "unsupported_import_kind",
                "message": str(error),
                "kind": error.kind,
                "supported_kinds": list(error.supported),
            },
        ) from error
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
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    run_id: int = Path(..., ge=1, le=2_147_483_647),
    line_min: int | None = Query(default=None, ge=1),
    line_max: int | None = Query(default=None, ge=1),
    message_contains: str | None = Query(default=None, min_length=1, max_length=200),
    has_raw_row: bool | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    if line_min is not None and line_max is not None and line_min > line_max:
        raise HTTPException(status_code=422, detail="line_min must not exceed line_max")
    if await import_service.get_import_run(db, tenant_id, run_id) is None:
        raise HTTPException(status_code=404, detail="Import run not found")
    rows = await import_service.list_rejected_rows(
        db,
        tenant_id,
        run_id,
        line_min=line_min,
        line_max=line_max,
        message_contains=message_contains,
        has_raw_row=has_raw_row,
        offset=offset,
        limit=limit,
    )
    return [_rejected_payload(row) for row in rows]


def _rejected_payload(row: Any) -> dict[str, Any]:
    return {
        "id": row.id,
        "import_run_id": row.import_run_id,
        "line": row.line,
        "message": row.message,
        "raw_row": row.raw_row,
    }


@router.get("/rejected", summary="Query rejected rows across staged imports")
async def rejected_rows_query(
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    kind: str | None = Query(default=None),
    line_min: int | None = Query(default=None, ge=1),
    line_max: int | None = Query(default=None, ge=1),
    message_contains: str | None = Query(default=None, min_length=1, max_length=200),
    has_raw_row: bool | None = Query(default=None),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=50, ge=1, le=200),
) -> list[dict[str, Any]]:
    if line_min is not None and line_max is not None and line_min > line_max:
        raise HTTPException(status_code=422, detail="line_min must not exceed line_max")
    if kind is not None and kind not in {item.value for item in ImportKind}:
        raise HTTPException(status_code=422, detail={"code": "unsupported_import_kind", "kind": kind})
    rows = await import_service.list_rejected_rows(
        db,
        tenant_id,
        kind=kind,
        line_min=line_min,
        line_max=line_max,
        message_contains=message_contains,
        has_raw_row=has_raw_row,
        offset=offset,
        limit=limit,
    )
    return [_rejected_payload(row) for row in rows]


@router.post("/{run_id}/apply", summary="Apply a staged import to normalized tables")
async def apply_import(
    db: AsyncSessionDep,
    _: CurrentUserDep,
    tenant_id: TenantIdDep,
    run_id: int = Path(..., ge=1, le=2_147_483_647),
) -> dict[str, Any]:
    try:
        run = await import_service.apply_import_run(db, tenant_id, run_id)
    except LookupError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (ValueError, TypeError) as error:
        await db.rollback()
        raise HTTPException(status_code=422, detail=str(error)) from error
    return _run_payload(run)
