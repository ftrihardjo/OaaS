"""Application service for the CSV-first pilot import workflow."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, is_dataclass
from typing import Any, cast
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .csv_import import ImportKind, parse_csv
from .models import ImportRejectedRow, ImportRun


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {key: _jsonable(item) for key, item in asdict(cast(Any, value)).items()}
    if isinstance(value, tuple):
        return [_jsonable(item) for item in value]
    return value


def source_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def persist_csv_import(
    session: AsyncSession,
    tenant_id: UUID,
    *,
    kind: ImportKind | str,
    text: str,
    source_name: str | None = None,
) -> ImportRun:
    import_kind = ImportKind(kind)
    digest = source_hash(text)
    existing = await session.scalar(
        select(ImportRun).where(
            ImportRun.tenant_id == tenant_id,
            ImportRun.kind == import_kind.value,
            ImportRun.source_hash == digest,
        )
    )
    if existing is not None:
        return existing

    accepted, rejected = parse_csv(import_kind, text)
    run = ImportRun(
        kind=import_kind.value,
        source_name=source_name,
        source_hash=digest,
        status="accepted_with_rejections" if rejected and accepted else "rejected" if rejected else "accepted",
        accepted_count=len(accepted),
        rejected_count=len(rejected),
        accepted_rows=[_jsonable(row) for row in accepted],
    )
    run.tenant_id = tenant_id
    session.add(run)
    await session.flush()
    for item in rejected:
        rejected_row = ImportRejectedRow(
            import_run_id=run.id,
            line=item.line,
            message=item.message,
            raw_row=item.raw_row,
        )
        rejected_row.tenant_id = tenant_id
        session.add(rejected_row)
    await session.commit()
    return run


async def get_import_run(session: AsyncSession, tenant_id: UUID, run_id: int) -> ImportRun | None:
    return cast(
        ImportRun | None,
        await session.scalar(select(ImportRun).where(ImportRun.tenant_id == tenant_id, ImportRun.id == run_id)),
    )


async def list_import_runs(session: AsyncSession, tenant_id: UUID, *, limit: int = 50) -> list[ImportRun]:
    result = await session.scalars(
        select(ImportRun)
        .where(ImportRun.tenant_id == tenant_id)
        .order_by(ImportRun.created_at.desc(), ImportRun.id.desc())
        .limit(limit)
    )
    return list(result)


async def list_rejected_rows(session: AsyncSession, tenant_id: UUID, run_id: int) -> list[ImportRejectedRow]:
    result = await session.scalars(
        select(ImportRejectedRow)
        .where(ImportRejectedRow.tenant_id == tenant_id, ImportRejectedRow.import_run_id == run_id)
        .order_by(ImportRejectedRow.line, ImportRejectedRow.id)
    )
    return list(result)
