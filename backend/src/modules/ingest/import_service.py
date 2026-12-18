"""Application service for the CSV-first pilot import workflow."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, is_dataclass
from datetime import date
from typing import Any, cast
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from ..catalog.models import InventorySnapshot, Location, Sku, Supplier, SupplierSku
from .csv_import import ImportKind, parse_csv
from .models import ImportRejectedRow, ImportRun


class UnsupportedImportKindError(ValueError):
    """Raised when a staging request names no canonical import dataset."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.supported = tuple(item.value for item in ImportKind)
        super().__init__(f"unsupported import kind: {kind!r}")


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
    try:
        import_kind = ImportKind(kind)
    except ValueError as error:
        raise UnsupportedImportKindError(str(kind)) from error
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


async def _find_or_create(session: AsyncSession, model: type, *, defaults: dict[str, Any] | None = None, **filters: Any) -> Any:
    model_type = cast(Any, model)
    row = await session.scalar(select(model_type).where(*(getattr(model_type, key) == value for key, value in filters.items())))
    if row is None:
        tenant_id = filters.pop("tenant_id", None)
        row = model(**filters, **(defaults or {}))
        if tenant_id is not None:
            row.tenant_id = tenant_id
        session.add(row)
        await session.flush()
    return row


async def _apply_locations(session: AsyncSession, tenant_id: UUID, rows: list[dict[str, Any]]) -> int:
    locations: dict[str, Location] = {}
    for row in rows:
        location = await _find_or_create(
            session,
            Location,
            tenant_id=tenant_id,
            code=row["code"],
            defaults={"name": row["name"], "kind": row.get("kind", "warehouse")},
        )
        location.name = row["name"]
        location.kind = row.get("kind", "warehouse")
        locations[location.code] = location
    await session.flush()
    for row in rows:
        parent_code = row.get("parent_code")
        locations[row["code"]].parent_id = locations[parent_code].id if parent_code else None
    return len(rows)


async def _apply_skus(session: AsyncSession, tenant_id: UUID, rows: list[dict[str, Any]]) -> int:
    for row in rows:
        sku = await _find_or_create(
            session,
            Sku,
            tenant_id=tenant_id,
            code=row["sku"],
            defaults={"name": row["sku"], "price": row["price"]},
        )
        sku.name = row["sku"]
        for field in (
            "price",
            "unit_cost",
            "leftover_value",
            "holding_cost",
            "lost_sale_penalty",
            "disposal_cost",
            "discontinued",
        ):
            if field in row:
                setattr(sku, field, row[field])
    return len(rows)


async def _apply_supplier_terms(session: AsyncSession, tenant_id: UUID, rows: list[dict[str, Any]]) -> int:
    for row in rows:
        supplier = await _find_or_create(session, Supplier, tenant_id=tenant_id, code=row["supplier"])
        supplier.name = row["supplier"]
        supplier.payment_term_weeks = row.get("payment_term_weeks", 0)
        if row.get("stated_lead_time_days") is not None:
            supplier.stated_lead_time_days = row["stated_lead_time_days"]
        sku = await session.scalar(select(Sku).where(Sku.tenant_id == tenant_id, Sku.code == row["sku"]))
        if sku is None:
            raise ValueError(f"supplier terms row references unknown SKU: {row['sku']}")
        link = await session.scalar(
            select(SupplierSku).where(
                SupplierSku.tenant_id == tenant_id,
                SupplierSku.sku_id == sku.id,
                SupplierSku.supplier_id == supplier.id,
            )
        )
        if link is None:
            link = SupplierSku(sku_id=sku.id, supplier_id=supplier.id)
            link.tenant_id = tenant_id
            session.add(link)
        link.moq = row.get("moq", 0)
        link.case_pack = row.get("case_pack", 1)
        link.unit_cost = row.get("unit_cost")
        link.stated_lead_time_days = row.get("stated_lead_time_days")
    return len(rows)


async def _apply_inventory(session: AsyncSession, tenant_id: UUID, rows: list[dict[str, Any]]) -> int:
    for row in rows:
        sku = await session.scalar(select(Sku).where(Sku.tenant_id == tenant_id, Sku.code == row["sku"]))
        location = await session.scalar(
            select(Location).where(Location.tenant_id == tenant_id, Location.code == row["location"])
        )
        if sku is None or location is None:
            raise ValueError(f"inventory row references unknown SKU or location: {row['sku']}/{row['location']}")
        as_of = date.fromisoformat(row["as_of"])
        snapshot = await session.scalar(
            select(InventorySnapshot).where(
                InventorySnapshot.tenant_id == tenant_id,
                InventorySnapshot.sku_id == sku.id,
                InventorySnapshot.location_id == location.id,
                InventorySnapshot.as_of == as_of,
            )
        )
        if snapshot is None:
            snapshot = InventorySnapshot(
                sku_id=sku.id,
                location_id=location.id,
                as_of=as_of,
                on_hand=row["on_hand"],
                stockout=row.get("stockout", False),
            )
            snapshot.tenant_id = tenant_id
            session.add(snapshot)
        else:
            snapshot.on_hand = row["on_hand"]
            snapshot.stockout = row.get("stockout", False)
    return len(rows)


_APPLIERS = {
    ImportKind.LOCATIONS: _apply_locations,
    ImportKind.SKUS: _apply_skus,
    ImportKind.SUPPLIER_TERMS: _apply_supplier_terms,
    ImportKind.INVENTORY: _apply_inventory,
}


async def apply_import_run(session: AsyncSession, tenant_id: UUID, run_id: int) -> ImportRun:
    run = await get_import_run(session, tenant_id, run_id)
    if run is None:
        raise LookupError("Import run not found")
    if run.status == "applied":
        return run
    try:
        applier = _APPLIERS[ImportKind(run.kind)]
    except (KeyError, ValueError) as error:
        raise ValueError(f"import kind {run.kind!r} is staged-only until its normalized target is available") from error
    await applier(session, tenant_id, cast(list[dict[str, Any]], run.accepted_rows))
    run.status = "applied"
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


async def list_rejected_rows(
    session: AsyncSession,
    tenant_id: UUID,
    run_id: int | None = None,
    *,
    kind: ImportKind | str | None = None,
    line_min: int | None = None,
    line_max: int | None = None,
    message_contains: str | None = None,
    has_raw_row: bool | None = None,
    offset: int = 0,
    limit: int = 50,
) -> list[ImportRejectedRow]:
    conditions: list[Any] = [ImportRejectedRow.tenant_id == tenant_id]
    if run_id is not None:
        conditions.append(ImportRejectedRow.import_run_id == run_id)
    if kind is not None:
        kind_value = kind.value if isinstance(kind, ImportKind) else kind
        conditions.append(
            ImportRejectedRow.import_run_id.in_(
                select(ImportRun.id).where(ImportRun.tenant_id == tenant_id, ImportRun.kind == kind_value)
            )
        )
    if line_min is not None:
        conditions.append(ImportRejectedRow.line >= line_min)
    if line_max is not None:
        conditions.append(ImportRejectedRow.line <= line_max)
    if message_contains:
        conditions.append(ImportRejectedRow.message.ilike(f"%{message_contains}%"))
    if has_raw_row is True:
        conditions.append(ImportRejectedRow.raw_row.is_not(None))
    elif has_raw_row is False:
        conditions.append(ImportRejectedRow.raw_row.is_(None))
    result = await session.scalars(
        select(ImportRejectedRow)
        .where(*conditions)
        .order_by(ImportRejectedRow.created_at, ImportRejectedRow.line, ImportRejectedRow.id)
        .offset(offset)
        .limit(limit)
    )
    return list(result)
