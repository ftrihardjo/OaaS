"""Persistence helpers for canonical inventory snapshots."""

from __future__ import annotations

from datetime import date
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..catalog.models import InventorySnapshot


async def set_tenant_context(session: AsyncSession, tenant_id: str) -> None:
    """Set the transaction-local tenant used by PostgreSQL row-level security."""
    await session.execute(
        text("SELECT set_config('app.tenant_id', :tenant_id, true)"),
        {"tenant_id": str(tenant_id)},
    )


async def upsert_snapshot(
    session: AsyncSession,
    tenant_id: str,
    sku_id: int,
    location_id: int,
    as_of: date,
    on_hand: int,
) -> None:
    """Upsert one nightly snapshot without allowing a tenant to cross its RLS boundary."""
    if on_hand < 0:
        raise ValueError("on_hand must be non-negative")
    tenant_uuid = UUID(str(tenant_id))

    stmt = insert(InventorySnapshot).values(
        tenant_id=tenant_uuid,
        sku_id=sku_id,
        location_id=location_id,
        as_of=as_of,
        on_hand=on_hand,
        stockout=on_hand <= 0,
    )
    stmt = stmt.on_conflict_do_update(
        constraint="uq_inventory_snapshots_tenant_id",
        set_={
            "on_hand": stmt.excluded.on_hand,
            "stockout": stmt.excluded.stockout,
        },
    )
    await session.execute(stmt)
