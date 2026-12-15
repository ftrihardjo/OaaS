# backend/src/modules/ingest/service.py
from sqlalchemy.dialects.postgresql import insert
from .models import InventorySnapshot  # catalog models live in catalog; import accordingly

async def upsert_snapshot(session, tenant_id, sku_id, location_id, as_of, on_hand):
    stmt = insert(InventorySnapshot).values(
        tenant_id=tenant_id, sku_id=sku_id, location_id=location_id,
        as_of=as_of, on_hand=on_hand, stockout=on_hand <= 0,
    )
    stmt = stmt.on_conflict_do_update(
        constraint="uq_inventory_snapshots_tenant_id",
        set_={"on_hand": stmt.excluded.on_hand, "stockout": stmt.excluded.stockout},
    )
    await session.execute(stmt)