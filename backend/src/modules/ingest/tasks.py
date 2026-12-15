# backend/src/modules/ingest/tasks.py
from ...infrastructure.taskiq.worker import default_broker as broker  # verify broker import path

@broker.task
async def nightly_snapshot(tenant_id: str, as_of: str, stock: list[dict]) -> int:
    # `stock` comes from a connector (Phase 4) or the latest imported inventory for the pilot.
    from ...infrastructure.database.session import async_session_maker
    from .service import upsert_snapshot
    n = 0
    async with async_session_maker() as session:
        for row in stock:
            await upsert_snapshot(session, tenant_id, row["sku_id"], row["location_id"], as_of, row["on_hand"])
            n += 1
        await session.commit()
    return n