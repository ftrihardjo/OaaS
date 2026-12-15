"""Background jobs for inventory ingestion."""

from __future__ import annotations

from datetime import date

from ...infrastructure.database.session import get_session_factory
from ...infrastructure.taskiq.brokers import default_broker as broker
from .service import set_tenant_context, upsert_snapshot


@broker.task
async def nightly_snapshot(tenant_id: str, as_of: str, stock: list[dict[str, int]]) -> int:
    """Persist a connector snapshot in one tenant-scoped transaction."""
    snapshot_date = date.fromisoformat(as_of)
    session_factory = get_session_factory()
    async with session_factory.begin() as session:
        await set_tenant_context(session, tenant_id)
        for row in stock:
            await upsert_snapshot(
                session,
                tenant_id,
                row["sku_id"],
                row["location_id"],
                snapshot_date,
                row["on_hand"],
            )
    return len(stock)
