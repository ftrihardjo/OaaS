from datetime import date
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from src.modules.ingest.service import set_tenant_context, upsert_snapshot


@pytest.mark.asyncio
async def test_set_tenant_context_uses_transaction_local_setting():
    session = AsyncMock()

    await set_tenant_context(session, "11111111-1111-1111-1111-111111111111")

    statement, params = session.execute.await_args.args
    assert "set_config('app.tenant_id'" in str(statement)
    assert params == {"tenant_id": "11111111-1111-1111-1111-111111111111"}


@pytest.mark.asyncio
async def test_upsert_snapshot_normalizes_uuid_and_marks_stockout():
    session = AsyncMock()

    await upsert_snapshot(
        session,
        "11111111-1111-1111-1111-111111111111",
        sku_id=7,
        location_id=3,
        as_of=date(2026, 12, 15),
        on_hand=0,
    )

    statement = session.execute.await_args.args[0]
    assert UUID("11111111-1111-1111-1111-111111111111") in statement.compile().params.values()
    assert statement.compile().params["stockout"] is True


@pytest.mark.asyncio
async def test_upsert_snapshot_rejects_negative_inventory_before_sql():
    with pytest.raises(ValueError, match="non-negative"):
        await upsert_snapshot(AsyncMock(), "11111111-1111-1111-1111-111111111111", 1, 1, date.today(), -1)
