from datetime import date
from unittest.mock import AsyncMock
from uuid import UUID

import pytest

from src.modules.ingest.csv_import import ImportKind
from src.modules.ingest.import_service import (
    UnsupportedImportKindError,
    list_rejected_rows,
    persist_csv_import,
)
from src.modules.ingest.service import set_tenant_context, upsert_snapshot


class _ImportSession:
    def __init__(self, existing=None):
        self.existing = existing
        self.added = []
        self.commits = 0

    async def scalar(self, _statement):
        return self.existing

    def add(self, value):
        self.added.append(value)

    async def flush(self):
        self.added[0].id = 42

    async def commit(self):
        self.commits += 1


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


@pytest.mark.asyncio
async def test_persist_csv_import_stages_valid_rows_and_rejected_rows():
    session = _ImportSession()
    run = await persist_csv_import(
        session,
        UUID("11111111-1111-1111-1111-111111111111"),
        kind="demand_history",
        text="sku,location,as_of,demand\nA,L1,2026-12-16,3\nB,L1,not-a-date,2\n",
        source_name="demand.csv",
    )

    assert run.id == 42
    assert run.accepted_count == 1 and run.rejected_count == 1
    assert run.status == "accepted_with_rejections"
    assert session.commits == 1
    assert len(session.added) == 2
    assert session.added[1].raw_row["sku"] == "B"


@pytest.mark.asyncio
async def test_persist_csv_import_is_idempotent_for_same_source_hash():
    existing = object()
    session = _ImportSession(existing=existing)

    result = await persist_csv_import(
        session,
        UUID("11111111-1111-1111-1111-111111111111"),
        kind="locations",
        text="code,name\nL1,Main\n",
    )

    assert result is existing
    assert session.added == [] and session.commits == 0


@pytest.mark.asyncio
async def test_persist_csv_import_reports_unsupported_kind_before_database_access():
    session = AsyncMock()

    with pytest.raises(UnsupportedImportKindError, match="unsupported import kind") as raised:
        await persist_csv_import(
            session,
            UUID("11111111-1111-1111-1111-111111111111"),
            kind="not-a-dataset",
            text="code,name\nL1,Main\n",
        )

    assert raised.value.kind == "not-a-dataset"
    assert "locations" in raised.value.supported
    session.scalar.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_rejected_rows_builds_tenant_scoped_filtered_query():
    session = AsyncMock()
    session.scalars.return_value = []

    result = await list_rejected_rows(
        session,
        UUID("11111111-1111-1111-1111-111111111111"),
        kind=ImportKind.SKUS,
        line_min=4,
        line_max=20,
        message_contains="missing price",
        has_raw_row=True,
        offset=10,
        limit=25,
    )

    assert result == []
    statement = session.scalars.await_args.args[0]
    compiled = statement.compile()
    sql = str(statement)
    assert "import_rejected_rows.tenant_id" in sql
    assert "import_rejected_rows.import_run_id" in sql
    assert "import_rejected_rows.line" in sql
    assert "import_rejected_rows.message" in sql
    assert compiled.params["line_1"] == 4
    assert compiled.params["line_2"] == 20
    assert compiled.params["message_1"] == "%missing price%"
    assert statement._offset_clause.value == 10
    assert statement._limit_clause.value == 25


@pytest.mark.asyncio
async def test_list_rejected_rows_can_filter_rows_without_raw_payload():
    session = AsyncMock()
    session.scalars.return_value = []

    await list_rejected_rows(
        session,
        UUID("11111111-1111-1111-1111-111111111111"),
        has_raw_row=False,
    )

    statement = session.scalars.await_args.args[0]
    assert "raw_row IS NULL" in str(statement.compile(compile_kwargs={"literal_binds": True}))
