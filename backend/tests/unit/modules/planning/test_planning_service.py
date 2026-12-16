from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.modules.planning.service import decide_action, validate_edited_qty


def test_validate_edited_qty_uses_persisted_supplier_constraints():
    validate_edited_qty(12, moq=6, case_pack=6)

    with pytest.raises(ValueError, match="case packs"):
        validate_edited_qty(10, moq=6, case_pack=6)
    with pytest.raises(ValueError, match="MOQ"):
        validate_edited_qty(6, moq=12, case_pack=6)


class _Session:
    def __init__(self, row):
        self.row = row
        self.added = []
        self.committed = False

    async def get(self, _model, _action_id):
        return self.row

    def add(self, value):
        self.added.append(value)

    async def commit(self):
        self.committed = True


@pytest.mark.asyncio
async def test_decide_action_rejects_an_action_from_another_plan():
    tenant_id = uuid4()
    row = SimpleNamespace(tenant_id=tenant_id, plan_run_id=11)
    session = _Session(row)

    with pytest.raises(LookupError, match="action not found"):
        await decide_action(
            session,
            tenant_id,
            7,
            plan_run_id=12,
            decision="approve",
            actor="merchant@example.com",
        )

    assert session.added == []
    assert not session.committed
