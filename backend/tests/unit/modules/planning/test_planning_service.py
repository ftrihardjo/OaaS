import csv
import io
from types import SimpleNamespace
from uuid import uuid4

import pytest

from src.modules.planning.service import decide_action, export_plan, validate_edited_qty, validate_review_decision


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

    async def get(self, _model, _action_id, **_options):
        return self.row

    def add(self, value):
        self.added.append(value)

    async def commit(self):
        self.committed = True


class _ExportSession:
    def __init__(self, rows):
        self.rows = rows

    async def scalars(self, _statement):
        return self

    def all(self):
        return self.rows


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


def _action(**overrides):
    values = {
        "tenant_id": uuid4(),
        "plan_run_id": 11,
        "review_state": "proposed",
        "gate_state": "ready",
        "moq": 6,
        "case_pack": 6,
        "edited_qty": None,
        "rejection_reason": None,
        "id": 7,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.asyncio
async def test_approve_clears_stale_edit_and_rejection_fields():
    tenant_id = uuid4()
    row = _action(tenant_id=tenant_id, edited_qty=12, rejection_reason="old decision")
    session = _Session(row)

    result = await decide_action(
        session,
        tenant_id,
        7,
        plan_run_id=11,
        decision="approve",
        actor="merchant@example.com",
    )

    assert result.review_state == "approved"
    assert result.edited_qty is None
    assert result.rejection_reason is None
    assert session.committed
    assert session.added[0].event == "approve"


@pytest.mark.asyncio
async def test_edit_clears_a_previous_rejection_and_strips_reason_on_a_later_rejection():
    tenant_id = uuid4()
    row = _action(tenant_id=tenant_id, review_state="rejected", rejection_reason="old")
    session = _Session(row)

    await decide_action(
        session,
        tenant_id,
        7,
        plan_run_id=11,
        decision="edit",
        actor="merchant@example.com",
        qty=12,
    )
    assert row.review_state == "edited"
    assert row.edited_qty == 12
    assert row.rejection_reason is None

    await decide_action(
        session,
        tenant_id,
        7,
        plan_run_id=11,
        decision="reject",
        actor="merchant@example.com",
        reason="  insufficient cash  ",
    )
    assert row.review_state == "rejected"
    assert row.edited_qty is None
    assert row.rejection_reason == "insufficient cash"


def test_gate_blocked_actions_cannot_be_approved_or_edited():
    row = _action(gate_state="missing_cost")

    with pytest.raises(ValueError, match="cannot approve"):
        validate_review_decision(row, "approve")
    with pytest.raises(ValueError, match="cannot edit"):
        validate_review_decision(row, "edit")
    validate_review_decision(row, "reject")


@pytest.mark.asyncio
async def test_export_recomputes_spend_for_edited_quantity():
    row = _action(
        supplier_code="S1",
        sku_code="A",
        location_code="L1",
        qty=12,
        edited_qty=18,
        spend=120.0,
        review_state="edited",
        tier=None,
        cash_by_week=[120.0],
        is_no_order=False,
    )
    text = await export_plan(_ExportSession([row]), uuid4(), 11)
    exported = next(csv.DictReader(io.StringIO(text)))
    assert exported["qty"] == "18"
    assert exported["unit_list_cost"] == "10.0000"
    assert exported["spend"] == "180.00"


@pytest.mark.parametrize(
    ("state", "decision", "message"),
    [
        ("unknown", "approve", "unknown review state"),
        ("proposed", "archive", "decision must be"),
    ],
)
def test_review_decision_rejects_unknown_state_or_decision(state, decision, message):
    with pytest.raises(ValueError, match=message):
        validate_review_decision(_action(review_state=state), decision)
