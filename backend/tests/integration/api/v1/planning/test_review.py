import asyncio
from datetime import date
from uuid import UUID, uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from src.modules.planning.models import PlanAction, PlanAuditEvent, PlanRun
from src.modules.planning.service import decide_action

pytestmark = pytest.mark.asyncio


def _session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def _seed_action(engine: AsyncEngine) -> tuple[UUID, int, int]:
    tenant_id = uuid4()
    sessions = _session_factory(engine)
    async with sessions() as session:
        run = PlanRun(
            as_of=date(2026, 12, 17),
            horizon_weeks=4,
            status="optimal",
            input_hash=uuid4().hex,
            model_version="test-model",
            scenario_seed=7,
            scenario_fingerprint=uuid4().hex,
        )
        run.tenant_id = tenant_id
        session.add(run)
        await session.flush()
        action = PlanAction(
            plan_run_id=run.id,
            sku_code="SKU-1",
            location_code="LOC-1",
            kind="buy",
            qty=12,
            value=100.0,
            service_level=0.9,
            moq=6,
            case_pack=6,
            gate_state="ready",
        )
        action.tenant_id = tenant_id
        session.add(action)
        await session.commit()
        return tenant_id, run.id, action.id


async def test_concurrent_decisions_are_serialized_and_both_audited(test_db_engine: AsyncEngine):
    tenant_id, plan_run_id, action_id = await _seed_action(test_db_engine)
    sessions = _session_factory(test_db_engine)

    async def apply(decision: str, reason: str | None = None):
        async with sessions() as session:
            return await decide_action(
                session,
                tenant_id,
                action_id,
                plan_run_id=plan_run_id,
                decision=decision,
                actor=f"{decision}-actor",
                reason=reason,
            )

    await asyncio.gather(apply("approve"), apply("reject", "cash changed"))

    async with sessions() as session:
        action = await session.get(PlanAction, action_id)
        events = list(
            await session.scalars(
                select(PlanAuditEvent)
                .where(PlanAuditEvent.tenant_id == tenant_id, PlanAuditEvent.action_id == action_id)
                .order_by(PlanAuditEvent.id)
            )
        )

    assert action is not None
    assert action.review_state in {"approved", "rejected"}
    if action.review_state == "approved":
        assert action.edited_qty is None
        assert action.rejection_reason is None
    else:
        assert action.edited_qty is None
        assert action.rejection_reason == "cash changed"
    assert [event.event for event in events] == ["approve", "reject"] or [event.event for event in events] == [
        "reject",
        "approve",
    ]
    assert {event.actor for event in events} == {"approve-actor", "reject-actor"}


async def test_concurrent_edits_leave_one_complete_legal_decision_and_two_audits(test_db_engine: AsyncEngine):
    tenant_id, plan_run_id, action_id = await _seed_action(test_db_engine)
    sessions = _session_factory(test_db_engine)

    async def edit(qty: int):
        async with sessions() as session:
            return await decide_action(
                session,
                tenant_id,
                action_id,
                plan_run_id=plan_run_id,
                decision="edit",
                actor=f"editor-{qty}",
                qty=qty,
            )

    await asyncio.gather(edit(12), edit(18))

    async with sessions() as session:
        action = await session.get(PlanAction, action_id)
        events = list(
            await session.scalars(
                select(PlanAuditEvent).where(
                    PlanAuditEvent.tenant_id == tenant_id,
                    PlanAuditEvent.action_id == action_id,
                    PlanAuditEvent.event == "edit",
                )
            )
        )

    assert action is not None
    assert action.review_state == "edited"
    assert action.edited_qty in {12, 18}
    assert action.rejection_reason is None
    assert len(events) == 2


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/v1/plans/1/actions/1/approve", {"unexpected": True}),
        ("/api/v1/plans/1/actions/1/edit", {}),
        ("/api/v1/plans/1/actions/1/edit", {"qty": -1}),
        ("/api/v1/plans/1/actions/1/reject", {"reason": "   "}),
        ("/api/v1/plans/1/actions/1/reject", {"reason": "x" * 513}),
    ],
)
async def test_dedicated_review_endpoints_validate_payloads(
    superuser_auth_client: AsyncClient,
    path: str,
    payload: dict,
):
    response = await superuser_auth_client.post(
        path,
        headers={"X-Tenant-Id": str(uuid4())},
        json=payload,
    )

    assert response.status_code == 422
