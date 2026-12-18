import pytest
from pydantic import ValidationError

from src.modules.planning.schemas import ApproveActionIn, EditActionIn, PlanCreateIn, RejectActionIn


def test_approve_payload_is_empty_and_forbids_unknown_fields():
    assert ApproveActionIn().model_dump() == {}
    with pytest.raises(ValidationError):
        ApproveActionIn(confirm=True)


@pytest.mark.parametrize("qty", [0, 12])
def test_edit_payload_accepts_non_negative_quantities(qty: int):
    assert EditActionIn(qty=qty).qty == qty


@pytest.mark.parametrize("qty", [-1, "not-an-integer"])
def test_edit_payload_rejects_invalid_quantities(qty):
    with pytest.raises(ValidationError):
        EditActionIn(qty=qty)


def test_reject_payload_trims_reason_and_rejects_blank_or_oversized_text():
    assert RejectActionIn(reason="  seasonal change  ").reason == "seasonal change"
    with pytest.raises(ValidationError):
        RejectActionIn(reason="   ")
    with pytest.raises(ValidationError):
        RejectActionIn(reason="x" * 513)


def test_dedicated_payloads_forbid_extra_fields():
    with pytest.raises(ValidationError):
        EditActionIn(qty=6, reason="not accepted here")
    with pytest.raises(ValidationError):
        RejectActionIn(reason="duplicate", qty=6)


def test_plan_create_requires_finite_history_and_aligned_stockout_flags():
    base = {"as_of": "2026-12-18", "location_code": "L1", "demand_history": {"A": [1.0, 2.0]}}
    with pytest.raises(ValidationError, match="finite"):
        PlanCreateIn(**(base | {"demand_history": {"A": [1.0, float("nan")]}}))
    with pytest.raises(ValidationError, match="align"):
        PlanCreateIn(**(base | {"stockout_flags": {"A": [True]}}))
    with pytest.raises(ValidationError, match="unknown SKUs"):
        PlanCreateIn(**(base | {"stockout_flags": {"B": [True, False]}}))
