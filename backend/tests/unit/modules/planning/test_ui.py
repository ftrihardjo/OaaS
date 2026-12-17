from datetime import date
from types import SimpleNamespace
from uuid import uuid4

from src.modules.planning.ui import render_review_page


def test_review_page_renders_explanations_and_review_controls():
    run = SimpleNamespace(
        id=7,
        as_of=date(2026, 12, 17),
        status="optimal",
        model_version="pilot-v1",
        baseline_note="Compare to merchant baseline",
    )
    action = SimpleNamespace(
        id=11,
        sku_code="SKU-1",
        location_code="STORE-1",
        kind="buy",
        qty=12,
        edited_qty=None,
        supplier_code="SUP-1",
        tier=2,
        spend=120.0,
        service_level=0.95,
        expected_waste=1.0,
        gate_state="ready",
        review_state="proposed",
        rejection_reason=None,
        explanation={
            "action": "buy 12 from SUP-1",
            "reason": "positive value after the cash price",
            "margin_vs_no_order": 25.0,
            "service_vs_no_order": 0.2,
            "reduced_cost": -3.0,
        },
    )

    page = render_review_page(run, [action], uuid4())

    assert "Weekly replenishment review" in page
    assert "positive value after the cash price" in page
    assert "Approve" in page
    assert "Edit quantity" in page
    assert "Reject" in page
    assert "/export.csv" in page


def test_review_page_escapes_untrusted_values_before_embedding_json():
    run = SimpleNamespace(
        id=8,
        as_of=date(2026, 12, 17),
        status="optimal",
        model_version="model-</script><script>alert('x')</script>",
        baseline_note=None,
    )
    page = render_review_page(run, [], uuid4())

    assert "model-</script>" not in page
    assert "\\u003c/script>\\u003cscript>" in page
