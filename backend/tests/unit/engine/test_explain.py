from types import SimpleNamespace

import pytest

from src.engine.explain import INTERVAL_LABEL, explain_action


def _opt(**kw):
    base = dict(
        sku="A",
        qty=24,
        supplier="S1",
        tier=1,
        value=120.0,
        cash=[100.0, 0.0],
        service_level=0.95,
        expected_waste=0.0,
        is_null=False,
    )
    return SimpleNamespace(**{**base, **kw})


NULL = _opt(qty=0, supplier=None, tier=None, value=0.0, cash=[0.0, 0.0], service_level=0.60, is_null=True)


def test_an_order_names_supplier_tier_and_cash():
    e = explain_action(_opt(), NULL, payment_prices=[1.04, 1.0], reduced_cost=16.0, sell_through=0.9)
    assert e.action == "buy 24 from S1" and "tier 1" in e.reason
    assert e.cash_total == 100.0 and e.margin_vs_no_order == 120.0
    assert e.service_vs_no_order == pytest.approx(0.35)
    assert e.payment_prices == (1.04, 1.0) and e.sell_through == 0.9
    assert e.interval_label == INTERVAL_LABEL and not e.is_no_order


def test_an_order_without_supplier_or_tier():
    e = explain_action(_opt(supplier=None, tier=None), NULL)
    assert e.action == "buy 24" and e.reason.startswith("24 units:")


def test_no_order_because_coverage():
    e = explain_action(NULL, NULL, protection_demand=10.0, inventory_position=14.0)
    assert e.is_no_order and "cover the protection period" in e.reason


def test_no_order_because_cash_price():
    e = explain_action(NULL, NULL, reduced_cost=-3.0)
    assert "cash price" in e.reason


def test_no_order_default_reason():
    assert "no profitable order" in explain_action(NULL, NULL).reason


def test_a_blocked_gate_routes_to_review_with_its_reasons():
    e = explain_action(NULL, NULL, gate_state="missing_cost", gate_reasons=("unit cost missing",))
    assert e.gate_state == "missing_cost" and e.reason == "unit cost missing"


def test_a_blocked_gate_without_reasons_still_says_why():
    e = explain_action(NULL, NULL, gate_state="insufficient_history")
    assert "insufficient_history" in e.reason
