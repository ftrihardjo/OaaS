"""Phase 1 import contracts and data-quality gates: explicit fallback states, never false precision."""

import pytest

from src.engine.imports import (
    CashBudgetImport,
    DemandHistoryImport,
    Fallback,
    GateState,
    InventorySnapshotImport,
    LocationImport,
    OpenPoImport,
    SkuImport,
    SupplierOrderTierImport,
    SupplierPriceBreakImport,
    SupplierTermsImport,
    gate_sku,
)

READY = dict(history_days=120, cost=6.0, supplier="S1", moq=12, case_pack=6, lead_time_days=10)


@pytest.mark.parametrize(
    "override,state,fallback",
    [
        ({}, GateState.READY, Fallback.NONE),
        ({"history_days": 20}, GateState.INSUFFICIENT_HISTORY, Fallback.PRIOR_WIDE),
        ({"cost": None}, GateState.MISSING_COST, Fallback.SKIP),
        ({"cost": -1.0}, GateState.MISSING_COST, Fallback.SKIP),
        ({"cost": float("nan")}, GateState.MISSING_COST, Fallback.SKIP),
        ({"supplier": ""}, GateState.MISSING_SUPPLIER, Fallback.SKIP),
        ({"lead_time_days": None}, GateState.MISSING_LEAD_TIME, Fallback.SKIP),
        ({"lead_time_days": -1.0}, GateState.MISSING_LEAD_TIME, Fallback.SKIP),
        ({"case_pack": 0}, GateState.INVALID_PACK, Fallback.SKIP),
        ({"moq": -1}, GateState.INVALID_PACK, Fallback.SKIP),
        ({"discontinued": True}, GateState.DISCONTINUED, Fallback.RULE_ZERO),
    ],
)
def test_gate_states_and_fallbacks(override, state, fallback):
    res = gate_sku(**{**READY, **override})
    assert res.state is state and res.fallback is fallback
    assert res.ready is (state is GateState.READY)
    assert bool(res.reasons) is (state is not GateState.READY)


def test_hard_blockers_take_precedence_over_short_history():
    res = gate_sku(**{**READY, "cost": None, "history_days": 1})
    assert res.state is GateState.MISSING_COST  # not INSUFFICIENT_HISTORY


def test_stockout_contamination_is_explicitly_routed_to_review():
    res = gate_sku(**{**READY, "stockout_contaminated": True})
    assert res.state is GateState.STOCKOUT_CONTAMINATED
    assert res.fallback is Fallback.PRIOR_WIDE
    assert not res.ready


@pytest.mark.parametrize(
    "row",
    [
        SkuImport("A", "L1", 10.0, unit_cost=6.0),
        SupplierTermsImport("A", "S1", moq=12, case_pack=6, stated_lead_time_days=10),
        SupplierTermsImport("A", "S1"),  # stated_lead_time_days=None: the optional-lead path (137 -> 139)
        CashBudgetImport(900.0, 0.0, (0.0, 100.0), (0.0, 0.0)),
        OpenPoImport("A", "S1", 24, 6.0, 1),
        InventorySnapshotImport("A", "L1", 30, "2026-12-12"),
        LocationImport("L1", "Main warehouse"),
        LocationImport("L2", "Store", kind="store", parent_code="L1"),
        SupplierPriceBreakImport("A", "S1", 48, 11.0),
        SupplierOrderTierImport("S1", 1, 500.0, 0.06),
        DemandHistoryImport("A", "L1", "2026-12-12", 3.0),
    ],
)
def test_valid_import_rows_pass(row):
    row.validate()


@pytest.mark.parametrize(
    "row",
    [
        SkuImport("", "L1", 10.0),
        SkuImport("A", "L1", 0.0),
        SkuImport("A", "L1", 10.0, unit_cost=-1.0),
        SkuImport("A", "L1", 10.0, holding_cost=-0.1),
        SkuImport("A", "L1", 10.0, inventory_position=float("nan")),
        SupplierTermsImport("A", "S1", case_pack=0),
        SupplierTermsImport("A", "S1", moq=-1),
        SupplierTermsImport("A", "S1", payment_term_weeks=-1),
        SupplierTermsImport("A", "S1", stated_lead_time_days=-1.0),
        SupplierTermsImport(
            "A",
            "",
        ),
        SupplierTermsImport("A", "S1", unit_cost=-1.0),  # invalid unit_cost raises at line 140
        SupplierTermsImport("A", "S1", unit_cost=float("nan")),
        CashBudgetImport(float("nan")),
        CashBudgetImport(900.0, min_balance=-1.0),
        CashBudgetImport(900.0, inflows=(1.0,), payables=()),
        CashBudgetImport(900.0, inflows=(-1.0,), payables=(0.0,)),
        OpenPoImport("A", "S1", 0, 6.0, 1),
        OpenPoImport("A", "S1", 24, 0.0, 1),
        OpenPoImport("A", "S1", 24, 6.0, -1),
        InventorySnapshotImport("A", "L1", -1, "2026-12-12"),
        InventorySnapshotImport("A", "L1", 30, ""),
        LocationImport("", "Main"),
        LocationImport("L1", ""),
        LocationImport("L1", "Main", kind=""),
        LocationImport("L1", "Main", parent_code=""),  # the optional-parent branch
        SupplierPriceBreakImport("", "S1", 48, 11.0),
        SupplierPriceBreakImport("A", "S1", 0, 11.0),  # min_qty < 1
        SupplierPriceBreakImport("A", "S1", 48, 0.0),  # non-positive cost
        SupplierOrderTierImport("", 1, 500.0),
        SupplierOrderTierImport("S1", -1, 500.0),  # tier < 0
        SupplierOrderTierImport("S1", 1, -1.0),  # min_qualifying
        SupplierOrderTierImport("S1", 1, 500.0, -0.1),  # unit_discount
        DemandHistoryImport("", "L1", "2026-12-12", 3.0),
        DemandHistoryImport("A", "L1", "12/12/2026", 3.0),  # the except / re-raise path
        DemandHistoryImport("A", "L1", "2026-12-12", -1.0),
    ],
)
def test_invalid_import_rows_raise(row):
    with pytest.raises(ValueError):
        row.validate()
