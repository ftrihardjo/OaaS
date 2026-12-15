from src.modules.ingest.csv_import import (
    ImportKind,
    parse_cash_budgets,
    parse_csv,
    parse_inventory,
    parse_open_pos,
    parse_skus,
    parse_supplier_terms,
)


def test_skus_good_and_rejected_rows():
    txt = "sku,location,price,unit_cost\nA,L1,10,6\nB,L1,,6\nC,L1,12,\n"
    good, bad = parse_skus(txt)
    assert [g.sku for g in good] == ["A", "C"] and good[0].unit_cost == 6.0
    assert len(bad) == 1 and bad[0].line == 3 and "price" in bad[0].message


def test_supplier_terms_defaults_and_validation():
    good, bad = parse_supplier_terms("sku,supplier\nA,S1\nA,S2,case_pack=0\n")
    # second row has a malformed column value -> rejected; first uses defaults
    assert good[0].moq == 0 and good[0].case_pack == 1


def test_cash_budget_lists():
    good, _ = parse_cash_budgets("opening_cash,min_balance,inflows,payables\n900,0,0;100;100,0;0;0\n")
    assert good[0].inflows == (0.0, 100.0, 100.0) and good[0].payables == (0.0, 0.0, 0.0)


def test_open_pos_and_inventory():
    good, _ = parse_open_pos("sku,supplier,qty,unit_cost,due_week\nA,S1,24,6,1\n")
    assert good[0].qty == 24 and good[0].due_week == 1
    good, _ = parse_inventory("sku,location,on_hand,as_of,stockout\nA,L1,0,2026-12-12,true\n")
    assert good[0].on_hand == 0 and good[0].stockout is True


def test_csv_contract_reports_missing_headers_instead_of_silently_accepting_data():
    good, bad = parse_skus("sku,location\nA,L1\n")
    assert good == []
    assert bad[0].line == 1 and "missing headers: price" in bad[0].message


def test_csv_contract_rejects_invalid_boolean_and_date_values():
    good, bad = parse_inventory("sku,location,on_hand,as_of,stockout\nA,L1,2,not-a-date,maybe\n")
    assert good == []
    assert len(bad) == 1
    assert "Invalid isoformat string" in bad[0].message or "boolean" in bad[0].message


def test_csv_contract_rejects_extra_columns_and_dispatches_by_kind():
    good, bad = parse_csv(ImportKind.INVENTORY, "sku,location,on_hand,as_of\nA,L1,2,2026-12-12,extra\n")
    assert good == [] and "more fields" in bad[0].message

    good, bad = parse_csv("cash_budgets", "opening_cash\n100\n")
    assert len(good) == 1 and bad == []
