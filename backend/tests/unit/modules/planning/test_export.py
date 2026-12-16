from src.modules.planning.export import PO_COLUMNS, purchase_order_csv


def test_export_skips_no_order_and_sorts_by_supplier():
    rows = [
        {"supplier": "S2", "sku": "B", "location": "L1", "qty": 6, "spend": 60.0, "cash_by_week": [0, 60]},
        {"supplier": "S1", "sku": "A", "location": "L1", "qty": 24, "spend": 144.0, "tier": 1, "cash_by_week": [144, 0]},
        {"supplier": "S1", "sku": "C", "qty": 0, "is_no_order": True},
        {"supplier": None, "sku": "D", "qty": 5},
    ]
    text = purchase_order_csv(rows)
    lines = text.strip().split("\n")
    assert lines[0] == ",".join(PO_COLUMNS)
    assert lines[1].startswith("S1,A,L1,24,1,6.0000,144.00,0")
    assert lines[2].startswith("S2,B,L1,6,,10.0000,60.00,1")
    assert len(lines) == 3


def test_export_of_nothing_is_just_the_header():
    assert purchase_order_csv([]) == ",".join(PO_COLUMNS) + "\n"