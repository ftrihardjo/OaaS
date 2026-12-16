import csv
import io

from src.modules.planning.export import PO_COLUMNS, PO_CONTRACT_VERSION, purchase_order_csv


def test_export_skips_no_order_and_sorts_by_supplier():
    rows = [
        {"supplier": "S2", "sku": "B", "location": "L1", "qty": 6, "spend": 60.0, "cash_by_week": [0, 60]},
        {"supplier": "S1", "sku": "A", "location": "L1", "qty": 24, "spend": 144.0, "tier": 1, "cash_by_week": [144, 0]},
        {"supplier": "S1", "sku": "C", "qty": 0, "is_no_order": True},
        {"supplier": None, "sku": "D", "qty": 5},
    ]
    text = purchase_order_csv(rows)
    rows = list(csv.DictReader(io.StringIO(text)))
    assert tuple(rows[0]) == PO_COLUMNS
    assert rows == [
        {
            "supplier": "S1",
            "sku": "A",
            "location": "L1",
            "qty": "24",
            "tier": "1",
            "unit_list_cost": "6.0000",
            "spend": "144.00",
            "payment_weeks": "0",
        },
        {
            "supplier": "S2",
            "sku": "B",
            "location": "L1",
            "qty": "6",
            "tier": "",
            "unit_list_cost": "10.0000",
            "spend": "60.00",
            "payment_weeks": "1",
        },
    ]


def test_export_of_nothing_is_just_the_header():
    assert purchase_order_csv([]) == ",".join(PO_COLUMNS) + "\n"


def test_export_contract_has_stable_version_and_exact_header():
    assert PO_CONTRACT_VERSION == "v1"
    assert purchase_order_csv([]) == "supplier,sku,location,qty,tier,unit_list_cost,spend,payment_weeks\n"


def test_export_skips_proposed_actions_until_they_are_approved_or_edited():
    rows = [
        {"supplier": "S1", "sku": "PROPOSED", "qty": 12, "spend": 120.0, "review_state": "proposed"},
        {"supplier": "S1", "sku": "APPROVED", "qty": 12, "spend": 120.0, "review_state": "approved"},
        {"supplier": "S1", "sku": "EDITED", "qty": 6, "spend": 60.0, "review_state": "edited"},
    ]

    text = purchase_order_csv(
        [row | {"is_no_order": row.get("review_state") not in {"approved", "edited"}} for row in rows]
    )

    assert "PROPOSED" not in text
    assert "APPROVED" in text
    assert "EDITED" in text


def test_export_uses_edited_quantity_and_excludes_all_non_orderable_rows():
    rows = [
        {
            "supplier": "S1",
            "sku": "EDITED",
            "location": "L1",
            "qty": 12,
            "edited_qty": 18,
            "spend": 180.0,
            "review_state": "edited",
        },
        {"supplier": "S1", "sku": "REJECTED", "qty": 12, "spend": 120.0, "review_state": "rejected"},
        {"supplier": "S1", "sku": "PENDING", "qty": 12, "spend": 120.0, "review_state": "proposed"},
        {"supplier": "S1", "sku": "NO_ORDER", "qty": 12, "spend": 120.0, "review_state": "approved", "is_no_order": True},
        {"supplier": "S1", "sku": "ZERO", "qty": 0, "spend": 0.0, "review_state": "approved"},
        {"supplier": None, "sku": "NO_SUPPLIER", "qty": 12, "spend": 120.0, "review_state": "approved"},
    ]
    export_rows = [
        row
        | {
            "qty": row.get("edited_qty", row["qty"]),
            "is_no_order": row.get("is_no_order", False) or row.get("review_state") not in {"approved", "edited"},
        }
        for row in rows
    ]

    parsed = list(csv.DictReader(io.StringIO(purchase_order_csv(export_rows))))

    assert parsed == [
        {
            "supplier": "S1",
            "sku": "EDITED",
            "location": "L1",
            "qty": "18",
            "tier": "",
            "unit_list_cost": "10.0000",
            "spend": "180.00",
            "payment_weeks": "",
        }
    ]


def test_export_quotes_csv_values_and_uses_zero_based_payment_weeks():
    text = purchase_order_csv(
        [
            {
                "supplier": "Supplier, Inc.",
                "sku": 'SKU"42',
                "location": "North\n01",
                "qty": 2,
                "tier": 3,
                "spend": 5,
                "cash_by_week": [0, 1, 0, 4],
            }
        ]
    )

    parsed = list(csv.DictReader(io.StringIO(text)))
    assert parsed[0]["supplier"] == "Supplier, Inc."
    assert parsed[0]["sku"] == 'SKU"42'
    assert parsed[0]["location"] == "North\n01"
    assert parsed[0]["payment_weeks"] == "1;3"
    assert text.endswith("\n")
