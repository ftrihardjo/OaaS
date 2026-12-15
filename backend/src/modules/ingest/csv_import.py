"""CSV adapters: parse -> engine import contracts -> validate. Row errors are collected, not raised."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

from ...engine.imports import (
    CashBudgetImport,
    InventorySnapshotImport,
    OpenPoImport,
    SkuImport,
    SupplierTermsImport,
)


@dataclass(frozen=True)
class RowError:
    line: int
    message: str


def _f(v, default=None):
    v = (v or "").strip()
    return default if v == "" else float(v)


def _i(v, default):
    v = (v or "").strip()
    return default if v == "" else int(v)


def _b(v):
    return (v or "").strip().lower() in ("1", "true", "yes", "y")


def _list(v):
    v = (v or "").strip()
    return tuple(float(x) for x in v.replace("|", ";").split(";") if x.strip()) if v else ()


def _rows(text, required, builder):
    good, bad = [], []
    for line, raw in enumerate(csv.DictReader(io.StringIO(text)), start=2):
        try:
            missing = [c for c in required if not (raw.get(c) or "").strip()]
            if missing:
                raise ValueError("missing columns: " + ", ".join(missing))
            row = builder(raw)
            row.validate()
            good.append(row)
        except (ValueError, KeyError, TypeError) as e:
            bad.append(RowError(line, str(e)))
    return good, bad


def parse_skus(text):
    return _rows(text, ["sku", "location", "price"], lambda r: SkuImport(
        sku=r["sku"], location=r["location"], price=float(r["price"]),
        unit_cost=_f(r.get("unit_cost")), leftover_value=_f(r.get("leftover_value"), 0.0),
        holding_cost=_f(r.get("holding_cost"), 0.0), lost_sale_penalty=_f(r.get("lost_sale_penalty"), 0.0),
        disposal_cost=_f(r.get("disposal_cost"), 0.0), inventory_position=_f(r.get("inventory_position"), 0.0),
        discontinued=_b(r.get("discontinued"))))


def parse_supplier_terms(text):
    return _rows(text, ["sku", "supplier"], lambda r: SupplierTermsImport(
        sku=r["sku"], supplier=r["supplier"], moq=_i(r.get("moq"), 0), case_pack=_i(r.get("case_pack"), 1),
        stated_lead_time_days=_f(r.get("stated_lead_time_days")), unit_cost=_f(r.get("unit_cost")),
        payment_term_weeks=_i(r.get("payment_term_weeks"), 0)))


def parse_cash_budgets(text):
    return _rows(text, ["opening_cash"], lambda r: CashBudgetImport(
        opening_cash=float(r["opening_cash"]), min_balance=_f(r.get("min_balance"), 0.0),
        inflows=_list(r.get("inflows")), payables=_list(r.get("payables"))))


def parse_open_pos(text):
    return _rows(text, ["sku", "supplier", "qty", "unit_cost", "due_week"], lambda r: OpenPoImport(
        sku=r["sku"], supplier=r["supplier"], qty=int(r["qty"]), unit_cost=float(r["unit_cost"]),
        due_week=int(r["due_week"])))


def parse_inventory(text):
    return _rows(text, ["sku", "location", "on_hand", "as_of"], lambda r: InventorySnapshotImport(
        sku=r["sku"], location=r["location"], on_hand=int(r["on_hand"]), as_of=r["as_of"],
        stockout=_b(r.get("stockout"))))