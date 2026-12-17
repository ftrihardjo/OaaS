"""CSV adapters for the canonical import contracts.

Adapters parse text into pure engine contracts and return valid rows plus reviewable row
errors. No database writes happen here: callers can stage the valid rows and preserve the
rejected rows for a merchant-facing data-quality report.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from ...engine.imports import (
    CashBudgetImport,
    DemandHistoryImport,
    InventorySnapshotImport,
    LocationImport,
    OpenPoImport,
    SkuImport,
    SupplierOrderTierImport,
    SupplierPriceBreakImport,
    SupplierTermsImport,
)


@dataclass(frozen=True)
class RowError:
    line: int
    message: str
    raw_row: dict[str, str] | None = None


class ImportKind(StrEnum):
    """Canonical CSV datasets supported by the pilot import workflow."""

    SKUS = "skus"
    SUPPLIER_TERMS = "supplier_terms"
    CASH_BUDGETS = "cash_budgets"
    OPEN_POS = "open_pos"
    INVENTORY = "inventory"
    LOCATIONS = "locations"
    PRICE_BREAKS = "price_breaks"
    ORDER_TIERS = "order_tiers"
    DEMAND_HISTORY = "demand_history"


def _text(value: str | None) -> str:
    return (value or "").strip()


def _f(value: str | None, default: float | None = None) -> float | None:
    value = _text(value)
    return default if value == "" else float(value)


def _i(value: str | None, default: int) -> int:
    value = _text(value)
    return default if value == "" else int(value)


def _b(value: str | None, default: bool = False) -> bool:
    value = _text(value).lower()
    if value == "":
        return default
    if value in {"1", "true", "yes", "y"}:
        return True
    if value in {"0", "false", "no", "n"}:
        return False
    raise ValueError("boolean must be one of true/false, yes/no, or 1/0")


def _list(value: str | None) -> tuple[float, ...]:
    value = _text(value)
    if not value:
        return ()
    return tuple(float(item) for item in value.replace("|", ";").split(";") if _text(item))


def _iso_date(value: str | None) -> str:
    value = _text(value)
    date.fromisoformat(value)
    return value


def _rows[T](
    text: str,
    required: tuple[str, ...],
    builder: Callable[[dict[str, str]], T],
) -> tuple[list[T], list[RowError]]:
    reader = csv.DictReader(io.StringIO(text))
    headers = tuple(reader.fieldnames or ())
    missing_headers = [column for column in required if column not in headers]
    if missing_headers:
        return [], [RowError(1, "missing headers: " + ", ".join(missing_headers))]

    good: list[T] = []
    bad: list[RowError] = []
    for line, raw in enumerate(reader, start=2):
        try:
            if None in raw:
                raise ValueError("row has more fields than the header")
            missing = [column for column in required if not _text(raw.get(column))]
            if missing:
                raise ValueError("missing values: " + ", ".join(missing))
            row = builder(raw)
            validate = getattr(row, "validate", None)
            if validate is not None:
                validate()
            good.append(row)
        except (ValueError, KeyError, TypeError) as error:
            bad.append(RowError(line, str(error), {key: value for key, value in raw.items() if key is not None}))
    return good, bad


def parse_skus(text: str):
    return _rows(
        text,
        ("sku", "location", "price"),
        lambda row: SkuImport(
            sku=_text(row["sku"]),
            location=_text(row["location"]),
            price=float(row["price"]),
            unit_cost=_f(row.get("unit_cost")),
            leftover_value=_f(row.get("leftover_value"), 0.0) or 0.0,
            holding_cost=_f(row.get("holding_cost"), 0.0) or 0.0,
            lost_sale_penalty=_f(row.get("lost_sale_penalty"), 0.0) or 0.0,
            disposal_cost=_f(row.get("disposal_cost"), 0.0) or 0.0,
            inventory_position=_f(row.get("inventory_position"), 0.0) or 0.0,
            discontinued=_b(row.get("discontinued")),
        ),
    )


def parse_supplier_terms(text: str):
    return _rows(
        text,
        ("sku", "supplier"),
        lambda row: SupplierTermsImport(
            sku=_text(row["sku"]),
            supplier=_text(row["supplier"]),
            moq=_i(row.get("moq"), 0),
            case_pack=_i(row.get("case_pack"), 1),
            stated_lead_time_days=_f(row.get("stated_lead_time_days")),
            unit_cost=_f(row.get("unit_cost")),
            payment_term_weeks=_i(row.get("payment_term_weeks"), 0),
        ),
    )


def parse_cash_budgets(text: str):
    return _rows(
        text,
        ("opening_cash",),
        lambda row: CashBudgetImport(
            opening_cash=float(row["opening_cash"]),
            min_balance=_f(row.get("min_balance"), 0.0) or 0.0,
            inflows=_list(row.get("inflows")),
            payables=_list(row.get("payables")),
        ),
    )


def parse_open_pos(text: str):
    return _rows(
        text,
        ("sku", "supplier", "qty", "unit_cost", "due_week"),
        lambda row: OpenPoImport(
            sku=_text(row["sku"]),
            supplier=_text(row["supplier"]),
            qty=int(row["qty"]),
            unit_cost=float(row["unit_cost"]),
            due_week=int(row["due_week"]),
        ),
    )


def parse_inventory(text: str):
    return _rows(
        text,
        ("sku", "location", "on_hand", "as_of"),
        lambda row: InventorySnapshotImport(
            sku=_text(row["sku"]),
            location=_text(row["location"]),
            on_hand=int(row["on_hand"]),
            as_of=_iso_date(row["as_of"]),
            stockout=_b(row.get("stockout")),
        ),
    )


def parse_locations(text: str):
    return _rows(
        text,
        ("code", "name"),
        lambda row: LocationImport(
            code=_text(row["code"]),
            name=_text(row["name"]),
            kind=_text(row.get("kind")) or "warehouse",
            parent_code=_text(row.get("parent_code")) or None,
        ),
    )


def parse_price_breaks(text: str):
    return _rows(
        text,
        ("sku", "supplier", "min_qty", "unit_cost"),
        lambda row: SupplierPriceBreakImport(
            sku=_text(row["sku"]),
            supplier=_text(row["supplier"]),
            min_qty=int(row["min_qty"]),
            unit_cost=float(row["unit_cost"]),
        ),
    )


def parse_order_tiers(text: str):
    return _rows(
        text,
        ("supplier", "tier", "min_qualifying"),
        lambda row: SupplierOrderTierImport(
            supplier=_text(row["supplier"]),
            tier=int(row["tier"]),
            min_qualifying=float(row["min_qualifying"]),
            unit_discount=_f(row.get("unit_discount"), 0.0) or 0.0,
        ),
    )


def parse_demand_history(text: str):
    return _rows(
        text,
        ("sku", "location", "as_of", "demand"),
        lambda row: DemandHistoryImport(
            sku=_text(row["sku"]),
            location=_text(row["location"]),
            as_of=_iso_date(row["as_of"]),
            demand=float(row["demand"]),
            stockout=_b(row.get("stockout")),
        ),
    )


_PARSERS = {
    ImportKind.SKUS: parse_skus,
    ImportKind.SUPPLIER_TERMS: parse_supplier_terms,
    ImportKind.CASH_BUDGETS: parse_cash_budgets,
    ImportKind.OPEN_POS: parse_open_pos,
    ImportKind.INVENTORY: parse_inventory,
    ImportKind.LOCATIONS: parse_locations,
    ImportKind.PRICE_BREAKS: parse_price_breaks,
    ImportKind.ORDER_TIERS: parse_order_tiers,
    ImportKind.DEMAND_HISTORY: parse_demand_history,
}


def parse_csv(kind: ImportKind | str, text: str):
    """Parse one canonical dataset by name, preserving valid and rejected rows."""
    try:
        parser = _PARSERS[ImportKind(kind)]
    except (KeyError, ValueError) as error:
        raise ValueError(f"unsupported import kind: {kind!r}") from error
    return parser(text)
