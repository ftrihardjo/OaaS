"""Versioned purchase-order CSV export.

The v1 contract is deliberately small and supplier-oriented:

* only approved and edited actions are passed by the persistence service;
* zero-quantity, no-order, and supplier-less rows are never exported;
* ``qty`` is the final order quantity (an edited quantity wins over the solve);
* ``spend`` is the modeled total spend in the plan currency;
* ``unit_list_cost`` is modeled spend divided by the exported quantity;
* ``payment_weeks`` is a semicolon-separated, zero-based list of weeks in which
  the cash ledger records a positive payment; and
* output has a stable header, ordering, and numeric formatting.

The function is pure and accepts plain mappings so the contract is testable
without a database.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Mapping

PO_COLUMNS = ("supplier", "sku", "location", "qty", "tier", "unit_list_cost", "spend", "payment_weeks")
PO_CONTRACT_VERSION = "v1"


def purchase_order_csv(rows: Iterable[Mapping]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(PO_COLUMNS)
    kept = [r for r in rows if not r.get("is_no_order") and int(r.get("qty", 0)) > 0 and r.get("supplier")]
    for r in sorted(kept, key=lambda r: (r["supplier"], r["sku"], r.get("location", ""))):
        qty, spend = int(r["qty"]), float(r.get("spend", 0.0))
        weeks = ";".join(str(i) for i, c in enumerate(r.get("cash_by_week", ())) if float(c) > 0)
        tier = r.get("tier")
        writer.writerow(
            [
                r["supplier"],
                r["sku"],
                r.get("location", ""),
                qty,
                "" if tier is None else tier,
                f"{spend / qty:.4f}",
                f"{spend:.2f}",
                weeks,
            ]
        )
    return out.getvalue()
