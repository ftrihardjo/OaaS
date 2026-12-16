"""Purchase-order CSV export. Pure: takes plain rows so it is testable without a database."""

from __future__ import annotations

import csv
import io
from collections.abc import Iterable, Mapping

PO_COLUMNS = ("supplier", "sku", "location", "qty", "tier", "unit_list_cost", "spend", "payment_weeks")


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
