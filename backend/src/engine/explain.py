"""Merchant-facing explanations for a selected option (blueprint §5.9, §12.4, §12.6).

Pure: arranges numbers the engine already computed. No IO, no framework, no numpy -- so the API
can import it at startup without the solver stack. The interval label lives here so no surface
can turn an uncalibrated baseline range into a confidence claim.
"""

from __future__ import annotations

from dataclasses import dataclass

INTERVAL_LABEL = "historical uncertainty range (coverage measured in backtests)"


@dataclass(frozen=True)
class ActionExplanation:
    sku: str
    action: str
    is_no_order: bool
    expected_margin: float
    cash_by_week: tuple[float, ...]
    cash_total: float
    service_level: float
    expected_waste: float
    sell_through: float | None
    payment_prices: tuple[float, ...] | None
    reduced_cost: float | None
    margin_vs_no_order: float
    service_vs_no_order: float
    reason: str
    gate_state: str
    gate_reasons: tuple[str, ...]
    forecast_method: str | None
    forecast_fallback: str | None
    interval_label: str = INTERVAL_LABEL


def _reason(option, gate_state, gate_reasons, reduced_cost, protection_demand, inventory_position) -> str:
    if gate_state != "ready":
        return "; ".join(gate_reasons) or f"routed to review: {gate_state}"
    if option.is_null:
        if (
            protection_demand is not None
            and inventory_position is not None
            and inventory_position >= protection_demand
        ):
            return "on hand plus open orders already cover the protection period"
        if reduced_cost is not None and reduced_cost <= 0.0:
            return "no quantity earns its cash price this week"
        return "no profitable order under the current supplier and cash constraints"
    parts = [f"{option.qty} units"]
    if option.supplier:
        parts.append(f"from {option.supplier}")
    if option.tier:
        parts.append(f"at tier {option.tier}")
    return " ".join(parts) + ": positive value after the cash price"


def explain_action(
    option,
    null_option,
    *,
    payment_prices=None,
    reduced_cost: float | None = None,
    sell_through: float | None = None,
    gate_state: str = "ready",
    gate_reasons: tuple[str, ...] = (),
    forecast_method: str | None = None,
    forecast_fallback: str | None = None,
    protection_demand: float | None = None,
    inventory_position: float | None = None,
) -> ActionExplanation:
    """Build the explanation for one SKU-location's selected option against its null option."""
    cash = tuple(float(x) for x in option.cash)
    no_order = bool(option.is_null)
    action = "do nothing" if no_order else f"buy {option.qty}"
    if not no_order and option.supplier:
        action += f" from {option.supplier}"
    return ActionExplanation(
        sku=option.sku,
        action=action,
        is_no_order=no_order,
        expected_margin=float(option.value),
        cash_by_week=cash,
        cash_total=float(sum(cash)),
        service_level=float(option.service_level),
        expected_waste=float(option.expected_waste),
        sell_through=sell_through,
        payment_prices=None if payment_prices is None else tuple(float(x) for x in payment_prices),
        reduced_cost=reduced_cost,
        margin_vs_no_order=float(option.value - null_option.value),
        service_vs_no_order=float(option.service_level - null_option.service_level),
        reason=_reason(option, gate_state, gate_reasons, reduced_cost, protection_demand, inventory_position),
        gate_state=gate_state,
        gate_reasons=tuple(gate_reasons),
        forecast_method=forecast_method,
        forecast_fallback=forecast_fallback,
    )