"""Option generator (blueprint §12.2): curves + FEFO + supplier terms -> master-MILP options.

An option is (supplier, quantity, payment term, PO tier). q is 0 or a whole number of case packs
at least the MOQ, up to a cap K. Line-level price breaks would live inside C(q); PO-level tiers
are enumerated here and made consistent by master constraint (6).

Two conventions that matter downstream:

* V_o is computed at cash_price = 0. The ledger constraint (2) already prices cash; charging
  Lambda inside V_o as well would price it twice. The cash price enters only through
  reduced_cost() (§12.4), which is what the pricing subproblem and the warm start use.
* Sell-through is stored as UNITS of the new delivery sold per scenario, with stock_units = q,
  so portfolio sell-through is a ratio of sums. For both variants

      V_o,r = sold_o,r * G + q * base - C(q),      V_o = sum_r w_r V_o,r

  which holds exactly because sum_{k<=q} 1{D_r >= ip+k} = min(q, max(0, D_r - ip)) for
  non-perishables, and = min(q, N_r) for perishables by the FEFO lemma.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .contracts import Lot, Option, ScenarioSet, ShelfLifeSpec, SkuEconomics, SkuSupply, SupplierTerms
from .curves import candidate_cap, candidate_quantities, sell_gain, value_curve_from_phi
from .fefo import fefo_phi
from .quantile import QuantileFunction
from .scenarios import protection_demand

TierBasis = Literal["spend", "units"]


@dataclass(frozen=True, eq=False)
class SkuOptions:
    sku: str
    options: tuple[Option, ...]  # null first, then every (q, tier) candidate
    cap: int
    diagnostics: tuple[str, ...] = ()


def _round_up(q: float, case_pack: int) -> int:
    return int(np.ceil(max(0.0, q) / case_pack) * case_pack)


def _payment_cash(cost: float, term_weeks: int, weeks: int) -> tuple[np.ndarray, bool]:
    """One outflow in the payment week. A term beyond the horizon is clamped into the last week
    (conservative: the plan pays it) rather than dropped, which would make stock look free."""
    cash = np.zeros(weeks)
    if cost > 0.0:
        cash[min(term_weeks, weeks - 1)] = cost
    return cash, term_weeks >= weeks


def _window_demand(scn: ScenarioSet, i: int, shelf: ShelfLifeSpec) -> np.ndarray:
    """Demand inside the delivery's own sellable window [L_r, L_r + W), clipped to the horizon."""
    d = scn.daily[:, i, :].astype(float)
    lead = scn.lead_days[:, i].astype(int)
    cs = np.concatenate([np.zeros((d.shape[0], 1)), np.cumsum(d, axis=1)], axis=1)
    lo = np.clip(lead, 0, d.shape[1])
    hi = np.clip(lead + shelf.sellable_window, 0, d.shape[1])
    return np.asarray((np.take_along_axis(cs, hi[:, None], 1) - np.take_along_axis(cs, lo[:, None], 1))[:, 0], dtype=float)


def sku_options(
    scn: ScenarioSet,
    key: str,
    econ: SkuEconomics,
    sup: SkuSupply,
    terms: SupplierTerms,
    *,
    weeks: int,
    shelf: ShelfLifeSpec | None = None,
    lots: Sequence[Lot] = (),
    review_days: int = 7,
    max_points: int = 12,
    tier_basis: TierBasis = "spend",
    cash_cap: float | None = None,
    storage_cap: float | None = None,
    unit_volume: float = 1.0,
) -> SkuOptions:
    if weeks < 1:
        raise ValueError("weeks must be >= 1")
    if tier_basis not in ("spend", "units"):
        raise ValueError(f"unknown tier basis {tier_basis!r}")
    for t in terms.tiers:
        if not 0.0 <= t.unit_discount < 1.0:
            raise ValueError("tier unit_discount must be in [0, 1)")

    i = scn.index(key)
    w = np.asarray(scn.weights, dtype=float)
    dem = protection_demand(scn, review_days)[:, i].astype(float)
    ip = float(econ.inventory_position)
    perishable = shelf is not None
    diag: list[str] = []

    # The null option carries the baseline service P(D <= ip), never 1.0 (§12.3 constraint 3).
    null = replace(
        Option.null(key, weeks, service_level=float(np.dot(w, dem <= ip))),
        scenario_margin=np.zeros(scn.n_scenarios),
        scenario_sold=np.zeros(scn.n_scenarios),
    )
    if shelf is not None and shelf.sellable_window <= 0:
        return SkuOptions(key, (null,), 0, ("void shelf life: W <= 0",))

    # Cap and must-includes are priced at the tiers, not at list cost: a discount raises the
    # critical ratio, so a list-priced cap can sit below a tier's optimum and silently under-order.
    deepest = econ.unit_cost * (1.0 - terms.tiers[-1].unit_discount)
    priced = replace(econ, unit_cost=deepest)
    qf = QuantileFunction.from_samples(dem, weights=w)
    cap = candidate_cap(priced, qf, moq=sup.moq, case_pack=sup.case_pack, cash_cap=cash_cap, storage_cap=storage_cap)
    if cap <= 0:
        return SkuOptions(key, (null,), 0, ("cap is zero: stock already covers the economic level",))

    if shelf is not None:
        res = fefo_phi(scn.daily[:, i, :], scn.lead_days[:, i], shelf, cap, lots, weights=w, allow_truncation=True)
        if not res.valid:  # pragma: no cover - unreachable: W<=0 returns above, truncation allowed
            return SkuOptions(key, (null,), 0, ("FEFO returned no sellable window",))
        p_sell, n_r = res.phi, res.new_lot_demand
        # Shelf-life cap: expected units an unlimited delivery would sell before expiry.
        cap = min(cap, _round_up(max(float(sup.moq), float(np.dot(w, n_r))), sup.case_pack))
        vc = value_curve_from_phi(p_sell[:cap], econ, unit_cost=econ.unit_cost * (1 - terms.tiers[-1].unit_discount))
        must = [vc.argmax_q()]

        def _sold_of(q: int) -> np.ndarray:
            return np.asarray(np.minimum(float(q), n_r), dtype=float)

        sold_of = _sold_of
        sl_dem = _window_demand(scn, i, shelf)
    else:
        k = np.arange(1, cap + 1)
        ind = dem[:, None] >= (ip + k[None, :])
        p_sell = (w[:, None] * ind).sum(axis=0)
        cum_sold = np.cumsum(ind, axis=1)
        must = [
            int(
                np.argmax(
                    np.concatenate(
                        [
                            [0.0],
                            np.cumsum(
                                p_sell * sell_gain(econ)
                                + econ.leftover_value
                                - econ.holding_cost
                                - econ.unit_cost * (1.0 - tier.unit_discount)
                            ),
                        ]
                    )
                )
            )
            for tier in terms.tiers
        ]

        def _sold_replenish(q: int) -> np.ndarray:
            return cum_sold[:, q - 1].astype(float)

        sold_of = _sold_replenish
        sl_dem = dem

    gain = sell_gain(econ, perishable)
    base = econ.leftover_value - econ.holding_cost - (econ.disposal_cost if perishable else 0.0)
    qs = [q for q in candidate_quantities(cap, sup.moq, sup.case_pack, max_points=max_points, must_include=must) if q > 0]

    opts: list[Option] = [null]
    for tau, tier in enumerate(terms.tiers):
        unit_cost = econ.unit_cost * (1.0 - tier.unit_discount)
        for q in qs:
            sold = sold_of(q)
            expected_sold = float(np.dot(w, sold))
            cost = float(q) * unit_cost
            cash, beyond = _payment_cash(cost, terms.payment_term_weeks, weeks)
            if beyond:
                diag.append(f"payment term {terms.payment_term_weeks} >= horizon {weeks}: clamped into week {weeks - 1}")
            spend = float(q) * econ.unit_cost  # list value, for MOV
            opts.append(
                Option(
                    sku=key,
                    supplier=terms.supplier,
                    tier=tau,
                    qty=int(q),
                    value=expected_sold * gain + q * base - cost,
                    cash=cash,
                    spend=spend,
                    qual=spend if tier_basis == "spend" else float(q),
                    vol=float(q) * unit_volume,
                    service_level=float(np.dot(w, sl_dem <= ip + q)),
                    expected_waste=(float(q) - expected_sold) if perishable else 0.0,
                    scenario_margin=sold * gain + q * base - cost,
                    scenario_sold=sold,
                    stock_units=float(q),
                    meta={"tier_basis": tier_basis, "unit_cost": unit_cost, "payment_beyond_horizon": beyond},
                )
            )
    return SkuOptions(key, tuple(opts), int(cap), tuple(dict.fromkeys(diag)))


def generate_options(
    scn: ScenarioSet,
    economics: Mapping[str, SkuEconomics],
    supply: Mapping[str, SkuSupply],
    suppliers: Mapping[str, SupplierTerms],
    *,
    weeks: int,
    shelf: Mapping[str, ShelfLifeSpec] | None = None,
    lots: Mapping[str, Sequence[Lot]] | None = None,
    review_days: int = 7,
    max_points: int = 12,
    tier_basis: TierBasis = "spend",
    cash_cap: float | None = None,
    storage_cap: float | None = None,
    unit_volume: float = 1.0,
) -> dict[str, SkuOptions]:
    shelf, lots = dict(shelf or {}), dict(lots or {})
    out: dict[str, SkuOptions] = {}
    for key in scn.keys:
        sup = supply[key]
        out[key] = sku_options(
            scn,
            key,
            economics[key],
            sup,
            suppliers[sup.supplier],
            weeks=weeks,
            shelf=shelf.get(key),
            lots=lots.get(key, ()),
            review_days=review_days,
            max_points=max_points,
            tier_basis=tier_basis,
            cash_cap=cash_cap,
            storage_cap=storage_cap,
            unit_volume=unit_volume,
        )
    return out


def reduced_cost(option: Option, payment_prices: np.ndarray) -> float:
    """RC_o = V_o - sum_tau Lambda_tau cash_o,tau (§12.4). This is where the cash price enters —
    never inside V_o, or the ledger constraint would price the same dollar twice."""
    lam = np.asarray(payment_prices, dtype=float)
    if lam.ndim != 1 or lam.size < option.cash.size:
        raise ValueError("payment_prices must cover every week of the option's cash vector")
    if np.any(lam < 0):
        raise ValueError("payment prices are ledger dual suffix sums and must be non-negative")
    return float(option.value - np.dot(lam[: option.cash.size], option.cash))
