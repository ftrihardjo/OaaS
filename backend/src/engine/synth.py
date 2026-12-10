"""Seeded synthetic merchants for tests, demos and backtests (no I/O, fully deterministic given `seed`).

make_merchant(...)            random merchant: NB / intermittent demand, supplier rules, perishables, cash ledger
three_sku_two_supplier()      small hand-checkable case (no RNG): A and C from supplier S1 (MOV 700), B from S2
simulate_history(m, days)     daily sales history drawn from each SKU's demand quantile function (weekday pattern)
SyntheticMerchant.make_scenarios(...)  ScenarioSet for the merchant (see scenarios.py)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.stats import nbinom, norm

from .contracts import CashInputs, Lot, PriceTier, ScenarioSet, ShelfLifeSpec, SkuEconomics, SkuSupply, SupplierTerms
from .quantile import DEFAULT_LEVELS, QuantileFunction
from .scenarios import generate_scenarios

_WEEKDAY = np.array([1.0, 0.95, 0.95, 1.0, 1.1, 1.3, 1.2])
_WEEKDAY = _WEEKDAY / _WEEKDAY.mean()


# --------------------------------------------------------------------------- marginal builders
def lognormal_qf(mean: float, sd: float, shift: float = 0.0) -> QuantileFunction:
    """shift + LogNormal with the given mean and sd (for lead times in days)."""
    sig2 = np.log1p((sd / mean) ** 2)
    mu, sig = np.log(mean) - 0.5 * sig2, np.sqrt(sig2)
    return QuantileFunction.from_ppf(lambda u: shift + np.exp(mu + sig * norm.ppf(u)), DEFAULT_LEVELS, floor=shift)


def nb_daily_qf(mean: float, dispersion: float) -> QuantileFunction:
    """Negative-binomial daily demand: variance = mean + dispersion * mean^2."""
    n = 1.0 / dispersion
    return QuantileFunction.from_ppf(lambda u: nbinom.ppf(u, n, n / (n + mean)), DEFAULT_LEVELS)


def intermittent_qf(rate: float, extra_size_mean: float, seed: int, n: int = 20000) -> QuantileFunction:
    """Zero-inflated demand: with probability `rate` a sale of 1 + Poisson(extra_size_mean) units, else 0."""
    rng = np.random.default_rng(seed)
    s = np.asarray((rng.random(n) < rate) * (1 + rng.poisson(extra_size_mean, n)))
    return QuantileFunction.from_samples(s, DEFAULT_LEVELS)


# --------------------------------------------------------------------------- container
@dataclass(frozen=True, eq=False)
class SyntheticMerchant:
    seed: int
    skus: tuple[str, ...]
    economics: dict[str, SkuEconomics]
    supply: dict[str, SkuSupply]
    suppliers: dict[str, SupplierTerms]
    demand_qfs: dict[str, QuantileFunction]  # daily demand marginals
    shelf: dict[str, ShelfLifeSpec] = field(default_factory=dict)  # perishable SKUs only
    lots: dict[str, tuple[Lot, ...]] = field(default_factory=dict)  # existing stock lots (perishables)
    cash: CashInputs | None = None
    review_days: int = 7

    @property
    def supplier_of(self) -> list[str]:
        return [self.supply[k].supplier for k in self.skus]

    @property
    def lead_qfs(self) -> dict[str, QuantileFunction]:
        return {s: t.require_lead_time() for s, t in self.suppliers.items()}

    def make_scenarios(self, n_scenarios: int = 256, horizon: int | None = None, seed: int | None = None, **kw) -> ScenarioSet:
        if horizon is None:
            lead_max = max(float(t.require_lead_time().ppf(0.995)) for t in self.suppliers.values())
            win = max([sh.sellable_window for sh in self.shelf.values()] + [0])
            horizon = int(np.ceil(lead_max)) + max(self.review_days, win) + 1
        return generate_scenarios(
            self.skus,
            [self.demand_qfs[k] for k in self.skus],
            self.supplier_of,
            self.lead_qfs,
            horizon=horizon,
            n_scenarios=n_scenarios,
            seed=self.seed if seed is None else seed,
            review_days=self.review_days,
            **kw,
        )


# --------------------------------------------------------------------------- random merchant
def make_merchant(
    n_skus: int = 20,
    n_suppliers: int = 4,
    *,
    seed: int = 0,
    perishable_frac: float = 0.25,
    intermittent_frac: float = 0.2,
    weeks: int = 8,
    review_days: int = 7,
) -> SyntheticMerchant:
    rng = np.random.default_rng(seed)
    suppliers: dict[str, SupplierTerms] = {}
    for s in range(n_suppliers):
        sid = f"S{s + 1:02d}"
        mean = float(rng.uniform(5, 28))
        suppliers[sid] = SupplierTerms(
            supplier=sid,
            mov=float(rng.choice([0, 0, 300, 800, 1500])),
            fixed_fee=float(rng.choice([0, 10, 25])),
            payment_term_weeks=int(rng.integers(0, 5)),
            tiers=(PriceTier(0.0, 0.0), PriceTier(float(rng.choice([1000, 2000, 3000])), float(rng.uniform(0.03, 0.08)))),
            lead_time=lognormal_qf(mean, mean * float(rng.uniform(0.15, 0.4))),
        )

    skus, econ, supply, dem, shelf, lots = [], {}, {}, {}, {}, {}
    weekly_spend = weekly_rev = 0.0
    for i in range(n_skus):
        key = f"SKU{i + 1:03d}"
        sid = f"S{int(rng.integers(0, n_suppliers)) + 1:02d}"
        perishable = rng.random() < perishable_frac
        intermittent = rng.random() < intermittent_frac
        mu = float(rng.uniform(0.05, 0.6)) if intermittent else float(np.clip(np.exp(rng.normal(np.log(3), 0.9)), 0.05, 40))
        dem[key] = (
            intermittent_qf(min(0.95, mu / 1.8), 0.8, seed * 7919 + i)
            if intermittent
            else nb_daily_qf(mu, float(rng.uniform(0.05, 0.5)))
        )
        cost = float(np.exp(rng.uniform(np.log(1.0), np.log(60.0))))
        price = round(cost * (1 + float(rng.uniform(0.25, 1.0))), 2)
        g = cost * (float(rng.uniform(0.0, 0.3)) if perishable else float(rng.uniform(0.7, 1.0)))
        e = cost * float(rng.uniform(0.0, 0.1)) if perishable else 0.0
        case = int(rng.choice([12, 24] if cost < 5 else [6, 12] if cost < 20 else [1, 6]))
        supply[key] = SkuSupply(key, sid, case * int(rng.integers(1, 4)), case)
        lt_mean = suppliers[sid].require_lead_time().mean()
        if perishable:
            shelf[key] = ShelfLifeSpec(int(rng.integers(14, 61)), int(rng.integers(2, 8)))
            sku_lots = tuple(
                Lot(float(round(mu * rng.uniform(2, 10))), 0, int(rng.integers(3, 21))) for _ in range(int(rng.integers(0, 3)))
            )
            lots[key] = sku_lots
            ip = float(sum(lot.units for lot in sku_lots))
        else:
            ip = float(round(mu * rng.uniform(0, lt_mean)))
        econ[key] = SkuEconomics(
            price=price,
            unit_cost=round(cost, 2),
            leftover_value=round(g, 2),
            holding_cost=round(cost * float(rng.uniform(0.01, 0.04)), 3),
            lost_sale_penalty=round(price * float(rng.uniform(0, 0.15)), 2),
            disposal_cost=round(e, 2),
            inventory_position=ip,
        )
        skus.append(key)
        weekly_spend += 7 * mu * cost
        weekly_rev += 7 * mu * price * 0.9

    cash = CashInputs(
        opening_cash=round(weekly_spend * float(rng.uniform(1.0, 2.0)), 2),
        min_balance=0.0,
        inflows=np.maximum(0.0, weekly_rev * (1 + 0.1 * rng.standard_normal(weeks))),
        payables=weekly_spend * 0.25 * rng.uniform(0.5, 1.5, weeks),
    )
    cash = CashInputs(cash.opening_cash, round(0.05 * cash.opening_cash, 2), cash.inflows, cash.payables)
    return SyntheticMerchant(seed, tuple(skus), econ, supply, suppliers, dem, shelf, lots, cash, review_days)


# --------------------------------------------------------------------------- hand-checkable case
def three_sku_two_supplier() -> SyntheticMerchant:
    """A (30/12, case 6, MOQ 12) and C (10/6, case 12, MOQ 24) from S1 (MOV 700, lead mean 10 d);
    B (80/40, case 1, MOQ 5) from S2 (no MOV, lead mean 21 d). Daily demand is lognormal; no RNG involved."""

    def ln_demand(mu: float, sig: float) -> QuantileFunction:
        return QuantileFunction.from_ppf(lambda u: np.exp(np.log(mu) + sig * norm.ppf(u)), DEFAULT_LEVELS)

    econ = {
        "A": SkuEconomics(30, 12, leftover_value=6),
        "B": SkuEconomics(80, 40, leftover_value=20),
        "C": SkuEconomics(10, 6, leftover_value=3),
    }
    supply = {"A": SkuSupply("A", "S1", 12, 6), "B": SkuSupply("B", "S2", 5, 1), "C": SkuSupply("C", "S1", 24, 12)}
    suppliers = {
        "S1": SupplierTerms(
            "S1",
            mov=700.0,
            payment_term_weeks=1,
            lead_time=lognormal_qf(10, 3),
            tiers=(PriceTier(0.0, 0.0), PriceTier(2000.0, 0.05)),
        ),
        "S2": SupplierTerms("S2", mov=0.0, payment_term_weeks=1, lead_time=lognormal_qf(21, 6)),
    }
    dem = {"A": ln_demand(3.0, 0.5), "B": ln_demand(1.0, 0.8), "C": ln_demand(8.0, 0.3)}
    cash = CashInputs(900.0, 0.0, np.array([0.0, 100, 100, 100]), np.zeros(4))
    return SyntheticMerchant(0, ("A", "B", "C"), econ, supply, suppliers, dem, cash=cash)


# --------------------------------------------------------------------------- history
def simulate_history(m, days=365, seed=None):
    rng = np.random.default_rng(m.seed + 1 if seed is None else seed)
    dow = np.arange(days) % 7
    u = rng.random(days)  # shared uniforms: CRN across SKUs
    return {k: np.rint(m.demand_qfs[k].ppf(u) * _WEEKDAY[dow]).astype(int) for k in m.skus}
