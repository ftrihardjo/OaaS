"""Verify two suspected issues in OaaS backend/src/engine (found by code reading).

F1: options.sku_options (non-perishable branch) computes the candidate cap and the
    must-include argmax at LIST unit cost, while options are priced per PO tier.
    With a deep tier discount the tier-priced optimum can exceed the cap, so the
    grid cannot reach it -> silent under-ordering at that tier.

F2: milp/master.py drops the supplier fixed fee from the cumulative ledger when
    payment_term_weeks >= W (fee never becomes "due"), while option goods payments
    in the same situation are clamped into the last week ("clamped, never dropped").
"""
import sys
from pathlib import Path

BACKEND = Path(__file__).parent  # this file lives in backend/, so the repo is runnable in-place
sys.path.insert(0, str(BACKEND))

import numpy as np

from src.engine.contracts import (
    CashInputs, Option, PriceTier, SkuEconomics, SkuSupply, SupplierTerms,
)
from src.engine.curves import build_value_curve
from src.engine.ledger import build_ledger, is_feasible, remaining_capacity
from src.engine.milp.master import build_master, solve_master
from src.engine.options import SkuOptions, sku_options
from src.engine.scenarios import generate_scenarios, protection_demand
from src.engine.synth import lognormal_qf

print("=" * 78)
print("F1: tier-priced order-up-to level vs list-priced candidate cap")
print("=" * 78)

key = "X"
dem_qf = lognormal_qf(5.0, 2.0)      # daily demand, fat-ish right tail
lead_qf = lognormal_qf(7.0, 2.0)
tiers = (PriceTier(0.0, 0.0), PriceTier(0.0, 0.30))   # tier 1: 30% off
terms = SupplierTerms("S", mov=0.0, fixed_fee=0.0, payment_term_weeks=1,
                      tiers=tiers, lead_time=lead_qf)
scn = generate_scenarios([key], [dem_qf], ["S"], {"S": lead_qf},
                         horizon=90, n_scenarios=512, seed=11, review_days=7)
econ = SkuEconomics(price=10.0, unit_cost=6.0, leftover_value=5.0,
                    holding_cost=0.1, inventory_position=0.0)
sup = SkuSupply(key, "S", moq=6, case_pack=6)

def run_case(name, econ):
    so = sku_options(scn, key, econ, sup, terms, weeks=8, review_days=7, max_points=12)
    dem = protection_demand(scn, 7)[:, 0]
    K_BIG = 600
    kk = np.arange(1, K_BIG + 1)
    p_sell = (scn.weights[:, None] * (dem[:, None] >= kk[None, :])).sum(axis=0)

    print(f"\n--- {name}: p={econ.price} c={econ.unit_cost} g={econ.leftover_value} h={econ.holding_cost}")
    print(f"    generator cap (list-priced) = {so.cap};  grid = {sorted({o.qty for o in so.options[1:]})}")
    for tau, tier in enumerate(tiers):
        uc = econ.unit_cost * (1.0 - tier.unit_discount)
        vc = build_value_curve(p_sell, econ, unit_cost=uc)
        q_star, v_star = vc.argmax_q(), float(vc.net(vc.argmax_q()))
        tier_opts = [o for o in so.options[1:] if o.tier == tau]
        best = max(tier_opts, key=lambda o: o.value) if tier_opts else None
        reach = "OK" if best is not None and q_star <= so.cap else "UNREACHABLE"
        print(f"    tier {tau} (c={uc:.2f}): true optimum q*={q_star:>3}, V*={v_star:>7.2f}"
              f" | best generated: q={best.qty:>3}, V={best.value:>7.2f}"
              f" -> value forgone {v_star - best.value:>7.2f}  [{reach}]")

run_case("moderate: g=3 (perishable/end-of-season regime)",
         SkuEconomics(price=10.0, unit_cost=6.0, leftover_value=3.0,
                      holding_cost=0.1, inventory_position=0.0))
run_case("blueprint default: g ~ c (recurring non-perishable regime)",
         SkuEconomics(price=10.0, unit_cost=6.0, leftover_value=5.0,
                      holding_cost=0.1, inventory_position=0.0))

print()
print("=" * 78)
print("F2: fixed fee vs the cumulative ledger when payment_term_weeks >= W")
print("=" * 78)

W = 4
cash = CashInputs(opening_cash=100.0, min_balance=0.0,
                  inflows=np.zeros(W), payables=np.zeros(W))
led = build_ledger(cash)                      # CC_t = (100, 100, 100, 100)
o = Option("K", qty=1, value=500.0, cash=np.array([0.0, 0.0, 0.0, 100.0]),
           supplier="S", spend=100.0)          # goods payment clamped into week 3
opts = {"K": SkuOptions("K", (Option.null("K", W), o), 1)}

for mode, kwargs in [("cumulative (production)", {}), ("per-week (ablation)", {"cumulative_ledger": False})]:
    sup = {"S": SupplierTerms("S", fixed_fee=50.0, payment_term_weeks=W + 4)}   # term 8 >= W
    plan = solve_master(build_master(opts, sup, led, np.array([1.0]), **kwargs))
    chose = "K" in plan.chosen and not plan.chosen["K"].is_null
    true_outflow = 100.0 + 50.0 if chose else 0.0
    print(f"{mode:>26}: status={plan.status.value:<8} objective={plan.objective}"
          f"  ordered={chose}")
    if chose:
        print(f"{'':>26}  ledger says remaining cash = "
              f"{remaining_capacity(led, [plan.chosen['K']]).min():.1f}"
              f" (is_feasible={is_feasible(led, [plan.chosen['K']])}),"
              f" but true committed outflow incl. fee = {true_outflow:.0f} vs capacity 100")
