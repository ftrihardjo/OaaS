"""Golden regression (blueprint §12.9). Structure/feasibility asserted EXACTLY; objectives within
1e-4, duals within 1e-3 (a HiGHS bump may change tie-breaking, never the optimum or feasibility).
Regenerate only with a deliberate model/solver change: uv run python -m tests.fixtures.engine_golden
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.engine.contracts import CashInputs, Option, PlanStatus
from src.engine.ledger import build_ledger, is_feasible
from src.engine.milp.duals import payment_prices
from src.engine.milp.lagrangian import early_discount_wins, price_cash
from src.engine.milp.master import build_master, solve_master
from src.engine.milp.runner import run_solve, snapshot_hash, solve_inline
from src.engine.options import SkuOptions
from tests.fixtures.engine_golden import GOLDEN_PATH, golden_instance

pytestmark = pytest.mark.solver
GOLD = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))


def _qual_s1(plan) -> float:
    return sum(o.qual for o in plan.chosen.values() if o.supplier == "S1")


def test_the_instance_is_the_canonical_471_options():
    opts, _, _, _ = golden_instance(500.0)
    assert sum(len(s.options) for s in opts.values()) == GOLD["n_options"] == 471


def test_tier_500_is_earned_and_taken():
    opts, sup, led, w = golden_instance(500.0)
    plan = solve_inline(opts, sup, led, w)
    g = GOLD["tier500"]
    assert plan.status is PlanStatus.OPTIMAL
    assert plan.objective == pytest.approx(g["objective"], abs=1e-4)
    assert plan.solver_seconds < 2.0  # blueprint: optimal in under a second; CI margin
    assert is_feasible(led, plan.chosen.values())
    assert _qual_s1(plan) >= 500.0 - 1e-9
    assert any(o.supplier == "S1" and o.tier == 1 for o in plan.chosen.values())
    assert {k: o.qty for k, o in plan.chosen.items()} == {k: v["qty"] for k, v in g["chosen"].items()}


def test_tier_900_cannot_be_reached_and_is_dropped():
    opts, sup, led, w = golden_instance(900.0)
    plan = solve_inline(opts, sup, led, w)
    g = GOLD["tier900"]
    assert plan.status is PlanStatus.OPTIMAL
    assert plan.objective == pytest.approx(g["objective"], abs=1e-4)
    assert plan.objective < GOLD["tier500"]["objective"] - 1.0
    assert all(o.tier in (None, 0) for o in plan.chosen.values() if o.supplier == "S1")
    assert is_feasible(led, plan.chosen.values())


def test_ablated_tier_row_keeps_an_unearned_discount():
    """§12.9: without (6) the model reports a HIGHER objective that is infeasible in reality."""
    opts, sup, led, w = golden_instance(900.0)
    loose = solve_master(build_master(opts, sup, led, w, enforce_tiers=False))
    g = GOLD["ablated900"]
    assert loose.objective == pytest.approx(g["objective"], abs=1e-4)
    assert loose.objective > GOLD["tier900"]["objective"] + 1.0
    assert any(o.supplier == "S1" and o.tier == 1 for o in loose.chosen.values())
    assert _qual_s1(loose) < 900.0  # the discount was never earned


def test_duals_and_lp_bound_are_frozen():
    opts, sup, led, w = golden_instance(500.0)
    plan = solve_inline(opts, sup, led, w)
    g = GOLD["tier500"]
    np.testing.assert_allclose(plan.cash_duals, g["lam"], atol=1e-3)
    assert np.all(plan.cash_duals >= 0.0)
    big = payment_prices(plan.cash_duals)
    assert np.all(np.diff(big) <= 1e-9)
    assert plan.lp_objective == pytest.approx(g["lp_objective"], abs=1e-4)
    assert plan.lp_objective >= plan.objective - 1e-6
    res = price_cash(opts, led)  # heuristic bound must also cap the integer optimum
    assert res.feasible and plan.objective <= res.bound + 1e-6


def test_runner_round_trip_and_hash():
    opts, sup, led, w = golden_instance(500.0)
    a = solve_inline(opts, sup, led, w)
    b = run_solve(opts, sup, led, w, scenario_seed=7)
    assert b.status is PlanStatus.OPTIMAL
    assert b.objective == pytest.approx(a.objective, abs=1e-9)
    assert b.input_hash == snapshot_hash(opts, sup, led, w, scenario_seed=7)


def test_early_payment_golden_master_and_rule_agree():
    """lambda_0 = 0.5 exactly (W is the marginal unfunded use): a 10% discount loses to the price
    of week-0 cash, and the master defers X to week 1. The exact rule agrees with the master."""

    def opt(k, v, cash):
        return Option(k, qty=1, value=v, cash=np.array(cash, dtype=float))

    opts = {
        "X": SkuOptions("X", (Option.null("X", 2), opt("X", 20.0, [90.0, 0.0]), opt("X", 10.0, [0.0, 100.0])), 1),
        "Y": SkuOptions("Y", (Option.null("Y", 2), opt("Y", 100.0, [50.0, 0.0])), 1),
        "Z": SkuOptions("Z", (Option.null("Z", 2), opt("Z", 60.0, [50.0, 0.0])), 1),
        "W": SkuOptions("W", (Option.null("W", 2), opt("W", 50.0, [100.0, 0.0])), 1),
    }
    led = build_ledger(CashInputs(100.0, 0.0, np.array([0.0, 200.0]), np.zeros(2)))
    plan = solve_inline(opts, {}, led, np.array([1.0]))
    g = GOLD["early_payment"]
    assert plan.objective == pytest.approx(g["objective"], abs=1e-6)
    np.testing.assert_allclose(plan.cash_duals, g["lam"], atol=1e-6)
    assert int(np.argmax(plan.chosen["X"].cash)) == g["x_cash_week"] == 1
    assert not early_discount_wins(0.10, payment_prices(plan.cash_duals), 0, 1)
