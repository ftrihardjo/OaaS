from datetime import date

import numpy as np
import pytest

from src.engine.contracts import CashInputs, PriceTier, SkuEconomics, SkuSupply, SupplierTerms
from src.engine.forecast import baseline_forecast
from src.engine.imports import Fallback, GateResult, GateState
from src.engine.milp.runner import solve_inline
from src.engine.synth import lognormal_qf
from src.modules.planning import execution
from src.modules.planning.schemas import PlanCreateIn


def _inputs() -> execution._ExecutionInputs:
    return execution._ExecutionInputs(
        location_code="L1",
        as_of=date(2026, 12, 16),
        sku_codes=("A",),
        histories={"A": tuple([2.0] * 21)},
        economics={"A": SkuEconomics(price=10, unit_cost=5, inventory_position=0)},
        supply={"A": SkuSupply("A", "S1", moq=1, case_pack=1)},
        suppliers={"S1": SupplierTerms("S1", tiers=(PriceTier(0, 0),), lead_time=lognormal_qf(3, 1))},
        forecasts={"A": baseline_forecast([2.0] * 21, 28)},
        gates={"A": GateResult(GateState.READY, (), Fallback.NONE)},
        action_constraints={("A", "L1"): (1, 1)},
        cash=CashInputs(1000, 0, np.zeros(4), np.zeros(4)),
        horizon_weeks=4,
        review_days=7,
        scenario_seed=7,
        n_scenarios=8,
        max_points=6,
        solver_time_limit_seconds=10,
        solver_hard_timeout_seconds=30,
    )


def test_plan_create_requires_non_negative_demand_history():
    with pytest.raises(ValueError, match="cannot be negative"):
        PlanCreateIn(
            as_of=date(2026, 12, 16),
            location_code="L1",
            demand_history={"A": [1, -1]},
        )


def test_engine_adapter_runs_forecast_scenarios_options_ledger_and_solver(monkeypatch):
    def inline_solver(opts, suppliers, ledger, weights, **kwargs):
        kwargs.pop("hard_timeout_s", None)
        return solve_inline(opts, suppliers, ledger, weights, **kwargs)

    monkeypatch.setattr(
        execution,
        "run_solve",
        inline_solver,
    )

    plan, scenarios, ledger, explanations, forecasts = execution._run_engine(_inputs())

    assert plan.status.value in {"optimal", "feasible"}
    assert set(plan.chosen) == {"A"}
    assert scenarios.keys == ("A",)
    assert len(ledger.capacity) == 4
    assert set(explanations) == {("A", "L1")}
    assert forecasts[0]["sku_code"] == "A"
    assert forecasts[0]["values"]
