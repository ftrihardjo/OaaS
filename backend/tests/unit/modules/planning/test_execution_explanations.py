"""The adapter must explain a no-order honestly, and must read history in the unit it samples in."""

from datetime import date

import numpy as np
import pytest

from src.engine.contracts import CashInputs, PriceTier, SkuEconomics, SkuSupply, SupplierTerms
from src.engine.forecast import baseline_forecast
from src.engine.imports import GateState, gate_sku
from src.engine.synth import lognormal_qf
from src.modules.planning.execution import _ExecutionInputs, _history_days, _run_engine

pytestmark = pytest.mark.solver

CODE, LOC, WEEKS = "A", "L1", 4
HISTORY = (5.0,) * 60


def _inputs(*, on_hand: float, opening_cash: float) -> _ExecutionInputs:
    lead = lognormal_qf(5.0, 1.5)
    terms = SupplierTerms(
        "S",
        mov=0.0,
        fixed_fee=0.0,
        payment_term_weeks=0,
        tiers=(PriceTier(0.0, 0.0),),
        lead_time=lead,
    )
    return _ExecutionInputs(
        location_code=LOC,
        as_of=date(2026, 12, 12),
        sku_codes=(CODE,),
        histories={CODE: HISTORY},
        economics={
            CODE: SkuEconomics(
                price=10.0,
                unit_cost=6.0,
                leftover_value=6.0,
                holding_cost=0.1,
                inventory_position=on_hand,
            )
        },
        supply={CODE: SkuSupply(CODE, "S", 6, 6)},
        suppliers={"S": terms},
        forecasts={CODE: baseline_forecast(HISTORY, WEEKS * 7)},
        gates={
            CODE: gate_sku(
                history_days=_history_days(HISTORY),
                cost=6.0,
                supplier="S",
                moq=6,
                case_pack=6,
                lead_time_days=5.0,
            )
        },
        action_constraints={(CODE, LOC): (6, 6)},
        cash=CashInputs(opening_cash, 0.0, np.zeros(WEEKS), np.zeros(WEEKS)),
        horizon_weeks=WEEKS,
        review_days=7,
        scenario_seed=7,
        n_scenarios=16,
        max_points=8,
        solver_time_limit_seconds=10.0,
        solver_hard_timeout_seconds=None,
    )


def test_a_no_order_for_lack_of_cash_does_not_claim_coverage():
    """Zero stock, zero cash: the reason must be the cash price, not a coverage claim."""
    _, _, _, explanations, _ = _run_engine(_inputs(on_hand=0.0, opening_cash=0.0))
    e = explanations[(CODE, LOC)]
    assert e.is_no_order
    assert "cover the protection period" not in e.reason
    assert e.reason in (
        "no quantity earns its cash price this week",
        "no profitable order under the current supplier and cash constraints",
    )


def test_a_no_order_with_covering_stock_does_say_so():
    """Ample stock and ample cash: now the coverage sentence is the true one."""
    _, _, _, explanations, _ = _run_engine(_inputs(on_hand=10_000.0, opening_cash=100_000.0))
    e = explanations[(CODE, LOC)]
    assert e.is_no_order
    assert "cover the protection period" in e.reason


def test_history_length_is_days_not_weeks():
    """20 daily observations is 20 days, below the 56-day minimum. The old *7 read it as 140."""
    history = (5.0,) * 20
    assert _history_days(history) == 20
    gate = gate_sku(
        history_days=_history_days(history),
        cost=6.0,
        supplier="S",
        moq=6,
        case_pack=6,
        lead_time_days=5.0,
    )
    assert gate.state is GateState.INSUFFICIENT_HISTORY
