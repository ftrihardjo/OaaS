"""The plan's shadow comparison must populate beats_baseline honestly or not at all.

A tie beats nothing but is not a loss; an unset beats_baseline is reported with the
reason, never guessed. The comparison is deterministic for a fixed history, so these
histories pin the actual outcome rather than asserting generic truths.
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from src.engine.contracts import CashInputs, PriceTier, SkuEconomics, SkuSupply, SupplierTerms
from src.engine.synth import lognormal_qf
from src.modules.planning.execution import _ExecutionInputs, _shadow_summary

CODE, LOC, WEEKS = "A", "L1", 4


def _inputs(history: tuple[float, ...], *, price: float = 10.0, unit_cost: float = 6.0) -> _ExecutionInputs:
    return _ExecutionInputs(
        location_code=LOC,
        as_of=date(2026, 12, 12),
        sku_codes=(CODE,),
        histories={CODE: history},
        economics={CODE: SkuEconomics(price=price, unit_cost=unit_cost, leftover_value=unit_cost)},
        supply={CODE: SkuSupply(CODE, "S", 6, 6)},
        suppliers={
            "S": SupplierTerms(
                "S",
                mov=0.0,
                fixed_fee=0.0,
                payment_term_weeks=0,
                tiers=(PriceTier(0.0, 0.0),),
                lead_time=lognormal_qf(5.0, 1.5),
            )
        },
        forecasts={},
        gates={},
        action_constraints={(CODE, LOC): (6, 6)},
        cash=CashInputs(1000.0, 0.0, np.zeros(WEEKS), np.zeros(WEEKS)),
        horizon_weeks=WEEKS,
        review_days=7,
        scenario_seed=7,
        n_scenarios=16,
        max_points=8,
        solver_time_limit_seconds=10.0,
        solver_hard_timeout_seconds=None,
    )


def test_a_tie_against_the_naive_rule_is_reported_with_the_numbers():
    """Constant history: both rules order the same, the totals tie, and the note shows them."""
    beats, note = _shadow_summary(_inputs((5.0,) * 60))
    assert beats is True
    assert "4 rolling origins" in note
    assert note.count("-280.00") == 2  # the tie is visible, not hidden behind the boolean


def test_a_clear_win_against_the_naive_rule_is_true():
    """Weekly pattern: the statistical baseline orders the pattern, naive orders the last value."""
    beats, note = _shadow_summary(_inputs(tuple([10.0, 0.0, 10.0, 0.0, 10.0, 0.0, 10.0] * 9), price=20.0))
    assert beats is True
    assert "1600.00" in note and "700.00" in note


def test_a_clear_loss_against_the_naive_rule_is_false():
    """Falling demand: the seasonal baseline repeats the higher past, naive orders the last value."""
    history = tuple(float(max(0, 40 - day // 2)) for day in range(70))
    beats, note = _shadow_summary(_inputs(history, price=20.0))
    assert beats is False
    assert "4494.00" in note and "4872.00" in note


def test_history_too_short_leaves_beats_baseline_unset_with_the_reason():
    """30 days cannot fill one 7-day origin with 28 days of training: None, never a guess."""
    beats, note = _shadow_summary(_inputs((5.0,) * 30))
    assert beats is None
    assert "no shadow comparison was possible" in note.lower()


@pytest.mark.parametrize("history", [(5.0,) * 30, (2.0,) * 10])
def test_no_origin_at_all_across_every_sku_returns_none(history):
    beats, note = _shadow_summary(_inputs(history))
    assert beats is None
    assert note
