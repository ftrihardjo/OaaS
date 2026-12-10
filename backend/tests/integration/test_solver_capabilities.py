"""Solver capability probe. Run on every lockfile change."""

import highspy
import numpy as np
import pytest

pytestmark = pytest.mark.solver


def test_highspy_exposes_lp_row_duals():
    """max 3x + 2y s.t. x + y <= 7, bounds [0,10] -> |row dual| = 3."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    idx = np.arange(2, dtype=np.int32)
    h.addVars(2, np.zeros(2), np.full(2, 10.0))
    h.changeColsCost(2, idx, np.array([3.0, 2.0]))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.addRow(-highspy.kHighsInf, 7.0, 2, idx, np.ones(2))
    h.run()
    sol = h.getSolution()
    assert sol.dual_valid and abs(abs(sol.row_dual[0]) - 3.0) < 1e-9


def test_highspy_relaxes_and_restores_integrality_in_place():
    """The exact mechanism ledger_duals depends on: no copy, no rebuild, duals only when relaxed."""
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    idx = np.arange(2, dtype=np.int32)
    h.addVars(2, np.zeros(2), np.ones(2))
    h.changeColsCost(2, idx, np.array([3.0, 2.0]))
    h.changeColsIntegrality(2, idx, [highspy.HighsVarType.kInteger] * 2)
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.addRow(-highspy.kHighsInf, 1.5, 2, idx, np.ones(2))
    h.run()
    assert h.getObjectiveValue() == pytest.approx(3.0)
    h.changeColsIntegrality(2, idx, [highspy.HighsVarType.kContinuous] * 2)
    h.run()
    assert h.getObjectiveValue() == pytest.approx(4.0)
    assert h.getSolution().dual_valid
    h.changeColsIntegrality(2, idx, [highspy.HighsVarType.kInteger] * 2)
    h.run()
    assert h.getObjectiveValue() == pytest.approx(3.0)
