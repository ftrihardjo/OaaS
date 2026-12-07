# tests/integration/test_solver_capabilities.py
import numpy as np
import pulp
import pytest

pytestmark = pytest.mark.solver


def _solver(**kw):
    cls = getattr(pulp, "HiGHS", None) or getattr(pulp, "HiGHS_CMD", None)
    assert cls is not None, "this PuLP exposes no HiGHS solver class"
    return cls(msg=False, **kw)


def test_highspy_exposes_lp_row_duals():
    """The guaranteed route for lambda_t. max 3x+2y s.t. x+y<=7 -> |dual| = 3."""
    import highspy
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.addVars(2, np.zeros(2), np.full(2, 10.0))
    h.changeColsCost(2, np.arange(2, dtype=np.int32), np.array([3.0, 2.0]))
    h.changeObjectiveSense(highspy.ObjSense.kMaximize)
    h.addRow(-highspy.kHighsInf, 7.0, 2, np.arange(2, dtype=np.int32), np.ones(2))
    h.run()
    sol = h.getSolution()
    assert sol.dual_valid and abs(abs(sol.row_dual[0]) - 3.0) < 1e-9


def test_pulp_accepts_time_limit_and_gap_and_reports_optimal():
    p = pulp.LpProblem("probe", pulp.LpMaximize)
    x = pulp.LpVariable("x", 0, 10)
    y = pulp.LpVariable("y", 0, 10)
    p += 3 * x + 2 * y
    p += x + y <= 7
    p.solve(_solver(timeLimit=30, gapRel=0.01))
    assert p.status == pulp.LpStatusOptimal
    assert pulp.value(p.objective) == pytest.approx(21.0)


def test_does_pulp_expose_duals():
    """If this xfails, duals.py must use the highspy LP mirror — do not assume .pi exists."""
    p = pulp.LpProblem("dual_probe", pulp.LpMaximize)
    x = pulp.LpVariable("x", 0, 10)
    p += 3 * x
    c = x <= 7
    p += c
    p.solve(_solver())
    assert c.pi is not None and abs(c.pi) == pytest.approx(3.0)