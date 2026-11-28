"""Capability tests for the pinned pulp[highs] stack (PuLP 4.x)."""
import numpy as np
import pytest
import pulp
from pulp import LpProblem, LpMaximize, LpSolveStatus, HiGHS, lpSum

pytestmark = [pytest.mark.solver, pytest.mark.integration]

SEED = 12345
# Reduced from 10**10 to 1000 to avoid HiGHS scaling aborts on Windows.
R = 1000
TIME_LIMIT = 1.0


def test_highs_available():
    assert "HiGHS" in pulp.listSolvers(onlyAvailable=True)


def test_lp_duals_via_pulp():
    prob = LpProblem("lp", LpMaximize)
    x = prob.add_variable("x", 0, 10)
    y = prob.add_variable("y", 0, 10)
    prob += 3 * x + 2 * y
    prob.addConstraint(x + y <= 7, "cap")
    stats = prob.solve(HiGHS(msg=False))
    assert stats.status == LpSolveStatus.Optimal
    cap_c = prob.get_constraint_by_name("cap")
    assert cap_c is not None
    pi = cap_c.pi
    if pi is None:
        pytest.xfail("HiGHS path doesn't populate .pi — highspy mirror is the dual source")
    assert abs(abs(pi) - 3.0) < 1e-9


def _hard_knapsack(prob: LpProblem, n: int):
    rng = np.random.default_rng(SEED)
    w = 2 * rng.integers(1, R + 1, size=n)          # even weights
    cap = int(w.sum() // 2) | 1                     # odd capacity -> exact fill impossible
    x = prob.add_variable_dicts("x", range(n), cat="Binary")
    prob += lpSum(int(w[j]) * x[j] for j in range(n))
    prob.addConstraint(lpSum(int(w[j]) * x[j] for j in range(n)) <= cap, "cap")
    return w, cap, x


def test_time_limit_returns_incumbent_with_gap():
    for n in (200, 800, 3200):
        prob = LpProblem(f"subset_sum_{n}", LpMaximize)
        w, cap, x = _hard_knapsack(prob, n)

        # Use PuLP 4.x named parameters gapRel and gapAbs (float).
        # This fixes the PyCharm "Expected dict, got float" warning.
        # 0.0 forces HiGHS to run the full time limit to prove the bound.
        stats = prob.solve(HiGHS(msg=False, timeLimit=TIME_LIMIT,
                                 gapRel=0.0, gapAbs=0.0))

        assert stats.status in (LpSolveStatus.Optimal, LpSolveStatus.TimeLimit), (
            f"unexpected {stats.status}; options={stats.solver_options}")
        if stats.status == LpSolveStatus.Optimal:
            continue                              # too easy on this hardware; escalate

        # ---- the contract under test ----
        assert stats.has_solution                          # incumbent despite TimeLimit
        assert stats.best_bound is not None
        assert stats.gap_rel is not None
        assert stats.is_mip

        vals = np.array([x[j].varValue for j in range(n)])
        assert np.all((vals > -1e-6) & (vals < 1 + 1e-6))  # binary within tolerance
        xv = np.rint(vals)
        obj = float(w @ xv)
        assert int(w @ xv) <= cap                          # incumbent is feasible
        assert abs(stats.objective - obj) < 0.5            # reported objective matches
        assert stats.best_bound >= obj - 0.5               # valid upper bound (maximize)
        assert stats.gap_rel >= 0.0
        return

    pytest.skip("HiGHS proved every instance within the limit; raise n or lower TIME_LIMIT")