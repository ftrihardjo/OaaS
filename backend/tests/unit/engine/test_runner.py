"""Runner tests. Spawn-backed tests are marked `solver`; branch tests run everywhere."""

import queue
import sys
import time
import types
from dataclasses import replace

import numpy as np
import pytest

from src.engine.contracts import CashInputs, Option, PlanResult, PlanStatus, PriceTier
from src.engine.ledger import CashLedger, baseline_receipts, build_ledger
from src.engine.milp import runner
from src.engine.milp.runner import (
    MODEL_VERSION,
    _apply_memory_cap,
    _await_message,
    _child_main,
    _finish,
    run_solve,
    snapshot_hash,
    solve_inline,
)
from src.engine.options import SkuOptions, generate_options
from src.engine.synth import three_sku_two_supplier

pytestmark = pytest.mark.solver


@pytest.fixture(scope="module")
def case():
    m = three_sku_two_supplier()
    scn = m.make_scenarios(n_scenarios=32)
    opts = generate_options(scn, m.economics, m.supply, m.suppliers, weeks=4, review_days=m.review_days)
    led = build_ledger(m.cash, baseline_receipts(scn, m.economics, weeks=4), scn.weights, 0.2)
    return opts, m.suppliers, led, scn.weights


def test_subprocess_matches_inline(case):
    opts, sup, led, w = case
    a = solve_inline(opts, sup, led, w)
    b = run_solve(opts, sup, led, w)
    assert a.status is b.status is PlanStatus.OPTIMAL
    assert a.objective == pytest.approx(b.objective, abs=1e-9)
    assert {k: o.qty for k, o in a.chosen.items()} == {k: o.qty for k, o in b.chosen.items()}
    assert a.input_hash == b.input_hash != ""
    assert b.model_version == MODEL_VERSION and b.wall_seconds > 0.0
    assert b.lp_objective >= b.objective - 1e-6
    np.testing.assert_allclose(a.cash_duals, b.cash_duals, atol=1e-9)


def test_hash_is_canonical_and_sensitive(case):
    opts, sup, led, w = case
    h0 = snapshot_hash(opts, sup, led, w)
    rev_o = dict(reversed(list(opts.items())))
    rev_s = dict(reversed(list(sup.items())))
    assert snapshot_hash(rev_o, rev_s, led, w) == h0  # insertion order irrelevant
    so = opts["A"]
    bumped = dict(opts)
    bumped["A"] = SkuOptions("A", (replace(so.options[0], value=so.options[0].value + 1.0), *so.options[1:]), so.cap)
    assert snapshot_hash(bumped, sup, led, w) != h0
    tighter = CashLedger(
        led.capacity + 1.0, led.receipts_q, led.payables_cum, led.opening_cash, led.min_balance, led.kappa
    )
    assert snapshot_hash(opts, sup, tighter, w) != h0
    sup2 = dict(sup)
    sup2["S1"] = replace(sup["S1"], tiers=(PriceTier(0.0, 0.0), PriceTier(2500.0, 0.05)))
    assert snapshot_hash(opts, sup2, led, w) != h0
    assert snapshot_hash(opts, sup, led, w, model_version="other") != h0
    assert snapshot_hash(opts, sup, led, w, scenario_seed=1) != h0
    assert snapshot_hash(opts, sup, led, w, build_kwargs={"volume_cap": 5.0}) != h0


def test_hash_handles_null_options_and_empty_suppliers():
    tiny = {"N": SkuOptions("N", (Option.null("N", 2),), 0)}  # None scenario arrays, no supplier/tier
    led = build_ledger(CashInputs(10.0, 0.0, np.zeros(2), np.zeros(2)))
    assert len(snapshot_hash(tiny, {}, led, np.array([1.0]))) == 64


def test_cash_short_is_reported_without_spawning(case):
    opts, sup, led, w = case
    broke = CashLedger(np.full(4, -1.0), led.receipts_q, led.payables_cum, led.opening_cash, led.min_balance, led.kappa)
    for fn in (solve_inline, run_solve):
        plan = fn(opts, sup, broke, w)
        assert plan.status is PlanStatus.CASH_SHORT and not plan.chosen
        assert "weeks" in plan.diagnostics[0] and plan.input_hash and plan.model_version == MODEL_VERSION


def test_hard_fence_kills_the_child(case):
    opts, sup, led, w = case
    plan = run_solve(opts, sup, led, w, hard_timeout_s=0.05)  # spawn + imports alone exceed 50 ms
    assert plan.status is PlanStatus.KILLED
    assert "hard fence" in plan.diagnostics[0] and plan.wall_seconds >= 0.05


def test_child_build_error_is_reported_not_raised(case):
    opts, sup, led, w = case
    plan = run_solve(opts, sup, led, w, build_kwargs={"volume_cap": "not-a-number"})
    assert plan.status is PlanStatus.ERROR and plan.diagnostics and plan.input_hash


def test_with_duals_off_and_infeasible_skip_the_duals_pass(case):
    opts, sup, led, w = case
    off = solve_inline(opts, sup, led, w, with_duals=False)
    assert off.status is PlanStatus.OPTIMAL and off.cash_duals is None and off.lp_objective is None
    bad = solve_inline(opts, sup, led, w, build_kwargs={"volume_cap": -1.0})
    assert bad.status is PlanStatus.INFEASIBLE and bad.cash_duals is None


def test_duals_failure_never_sinks_a_feasible_plan(case, monkeypatch):
    opts, sup, led, w = case

    def boom(*a, **k):
        raise RuntimeError("no duals for you")

    monkeypatch.setattr(runner, "ledger_duals", boom)
    plan = solve_inline(opts, sup, led, w)
    assert plan.status is PlanStatus.OPTIMAL and plan.cash_duals is None
    assert any("duals unavailable" in d for d in plan.diagnostics)


# ------------------------------------------------------------------ memory cap helper branches
def test_memory_cap_disabled():
    assert _apply_memory_cap(None) is None and _apply_memory_cap(0) is None and _apply_memory_cap(-5) is None


def _fake_resource(monkeypatch, *, has_rlimit=True, setrlimit=None):
    mod = types.SimpleNamespace()
    if has_rlimit:
        mod.RLIMIT_AS = 9
    if setrlimit is not None:
        mod.setrlimit = setrlimit
    monkeypatch.setitem(sys.modules, "resource", mod)  # engine's `import resource` picks this up
    return mod


def test_memory_cap_applied(monkeypatch):
    seen = {}
    _fake_resource(monkeypatch, setrlimit=lambda which, lim: seen.update(which=which, lim=lim))
    assert _apply_memory_cap(256) is None
    assert seen["lim"] == (256 * 1024 * 1024, 256 * 1024 * 1024)


def test_memory_cap_refused(monkeypatch):
    def refuse(*a):
        raise OSError("nope")

    _fake_resource(monkeypatch, setrlimit=refuse)
    assert "not applied" in _apply_memory_cap(256)


def test_memory_cap_unsupported_platform(monkeypatch):
    _fake_resource(monkeypatch, has_rlimit=False)
    assert "unsupported" in _apply_memory_cap(256)


def test_memory_cap_no_resource_module(monkeypatch):
    monkeypatch.setitem(sys.modules, "resource", None)
    assert "unavailable" in _apply_memory_cap(256)


# ------------------------------------------------------------------ child entry + collection branches
class _Q:
    def __init__(self):
        self.msgs = []

    def put(self, m):
        self.msgs.append(m)


def test_child_main_ok_and_diagnostic(monkeypatch):
    dummy = PlanResult(PlanStatus.OPTIMAL, objective=1.0)
    monkeypatch.setattr(runner, "solve_inline", lambda **kw: dummy)
    q = _Q()
    _child_main(q, dict(mem_cap_mb=None))
    assert q.msgs[0] == ("ok", dummy)
    monkeypatch.setattr(runner, "_apply_memory_cap", lambda mb: "cap note")
    q2 = _Q()
    _child_main(q2, dict(mem_cap_mb=None))
    assert "cap note" in q2.msgs[0][1].diagnostics


def test_child_main_memory_and_error(monkeypatch):
    def oom(**kw):
        raise MemoryError()

    monkeypatch.setattr(runner, "solve_inline", oom)
    q = _Q()
    _child_main(q, dict(mem_cap_mb=None))
    assert q.msgs[0][1] is PlanStatus.MEMORY_CAP

    def bad(**kw):
        raise ValueError("boom")

    monkeypatch.setattr(runner, "solve_inline", bad)
    q2 = _Q()
    _child_main(q2, dict(mem_cap_mb=None))
    assert q2.msgs[0][1] is PlanStatus.ERROR and "boom" in q2.msgs[0][2]


def test_await_message_returns_put():
    proc = types.SimpleNamespace(is_alive=lambda: True)

    class Q:
        def get(self, timeout):
            return ("ok", "m")

    assert _await_message(proc, Q(), 5.0, time.perf_counter()) == ("ok", "m")


def test_await_message_polls_until_put():
    proc = types.SimpleNamespace(is_alive=lambda: True)

    class Q:
        def __init__(self):
            self.n = 0

        def get(self, timeout):
            self.n += 1
            if self.n < 3:
                raise queue.Empty
            return ("ok", "m")

    assert _await_message(proc, Q(), 5.0, time.perf_counter()) == ("ok", "m")


def test_await_message_fence_expiry():
    proc = types.SimpleNamespace(is_alive=lambda: True)

    class Q:
        def get(self, timeout):
            raise queue.Empty

    assert _await_message(proc, Q(), 0.0, time.perf_counter() - 1.0) is None


def test_await_message_child_died_silent():
    proc = types.SimpleNamespace(is_alive=lambda: False, exitcode=1)

    class Q:
        def get(self, timeout):
            raise queue.Empty

    assert _await_message(proc, Q(), 5.0, time.perf_counter()) is None


def test_await_message_flush_after_death():
    proc = types.SimpleNamespace(is_alive=lambda: False)

    class Q:
        def __init__(self):
            self.n = 0

        def get(self, timeout):
            self.n += 1
            if self.n == 1:
                raise queue.Empty
            return ("ok", "m")

    assert _await_message(proc, Q(), 5.0, time.perf_counter()) == ("ok", "m")


def test_finish_ok_and_err():
    proc = types.SimpleNamespace(join=lambda s: None, is_alive=lambda: False)
    ok = PlanResult(PlanStatus.OPTIMAL, objective=3.0)
    got = _finish(proc, ("ok", ok), "h", "v", 1.5)
    assert got.objective == 3.0 and got.wall_seconds == 1.5
    got = _finish(proc, ("err", PlanStatus.ERROR, "detail"), "h", "v", 2.0)
    assert got.status is PlanStatus.ERROR and got.diagnostics == ("detail",) and got.input_hash == "h"


# tests/unit/engine/test_runner.py  (covers runner.py:192-193, the silent-exit mapping + its ternary)
def test_no_message_result_maps_exitcode():
    from src.engine.milp.runner import _no_message_result
    assert _no_message_result(-9, "h", "v", 1.0).status is PlanStatus.MEMORY_CAP
    assert _no_message_result(1, "h", "v", 1.0).status is PlanStatus.ERROR


def test_resolve_silent_death_maps_exitcode():
    proc = types.SimpleNamespace(is_alive=lambda: False, exitcode=-9)
    assert runner._resolve(proc, None, "h", "v", 1.0, 90.0, time.perf_counter()).status is PlanStatus.MEMORY_CAP
    proc2 = types.SimpleNamespace(is_alive=lambda: False, exitcode=1)
    assert runner._resolve(proc2, None, "h", "v", 1.0, 90.0, time.perf_counter()).status is PlanStatus.ERROR


def test_resolve_fence_kills(monkeypatch):
    monkeypatch.setattr(runner, "_terminate", lambda p: None)
    proc = types.SimpleNamespace(is_alive=lambda: True)
    got = runner._resolve(proc, None, "h", "v", 1.0, 90.0, time.perf_counter())
    assert got.status is PlanStatus.KILLED