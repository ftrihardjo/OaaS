"""Solve orchestration (blueprint §5.8): every solve in a subprocess with a hard timeout and a
memory cap; carry the input snapshot hash, model version and solver status/gap with the plan.

The engine stays pure: this module returns a PlanResult holding everything the planning service
needs to persist (input_hash, model_version, wall_seconds, lp_objective, diagnostics). It writes
nothing itself. MasterModel wraps a live HiGHS object and is NOT picklable, so the child rebuilds
the model from picklable inputs (Option/SkuOptions/SupplierTerms/CashLedger are plain dataclasses
with numpy arrays).

Fences, inner to outer:
  1. HiGHS time_limit + mip_rel_gap  -> best incumbent with its gap (solve_master)
  2. RLIMIT_AS in the child          -> MemoryError -> MEMORY_CAP (Linux; skipped elsewhere)
  3. parent hard fence               -> terminate/kill -> KILLED (default time_limit + 60 s)
A child SIGKILL (-9) without a message is reported as MEMORY_CAP (OOM-killer heuristic).
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import queue
import time
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, cast

import numpy as np

from ..contracts import Option, PlanResult, PlanStatus, SupplierTerms
from ..ledger import CashLedger
from ..options import SkuOptions
from .duals import ledger_duals, payment_prices, reduced_costs
from .master import build_master, solve_master

MODEL_VERSION = "oaas-master-12.3-r2"  # bump when the model math changes (§12.8)

__all__ = ["MODEL_VERSION", "run_solve", "snapshot_hash", "solve_inline"]


def _h_float(h: Any, x: float) -> None:
    h.update(np.float64(x).tobytes())


def _h_str(h: Any, s: str) -> None:
    b = s.encode("utf-8")
    h.update(len(b).to_bytes(4, "big"))
    h.update(b)


def _h_arr(h: Any, a: np.ndarray | None) -> None:
    if a is None:
        h.update(b"\x00")
        return
    h.update(b"\x01")
    arr = np.ascontiguousarray(a, dtype=np.float64)
    h.update(str(arr.shape).encode())
    h.update(arr.tobytes())


def _h_option(h: Any, o: Option) -> None:
    _h_str(h, o.sku)
    _h_str(h, str(o.kind))
    _h_str(h, o.supplier or "")
    h.update(int(o.tier if o.tier is not None else -1).to_bytes(4, "big", signed=True))
    h.update(int(o.qty).to_bytes(8, "big", signed=True))
    for x in (o.value, o.spend, o.qual, o.vol, o.service_level, o.expected_waste, o.stock_units):
        _h_float(h, x)
    h.update(int(o.price_change).to_bytes(4, "big", signed=True))
    _h_arr(h, o.cash)
    _h_arr(h, o.scenario_margin)
    _h_arr(h, o.scenario_sold)


def snapshot_hash(
    opts: Mapping[str, SkuOptions],
    suppliers: Mapping[str, SupplierTerms],
    ledger: CashLedger,
    scenario_weights: np.ndarray,
    *,
    build_kwargs: Mapping[str, Any] | None = None,
    model_version: str = MODEL_VERSION,
    scenario_seed: int | None = None,
) -> str:
    """Canonical sha256 of everything the master consumes, plus model version and scenario seed.

    Order-independent (keys sorted), dtype-normalised, independent of dict insertion order and of
    pickling protocol. Lead-time quantile functions are NOT hashed: the master never reads them --
    their effect is already inside the generated options.
    """
    h = hashlib.sha256()
    _h_str(h, model_version)
    h.update(int(scenario_seed if scenario_seed is not None else -1).to_bytes(8, "big", signed=True))
    _h_str(h, json.dumps(dict(build_kwargs or {}), sort_keys=True, default=str))
    _h_arr(h, ledger.capacity)
    _h_arr(h, ledger.receipts_q)
    _h_arr(h, ledger.payables_cum)
    for x in (ledger.opening_cash, ledger.min_balance, ledger.kappa):
        _h_float(h, x)
    _h_arr(h, np.asarray(scenario_weights, dtype=float))
    for s in sorted(suppliers):
        t = suppliers[s]
        _h_str(h, s)
        for x in (t.mov, t.fixed_fee):
            _h_float(h, x)
        h.update(int(t.payment_term_weeks).to_bytes(4, "big", signed=True))
        for tier in t.tiers:
            _h_float(h, tier.min_qualifying)
            _h_float(h, tier.unit_discount)
    for k in sorted(opts):
        so = opts[k]
        _h_str(h, k)
        h.update(int(so.cap).to_bytes(8, "big", signed=True))
        for o in so.options:
            _h_option(h, o)
    return h.hexdigest()


def solve_inline(
    opts: Mapping[str, SkuOptions],
    suppliers: Mapping[str, SupplierTerms],
    ledger: CashLedger,
    scenario_weights: np.ndarray,
    *,
    build_kwargs: Mapping[str, Any] | None = None,
    time_limit: float = 30.0,
    gap: float = 0.01,
    with_duals: bool = True,
    input_hash: str = "",
    model_version: str = MODEL_VERSION,
    scenario_seed: int | None = None,
) -> PlanResult:
    """Build + solve + duals in THIS process. Tests and the CLI use it; production uses run_solve."""
    h = input_hash or snapshot_hash(
        opts,
        suppliers,
        ledger,
        scenario_weights,
        build_kwargs=build_kwargs,
        model_version=model_version,
        scenario_seed=scenario_seed,
    )
    if ledger.is_short:  # §12.3: report the shortfall, do not return "infeasible"
        return PlanResult(
            PlanStatus.CASH_SHORT,
            input_hash=h,
            model_version=model_version,
            diagnostics=(f"cash already short in weeks {ledger.shortfall_weeks}; no plan computed",),
        )
    model = build_master(opts, suppliers, ledger, np.asarray(scenario_weights, dtype=float), **(build_kwargs or {}))
    plan = solve_master(model, time_limit=time_limit, gap=gap, input_hash=h)
    if with_duals and plan.status in (PlanStatus.OPTIMAL, PlanStatus.FEASIBLE):
        try:
            lam = ledger_duals(model)
            plan = replace(
                plan,
                cash_duals=lam,
                reduced_costs=reduced_costs(model, payment_prices(lam)),
                lp_objective=float(model.highs.getObjectiveValue()),
            )
        except Exception as exc:  # explanations must never sink a feasible plan
            plan = replace(plan, diagnostics=(*plan.diagnostics, f"duals unavailable: {exc!r}"))
    return replace(plan, model_version=model_version)


def _apply_memory_cap(mem_cap_mb: int | None) -> str | None:
    """RLIMIT_AS inside the child, AFTER imports (numpy/HiGHS mappings must survive). Linux only."""
    if mem_cap_mb is None or mem_cap_mb <= 0:
        return None
    try:
        import resource  # noqa: PLC0415
    except ImportError:
        return "memory cap skipped: resource module unavailable on this platform"
    if not hasattr(resource, "RLIMIT_AS") or not hasattr(resource, "setrlimit"):
        return "memory cap skipped: RLIMIT_AS unsupported on this platform"
    lim = int(mem_cap_mb) * 1024 * 1024
    try:
        getattr(resource, "setrlimit")(resource.RLIMIT_AS, (lim, lim))
    except (ValueError, OSError) as exc:
        return f"memory cap not applied: {exc!r}"
    return None


def _child_main(q: Any, payload: dict[str, Any]) -> None:
    """Top-level (picklable) child entry. Puts exactly one message, then exits."""
    diag = _apply_memory_cap(payload.pop("mem_cap_mb", None))
    try:
        plan = solve_inline(**payload)
        if diag:
            plan = replace(plan, diagnostics=(*plan.diagnostics, diag))
        q.put(("ok", plan))
    except MemoryError:
        q.put(("err", PlanStatus.MEMORY_CAP, "child hit the address-space cap"))
    except Exception as exc:
        q.put(("err", PlanStatus.ERROR, repr(exc)))


def _no_message_result(exitcode: int | None, h: str, model_version: str, wall: float) -> PlanResult:
    status = PlanStatus.MEMORY_CAP if exitcode == -9 else PlanStatus.ERROR
    return PlanResult(
        status,
        input_hash=h,
        model_version=model_version,
        wall_seconds=wall,
        diagnostics=(f"child exited with code {exitcode} without reporting a result",),
    )


def _terminate(proc: Any) -> None:
    proc.terminate()
    proc.join(5.0)
    if proc.is_alive():  # pragma: no cover - terminate() practically always suffices
        proc.kill()
        proc.join(5.0)


def _await_message(proc: Any, q: Any, fence: float, t0: float) -> Any:
    """Drain the queue WHILE the child runs, then join. Joining first deadlocks on Windows: the
    child's feeder thread blocks on a full pipe and the child never exits (multiprocessing docs,
    'Joining processes that use queues'). Returns the message, or None on fence expiry / silent exit."""
    deadline = t0 + fence
    while True:
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            return None
        try:
            return q.get(timeout=min(0.25, remaining))
        except queue.Empty:
            if not proc.is_alive():
                try:
                    return q.get(timeout=1.0)  # feeder may flush just after the liveness check
                except queue.Empty:
                    return None


def _finish(proc: Any, msg: Any, h: str, model_version: str, wall: float) -> PlanResult:
    proc.join(5.0)
    if proc.is_alive():  # pragma: no cover - the child puts its message as its last act
        _terminate(proc)
    if msg[0] == "ok":
        return replace(cast(PlanResult, msg[1]), wall_seconds=wall)
    return PlanResult(msg[1], input_hash=h, model_version=model_version, wall_seconds=wall, diagnostics=(msg[2],))


def _resolve(proc: Any, msg: Any, h: str, model_version: str, wall: float, fence: float, t0: float) -> PlanResult:
    """Message -> finish; None + alive -> KILLED; None + dead -> silent-exit mapping."""
    if msg is not None:
        return _finish(proc, msg, h, model_version, wall)
    if proc.is_alive():
        _terminate(proc)
        return PlanResult(
            PlanStatus.KILLED,
            input_hash=h,
            model_version=model_version,
            wall_seconds=time.perf_counter() - t0,
            diagnostics=(f"hard fence of {fence:.3f}s exceeded; child terminated",),
        )
    return _no_message_result(proc.exitcode, h, model_version, wall)


def run_solve(
    opts: Mapping[str, SkuOptions],
    suppliers: Mapping[str, SupplierTerms],
    ledger: CashLedger,
    scenario_weights: np.ndarray,
    *,
    build_kwargs: Mapping[str, Any] | None = None,
    time_limit: float = 30.0,
    gap: float = 0.01,
    with_duals: bool = True,
    mem_cap_mb: int | None = 2048,
    hard_timeout_s: float | None = None,
    model_version: str = MODEL_VERSION,
    scenario_seed: int | None = None,
) -> PlanResult:
    """Solve in a spawned subprocess under a hard fence. Never raises on solver failure: the status
    and diagnostics carry the outcome. Cash-short ledgers return CASH_SHORT without spawning."""
    h = snapshot_hash(
        opts,
        suppliers,
        ledger,
        scenario_weights,
        build_kwargs=build_kwargs,
        model_version=model_version,
        scenario_seed=scenario_seed,
    )
    if ledger.is_short:
        return PlanResult(
            PlanStatus.CASH_SHORT,
            input_hash=h,
            model_version=model_version,
            diagnostics=(f"cash already short in weeks {ledger.shortfall_weeks}; no plan computed",),
        )
    payload: dict[str, Any] = dict(
        opts=dict(opts),
        suppliers=dict(suppliers),
        ledger=ledger,
        scenario_weights=np.asarray(scenario_weights, dtype=float),
        build_kwargs=dict(build_kwargs or {}),
        time_limit=time_limit,
        gap=gap,
        with_duals=with_duals,
        input_hash=h,
        model_version=model_version,
        scenario_seed=scenario_seed,
        mem_cap_mb=mem_cap_mb,
    )
    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_child_main, args=(q, payload), daemon=True)
    fence = float(hard_timeout_s) if hard_timeout_s is not None else float(time_limit) + 60.0
    t0 = time.perf_counter()
    proc.start()
    try:
        msg = _await_message(proc, q, fence, t0)
        wall = time.perf_counter() - t0
        return _resolve(proc, msg, h, model_version, wall, fence, t0)
    finally:
        q.close()
