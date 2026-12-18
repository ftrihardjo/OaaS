"""Lagrangian price of cash (blueprint §5.1 shortcut, §12.4 semantics).

Dualise ONLY the cumulative ledger rows. The problem then separates per SKU:

    L(lambda) = sum_k max_o [ V_o - sum_tau Lambda_tau cash_o,tau ] + sum_t lambda_t CC_t
    Lambda_tau = sum_{t>=tau} lambda_t          (suffix sums -- duals.payment_prices)

because sum_t lambda_t cum_cash[o,t] = sum_tau Lambda_tau cash[o,tau]. L is an UPPER bound on the
master objective: MOV, PO tiers, fees and risk rows are dropped, never tightened. It is loose when
those rows bind -- the master makes the final choice (§12.4). Uses: a bound, a warm-start candidate,
and a fallback price of cash when the LP duals pass is unavailable. The authoritative price shown
to users is the LP dual (duals.ledger_duals), not this heuristic.

Pure numpy: no solver, no IO, deterministic. Coordinate bisection is valid because raising lambda_t
penalises every option's cum_cash[t], so the chosen cumulative spend at week t is non-increasing
(exchange argument), even with negative cash entries (markdown inflows).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from ..contracts import Option
from ..ledger import CashLedger, is_feasible
from ..options import SkuOptions, reduced_cost
from .duals import payment_prices

__all__ = [
    "LagrangianPrice",
    "choose_options",
    "cumulative_spend",
    "early_discount_wins",
    "lagrangian_bound",
    "price_cash",
    "repair",
]


@dataclass(frozen=True)
class LagrangianPrice:
    lam: np.ndarray  # (W,) >= 0, heuristic ledger prices
    payment_prices: np.ndarray  # Lambda_tau, suffix sums of lam
    chosen: dict[str, Option]  # per-SKU argmax RC (may violate MOV/tiers: master decides)
    bound: float  # upper bound on the master objective
    feasible: bool  # chosen respects the cumulative ledger
    repaired: bool  # a greedy downgrade was needed to reach feasibility
    cash_short: bool  # CC_t < 0: already short before buying anything (§12.3)
    cum_spend: np.ndarray  # (W,) cumulative outflow of `chosen`


def choose_options(opts: Mapping[str, SkuOptions], payment_prices: np.ndarray) -> dict[str, Option]:
    """Per-SKU argmax RC_o. Ties: less cash tied up, then earlier index (null is first)."""
    big = np.asarray(payment_prices, dtype=float)
    chosen: dict[str, Option] = {}
    for k in sorted(opts):
        best_j = 0
        best_key: tuple[float, float, int] | None = None
        for j, o in enumerate(opts[k].options):
            key = (reduced_cost(o, big), -float(o.cash.sum()), -j)
            if best_key is None or key > best_key:
                best_j, best_key = j, key
        chosen[k] = opts[k].options[best_j]
    return chosen


def cumulative_spend(chosen: Mapping[str, Option], weeks: int) -> np.ndarray:
    spend = np.zeros(weeks, dtype=float)
    for o in chosen.values():
        spend += o.cash
    return np.cumsum(spend)


def lagrangian_bound(opts: Mapping[str, SkuOptions], capacity: np.ndarray, lam: np.ndarray) -> float:
    """L(lambda) = sum_k max_o RC_o + lambda . CC. Valid upper bound; loose when coupling binds."""
    lam = np.asarray(lam, dtype=float)
    big = payment_prices(lam)
    best = sum(max(reduced_cost(o, big) for o in opts[k].options) for k in opts)
    return float(best + np.dot(lam, np.asarray(capacity, dtype=float)))


def _violation(opts: Mapping[str, SkuOptions], capacity: np.ndarray, lam: np.ndarray, t: int) -> float:
    chosen = choose_options(opts, payment_prices(lam))
    return float(cumulative_spend(chosen, capacity.size)[t] - capacity[t])


def _bisect_week(opts: Mapping[str, SkuOptions], capacity: np.ndarray, lam: np.ndarray, t: int, iters: int, tol: float) -> None:
    """Raise lam[t] until week t is feasible. Monotone in lam[t], so bisection brackets the price."""
    lo = float(lam[t])  # violating
    hi = max(1.0, 2.0 * lo)
    trial = lam.copy()
    for _ in range(60):  # pragma: no branch   (_bisect_week hi-growth)
        trial[t] = hi
        if _violation(opts, capacity, trial, t) <= tol:
            break
        hi *= 2.0
        if hi > 1e9:  # pragma: no cover - null has zero cash; CC_t >= 0 is reachable long before this
            break
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        trial[t] = mid
        if _violation(opts, capacity, trial, t) <= tol:
            hi = mid
        else:
            lo = mid
    lam[t] = hi


def _total_violation(ledger: CashLedger, chosen: Mapping[str, Option]) -> float:
    """Sum of the positive shortfalls across all weeks. Repair must strictly decrease this."""
    left = ledger.capacity - cumulative_spend(chosen, ledger.weeks)
    return float(np.sum(np.maximum(-left, 0.0)))


def repair(
    opts: Mapping[str, SkuOptions], ledger: CashLedger, chosen: dict[str, Option], *, max_steps: int = 1000
) -> tuple[dict[str, Option], bool]:
    """Greedy downgrade to feasibility, priced by value lost per unit of shortfall relieved.

    A candidate is accepted only when it strictly reduces the TOTAL shortfall across every week.
    Scoring on value alone lets two equal-value options that each break a different week swap for
    ever; the monotone potential makes that impossible and bounds the work by the option count.
    With CC >= 0 the null option always relieves the worst week, so this terminates feasible.
    """
    chosen = dict(chosen)
    repaired = False
    for _ in range(max_steps):  # pragma: no branch
        left = ledger.capacity - cumulative_spend(chosen, ledger.weeks)
        if np.all(left >= -1e-9):
            break
        current = float(np.sum(np.maximum(-left, 0.0)))
        t = int(np.argmin(left))
        best: tuple[float, str, Option] | None = None
        for k, cur in chosen.items():
            if float(cur.cum_cash[t]) <= 0.0:
                continue
            for alt in opts[k].options:
                if alt is cur:
                    continue
                trial = _total_violation(ledger, {**chosen, k: alt})
                if trial >= current - 1e-12:
                    continue  # never accept a non-improving swap: no cycles
                score = max(0.0, cur.value - alt.value) / (current - trial)
                if best is None or score < best[0]:
                    best = (score, k, alt)
        if best is None:  # pragma: no cover - CC >= 0 always leaves an improving downgrade
            break
        chosen[best[1]] = best[2]
        repaired = True
    return chosen, repaired


def price_cash(
    opts: Mapping[str, SkuOptions], ledger: CashLedger, *, sweeps: int = 4, iters: int = 60, tol: float = 1e-9
) -> LagrangianPrice:
    """Coordinate bisection on lambda_t, week by week, then a greedy repair if sweeps did not converge.

    Raising lambda_t can push payments into later weeks, so earlier fixes may need revisiting: sweep.
    """
    W = ledger.weeks
    capacity = np.asarray(ledger.capacity, dtype=float)
    lam = np.zeros(W, dtype=float)
    if ledger.is_short:
        chosen = {k: opts[k].options[0] for k in sorted(opts)}  # null first by construction
        return LagrangianPrice(
            lam,
            payment_prices(lam),
            chosen,
            lagrangian_bound(opts, capacity, lam),
            False,
            False,
            True,
            cumulative_spend(chosen, W),
        )
    for _ in range(sweeps):  # pragma: no branch   (price_cash)
        touched = False
        for t in range(W):
            if _violation(opts, capacity, lam, t) > tol:
                _bisect_week(opts, capacity, lam, t, iters, tol)
                touched = True
        if not touched:
            break
    big = payment_prices(lam)
    chosen = choose_options(opts, big)
    repaired = False
    if not is_feasible(ledger, list(chosen.values()), tol=tol):
        chosen, repaired = repair(opts, ledger, chosen)
    return LagrangianPrice(
        lam,
        big,
        chosen,
        lagrangian_bound(opts, capacity, lam),
        is_feasible(ledger, list(chosen.values()), tol=1e-6),
        repaired,
        False,
        cumulative_spend(chosen, W),
    )


def early_discount_wins(discount_rate: float, payment_prices: np.ndarray, te: int, tl: int) -> bool:
    """EXACT early-payment rule (§12.4), for explanations only -- the master chooses terms itself.

    Pay C(1-d) at te or C at tl. Comparing reduced costs:
        early wins iff  d (1 + Lambda_te) > Lambda_te - Lambda_tl.
    The blueprint's shorthand "d > sum lambda_t" drops the (1 + Lambda_te) factor: the discount also
    shrinks the priced outflow, so the shorthand is conservative and can flip near the boundary.
    (Your test_duals.py already encodes this exact algebra; this helper matches it.)
    """
    big = np.asarray(payment_prices, dtype=float)
    if not 0 <= te < tl <= big.size:
        raise ValueError("need 0 <= te < tl <= len(payment_prices)")
    if not 0.0 <= discount_rate < 1.0:
        raise ValueError("discount_rate must be in [0, 1)")
    return bool(discount_rate * (1.0 + big[te]) > big[te] - big[tl])
