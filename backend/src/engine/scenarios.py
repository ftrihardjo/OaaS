"""Scenario generation: Gaussian-copula demand paths + shared lead-time shocks + reduction.

Dependence (all via standard normals, then u = Phi(z) and the inverse transform Q(u) of each marginal):

    z_{i,d} = sqrt(rho_global) * g  +  sqrt(rho_sku) * s_i  +  sqrt(1 - rho_global - rho_sku) * e_{i,d}

  g: one shock per scenario shared by all SKUs and days   (market-wide demand swings)
  s_i: one shock per SKU and scenario shared across days  (persistent SKU level error)
  e_{i,d}: idiosyncratic daily noise
  => corr(day d, day d' same SKU) = rho_global + rho_sku; corr(different SKUs) = rho_global.

Lead time of SKU i with supplier s:  z = sqrt(rho_lead) * l_s + sqrt(1 - rho_lead) * m_i  ->  L = round(Q_{L,s}(Phi(z))),
so every SKU of a supplier sees (mostly) the same delay in a scenario.

Common random numbers: each SKU's stream is seeded by (seed, crc32(sku_key)), so adding or removing other SKUs
never changes an existing SKU's draws, and one ScenarioSet is reused for every option, curve and policy.
Every stream (global shock, each supplier, each SKU) is independent, so CRN is stable when SKUs or suppliers are
added or removed. Samplers: "mc" (optionally antithetic), "lhs" (Latin hypercube), "sobol" (scrambled, applied within
each SKU's block of dimensions; n is rounded up to a power of two).
"""

from __future__ import annotations

import zlib
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.stats import norm, qmc

from .contracts import ScenarioSet
from .quantile import QuantileFunction

_EPS = 1e-9
Demand = "QuantileFunction | Sequence[QuantileFunction]"  # stationary QF or a cyclic per-day sequence (e.g. 7 weekdays)


def _stream(seed: int, tag: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([seed, zlib.crc32(tag.encode())]))


def _uniform_block(sampler: str, n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if sampler == "mc":
        u = rng.random((n, d))
    elif sampler == "lhs":
        u = qmc.LatinHypercube(d=d, seed=rng).random(n)
    elif sampler == "sobol":
        u = qmc.Sobol(d=d, scramble=True, seed=rng).random_base2(int(np.log2(n)))
        # Independently scrambled Sobol blocks stay row-aligned (the r-th point of every block is the same
        # bit-reversal of r), which would correlate separate blocks. A random row permutation decouples them
        # while keeping the within-block (across-dimension) low-discrepancy structure.
        u = u[rng.permutation(n)]
    else:
        raise ValueError(f"unknown sampler {sampler!r}")
    return np.clip(u, _EPS, 1.0 - _EPS)


def _normals(sampler: str, n_draw: int, d: int, rng: np.random.Generator, antithetic: bool) -> np.ndarray:
    z = norm.ppf(_uniform_block(sampler, n_draw, d, rng))
    return np.vstack([z, -z]) if antithetic else z


def generate_scenarios(
    sku_keys: Sequence[str],
    demand_qfs: Sequence,
    supplier_of: Sequence[str],
    lead_qfs: Mapping[str, QuantileFunction],
    *,
    horizon: int,
    n_scenarios: int,
    seed: int = 0,
    review_days: int = 7,
    rho_global: float = 0.15,
    rho_sku: float = 0.25,
    rho_lead: float = 0.8,
    sampler: str = "sobol",
    antithetic: bool = False,
    min_lead_days: int = 1,
    integer_demand: bool = True,
) -> ScenarioSet:
    """Daily demand paths (R, N, H) and lead times (R, N) with equal weights.

    Memory is 4*R*N*H bytes (float32): generate per tenant/batch, then reduce_scenarios() before the MILP."""
    N = len(sku_keys)
    if N < 1:
        raise ValueError("at least one SKU is required")
    if not isinstance(n_scenarios, (int, np.integer)) or n_scenarios < 1:
        raise ValueError("n_scenarios must be a positive integer")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if review_days < 0 or min_lead_days < 0:
        raise ValueError("review_days and min_lead_days must be non-negative")
    if not (len(demand_qfs) == N == len(supplier_of)):
        raise ValueError("sku_keys, demand_qfs and supplier_of must have equal length")
    if rho_global < 0 or rho_sku < 0 or rho_global + rho_sku >= 1 or not 0 <= rho_lead <= 1:
        raise ValueError("need rho_global, rho_sku >= 0 with rho_global + rho_sku < 1, and 0 <= rho_lead <= 1")
    if antithetic and (sampler != "mc" or n_scenarios % 2):
        raise ValueError("antithetic sampling needs sampler='mc' and an even n_scenarios")
    if horizon <= review_days + min_lead_days:
        raise ValueError("horizon must exceed review_days + min_lead_days")
    missing = set(supplier_of) - set(lead_qfs)
    if missing:
        raise ValueError(f"no lead-time quantile function for suppliers {sorted(missing)}")

    R = n_scenarios
    if sampler == "sobol":
        R = 1 << int(np.ceil(np.log2(max(2, n_scenarios))))
    n_draw = R // 2 if antithetic else R
    a, b = np.sqrt(rho_global), np.sqrt(rho_sku)
    c = np.sqrt(1.0 - rho_global - rho_sku)
    suppliers = sorted(set(supplier_of))

    zg = _normals(sampler, n_draw, 1, _stream(seed, "__global__"), antithetic)[:, 0]
    zsup = {s: _normals(sampler, n_draw, 1, _stream(seed, f"supplier:{s}"), antithetic)[:, 0] for s in suppliers}

    daily = np.empty((R, N, horizon), dtype=np.float32)
    lead = np.empty((R, N), dtype=np.int32)
    max_lead = horizon - review_days
    clipped = 0
    for i, key in enumerate(sku_keys):
        z = _normals(sampler, n_draw, horizon + 2, _stream(seed, f"sku:{key}"), antithetic)
        zs, zl, e = z[:, 0], z[:, 1], z[:, 2:]
        u_day = np.clip(norm.cdf(a * zg[:, None] + b * zs[:, None] + c * e), _EPS, 1 - _EPS)
        qf = demand_qfs[i]
        if isinstance(qf, QuantileFunction):
            d = qf.ppf(u_day)
        else:
            d = np.empty_like(u_day)
            for t in range(horizon):
                d[:, t] = qf[t % len(qf)].ppf(u_day[:, t])
        daily[:, i, :] = np.rint(d) if integer_demand else d
        s = supplier_of[i]
        zlead = np.sqrt(rho_lead) * zsup[s] + np.sqrt(1.0 - rho_lead) * zl
        L = np.rint(lead_qfs[s].ppf(norm.cdf(zlead)))
        clipped += int(np.count_nonzero((L > max_lead) | (L < min_lead_days)))
        lead[:, i] = np.clip(L, min_lead_days, max_lead)

    return ScenarioSet(
        keys=tuple(sku_keys),
        daily=daily,
        lead_days=lead,
        weights=np.full(R, 1.0 / R),
        seed=seed,
        meta=dict(
            sampler=sampler,
            requested_n=n_scenarios,
            antithetic=antithetic,
            review_days=review_days,
            rho_global=rho_global,
            rho_sku=rho_sku,
            rho_lead=rho_lead,
            lead_clipped_frac=clipped / max(1, R * N),
        ),
    )


def protection_demand(scn: ScenarioSet, review_days: int) -> np.ndarray:
    """(R, N) demand over lead time + review period in each scenario."""
    R, N, H = scn.daily.shape
    idx = scn.lead_days.astype(int) + review_days
    if np.any(idx > H):
        raise ValueError("horizon too short for lead time + review period; regenerate with a longer horizon")
    cs = np.concatenate([np.zeros((R, N, 1)), np.cumsum(scn.daily, axis=2, dtype=np.float64)], axis=2)
    return np.take_along_axis(cs, idx[:, :, None], axis=2)[:, :, 0]


def reduce_scenarios(scn: ScenarioSet, k: int, review_days: int, *, lead_weight: float = 0.5, chunk: int = 256) -> ScenarioSet:
    """Fast forward selection (Kantorovich distance): keep k real scenarios and move the probability of each
    dropped scenario to its nearest kept one. Deterministic (no RNG); features are standardized protection-interval
    demand per SKU plus lead time (down-weighted by lead_weight). Use ~20-50 scenarios in the master MILP."""
    R = scn.n_scenarios
    if k >= R:
        return scn
    if k < 1:
        raise ValueError("k must be >= 1")
    dem = protection_demand(scn, review_days)
    lead = scn.lead_days.astype(float)

    def z(x: np.ndarray) -> np.ndarray:
        sd = x.std(axis=0)
        return (x - x.mean(axis=0)) / np.where(sd > 0, sd, 1.0)

    F = np.hstack([z(dem), lead_weight * z(lead)])
    G = F @ F.T
    sq = np.diag(G)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2.0 * G, 0.0)).astype(np.float32)
    w = scn.weights
    sel = [int(np.argmin(w @ D))]
    m = D[:, sel[0]].copy()
    while len(sel) < k:
        costs = np.empty(R)
        for s in range(0, R, chunk):
            costs[s : s + chunk] = (w[:, None] * np.minimum(m[:, None], D[:, s : s + chunk])).sum(axis=0)
        costs[sel] = np.inf
        u = int(np.argmin(costs))
        sel.append(u)
        m = np.minimum(m, D[:, u])
    sel = sorted(sel)
    nearest = np.argmin(D[:, sel], axis=1)
    new_w = np.bincount(nearest, weights=w, minlength=len(sel))
    return scn.subset(
        sel,
        new_w,
        meta=dict(
            reduced_from=R, reduction="fast_forward_selection", kantorovich_distance=float(w @ m), selected_idx=tuple(sel)
        ),
    )
