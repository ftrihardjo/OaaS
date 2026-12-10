"""Quantile-function utilities (pure numpy; no DB, no framework imports).

A QuantileFunction is a monotone piecewise-linear map u -> Q(u) on [0, 1], built from model quantiles
(for example Timestral's 21 levels) plus two anchor knots at u=0 and u=1:

  * non-crossing is enforced by sorting the values (monotone rearrangement),
  * the lower anchor extends the first segment's slope down to u=0 but never below `floor` (default 0),
  * the upper anchor extends the last segment's slope up to u=1, so tails are finite.

cdf() is the generalized inverse of ppf(), computed in closed form (increments below 1e-12 of the
largest supplied value count as ties): atoms (flat segments, e.g. P(D=0) for intermittent demand)
are handled and F is right-continuous.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike

# Timestral's documented output grid: 0.01, 0.05, 0.10, ..., 0.95, 0.99
DEFAULT_LEVELS = np.array([0.01] + [round(0.05 * i, 2) for i in range(1, 20)] + [0.99])
DEFAULT_LEVELS.setflags(write=False)


def _snap_ties(kv: np.ndarray, scale: float) -> np.ndarray:
    """Treat increments below 1e-12 x scale as ties, so near-flat segments become exact atoms.

    `scale` is the largest quantile VALUE supplied by the caller (not the extrapolated tail anchors, which can be
    arbitrarily large for a steep tail). A knot moves by less than 1e-12 x scale, which is immaterial for demand.
    Without this, a segment whose value difference underflows (e.g. 5e-324) makes ppf and cdf inconsistent."""
    tol = 1e-12 * scale
    out = kv.copy()
    for i in range(1, len(out)):
        if out[i] - out[i - 1] < tol:
            out[i] = out[i - 1]
    return out


@dataclass(frozen=True, eq=False)
class QuantileFunction:
    levels: np.ndarray
    values: np.ndarray
    floor: float = 0.0
    knots_u: np.ndarray = field(init=False, repr=False)
    knots_v: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        lv = np.asarray(self.levels, dtype=float).copy()
        v = np.asarray(self.values, dtype=float).copy()
        if lv.ndim != 1 or v.ndim != 1 or lv.shape != v.shape:
            raise ValueError("levels and values must be 1-D arrays of equal length")
        if len(lv) < 2:
            raise ValueError("need at least two quantile levels")
        if not (np.all(np.isfinite(lv)) and np.all(np.isfinite(v))):
            raise ValueError("levels and values must be finite")
        if not (0.0 < lv[0] and lv[-1] < 1.0 and np.all(np.diff(lv) > 0)):
            raise ValueError("levels must be strictly increasing and inside (0, 1)")
        if not np.isfinite(self.floor):
            raise ValueError("floor must be finite")
        v = np.maximum(np.sort(v), self.floor)  # rearrangement + floor
        scale = max(1.0, float(np.max(np.abs(v))))
        tol = 1e-12 * scale
        v = _snap_ties(v, scale)  # collapse sub-tolerance interior ties FIRST (idempotent on values)
        s_lo = (v[1] - v[0]) / (lv[1] - lv[0])
        s_hi = (v[-1] - v[-2]) / (lv[-1] - lv[-2])
        a0 = max(self.floor, v[0] - s_lo * lv[0])  # value at u = 0
        a1 = v[-1] + s_hi * (1.0 - lv[-1])  # value at u = 1
        # Collapse anchors toward the interior only; never write back into v. Construction is then a
        # fixed point: rebuilding from the stored (snapped) values reproduces the same knots exactly.
        if v[0] - a0 < tol:
            a0 = v[0]
        if a1 - v[-1] < tol:
            a1 = v[-1]
        kv = np.concatenate([[a0], v, [a1]])
        object.__setattr__(self, "levels", lv)
        object.__setattr__(self, "values", v)
        object.__setattr__(self, "knots_u", np.concatenate([[0.0], lv, [1.0]]))
        object.__setattr__(self, "knots_v", kv)

    # ------------------------------------------------------------------ core maps
    def ppf(self, u):
        """Quantile Q(u), vectorized; u is clipped to [0, 1]."""
        return np.interp(np.clip(np.asarray(u, dtype=float), 0.0, 1.0), self.knots_u, self.knots_v)

    __call__ = ppf

    def cdf(self, x):
        """Right-continuous CDF F(x) = sup{u : Q(u) <= x} (exact inverse of the piecewise-linear Q)."""
        x = np.asarray(x, dtype=float)
        ku, kv = self.knots_u, self.knots_v
        j = np.searchsorted(kv, x, side="right") - 1  # last knot with kv <= x
        jc = np.clip(j, 0, len(kv) - 2)
        dv = kv[jc + 1] - kv[jc]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            frac = np.where(dv > 0, (x - kv[jc]) / dv, 0.0)
        out = ku[jc] + frac * (ku[jc + 1] - ku[jc])
        out = np.where(j < 0, 0.0, out)
        out = np.where(j >= len(kv) - 1, 1.0, out)
        return out

    def sf(self, x):
        """Survival P(D > x)."""
        return 1.0 - self.cdf(x)

    def sf_ge(self, k):
        """P(D >= k) for integer-valued demand (continuity correction: demand = round(continuous))."""
        return 1.0 - self.cdf(np.asarray(k, dtype=float) - 0.5)

    def cdf_le(self, k):
        """P(D <= k) for integer-valued demand."""
        return self.cdf(np.asarray(k, dtype=float) + 0.5)

    # ------------------------------------------------------------------ summaries / transforms
    def mean(self) -> float:
        """E[D] = integral of Q over [0, 1] (exact for the piecewise-linear Q)."""
        kv, ku = self.knots_v, self.knots_u  # piecewise-linear Q: sum of trapezoids
        return float(np.dot(0.5 * (kv[1:] + kv[:-1]), np.diff(ku)))

    def scaled(self, factor: float) -> QuantileFunction:
        """Scale family: Q'(u) = factor * Q(u)  (used for price-response m_k * Q_t(u) in markdown)."""
        if not factor > 0:
            raise ValueError("factor must be positive")
        return QuantileFunction(self.levels, self.values * factor, self.floor * factor)

    def shifted(self, delta: float) -> QuantileFunction:
        return QuantileFunction(self.levels, self.values + delta, self.floor + delta)

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Inverse-transform sampling."""
        return np.asarray(self.ppf(rng.random(n)), dtype=float)

    def fingerprint(self) -> str:
        h = hashlib.blake2b(digest_size=12)
        h.update(self.levels.tobytes())
        h.update(self.values.tobytes())
        h.update(np.float64(self.floor).tobytes())
        return h.hexdigest()

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_samples(cls, samples, levels=DEFAULT_LEVELS, weights=None, floor=0.0) -> QuantileFunction:
        s = np.asarray(samples, dtype=float).ravel()
        lv = np.asarray(levels, dtype=float)
        if s.size == 0:
            raise ValueError("need at least one sample")
        if weights is None:
            w = np.full(s.size, 1.0 / s.size)
        else:
            w = np.asarray(weights, dtype=float).ravel()
            if w.shape != s.shape or np.any(w < 0) or w.sum() <= 0:
                raise ValueError("weights must be non-negative, one per sample, with positive sum")
            w = w / w.sum()
        keep = w > 0  # zero-weight samples must not add interpolation knots
        s, w = s[keep], w[keep]
        order = np.argsort(s, kind="stable")
        s, w = s[order], w[order]
        cum = np.round(np.cumsum(w), 12)  # probability masses; keeps boundary comparisons stable
        cum[-1] = 1.0  # regardless of how many terms were accumulated
        idx = np.searchsorted(cum, lv, side="left")
        vals = s[np.minimum(idx, s.size - 1)]
        return cls(lv, vals, floor)

    @classmethod
    def from_ppf(
        cls, ppf: Callable[[np.ndarray], np.ndarray], levels: ArrayLike = DEFAULT_LEVELS, floor: float = 0.0
    ) -> QuantileFunction:
        lv = np.asarray(levels, dtype=float)
        return cls(lv, np.asarray(ppf(lv), dtype=float), floor)


def make_qf(levels: ArrayLike, values: ArrayLike, *, floor: float = 0.0) -> QuantileFunction:
    """Build a monotone quantile function from model quantiles (crossing fixed by sorting)."""
    return QuantileFunction(np.asarray(levels, dtype=float), np.asarray(values, dtype=float), floor)


def vincentize(qfs: Sequence[QuantileFunction], weights: Sequence[float] | None = None) -> QuantileFunction:
    """Ensemble by averaging quantile VALUES at each level (Vincentization).

    The result is again a valid, monotone quantile function (an average of non-decreasing functions).
    Inputs may use different level grids: all are evaluated on the union of their levels."""
    if len(qfs) == 0:
        raise ValueError("need at least one quantile function")
    w = np.ones(len(qfs)) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (len(qfs),) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per quantile function, with positive sum")
    w = w / w.sum()
    keep = w > 0
    qfs = [q for q, wi in zip(qfs, w) if wi > 0]
    w = w[keep]
    grid = np.unique(np.concatenate([q.levels for q in qfs]))
    vals = np.average([q.ppf(grid) for q in qfs], axis=0, weights=w)  # np.average: no int start value as in sum()
    floor = float(np.dot(w, [q.floor for q in qfs]))
    return QuantileFunction(grid, vals, floor=floor)
