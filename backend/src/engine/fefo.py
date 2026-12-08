"""FEFO (first-expired-first-out) simulation for perishables -> phi_k and expected expired units.

Setup for one SKU: demand paths (R scenarios x H days), a random lead time per scenario, existing lots
(on-hand / already-ordered stock with their sellable windows) and a NEW delivery of q units that arrives
on day L_r with a guaranteed sellable window of W = life_at_receipt - min_remaining days.

Key fact used for speed: demand is lost-sales and FEFO priority depends only on expiry dates, never on lot
sizes. Units sold from the new delivery are therefore min(q, N_r), where N_r is what the new lot WOULD sell if
it were unlimited.  Hence for every k at once:

    phi_k = P(N_r >= k)           (non-increasing in k)
    E[sold(q)]    = sum_{k<=q} phi_k
    E[expired(q)] = sum_{k<=q} (1 - phi_k) = W_exp

A lot is sellable on days  available_from <= d < available_from + sellable_days.  Nothing is ever sold from a
lot outside that window.  If W <= 0 the option is void (valid=False, phi = 0).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .contracts import Lot, ShelfLifeSpec

_UNLIMITED = 1e12


@dataclass(frozen=True, eq=False)
class FefoResult:
    valid: bool
    phi: np.ndarray               # (K,) P(k-th extra unit sells before it expires), k = 1..K
    new_lot_demand: np.ndarray    # (R,) N_r: units an unlimited new lot would sell in scenario r
    weights: np.ndarray           # (R,)

    def expected_sold(self, q: int) -> float:
        q = self._q(q)
        return float(self.phi[:q].sum())

    def expected_expired(self, q: int) -> float:
        """W_exp(q) = sum_{k<=q} (1 - phi_k)."""
        q = self._q(q)
        return float(q - self.phi[:q].sum())

    @property
    def expected_expired_curve(self) -> np.ndarray:
        """W_exp(q) for q = 0..K."""
        return np.concatenate([[0.0], np.cumsum(1.0 - self.phi)])

    def _q(self, q: int) -> int:
        """phi only covers k = 1..K. Beyond K, expected_sold would silently truncate and
        expected_expired would report phantom sales; negative q would index from the end."""
        if not 0 <= q <= len(self.phi):
            raise ValueError(f"q out of range: expected 0..{len(self.phi)}")
        return int(q)


def simulate_fefo(daily_demand: np.ndarray, lead_days: np.ndarray, shelf: ShelfLifeSpec,
                  existing: Sequence[Lot] = (), q: float | None = None,
                  allow_truncation: bool = False) -> np.ndarray:
    """Day-by-day FEFO simulation vectorized over scenarios.

    daily_demand (R, H); lead_days (R,). Returns units sold per lot, shape (R, n_existing + 1);
    the last column is the new delivery (q units, or unlimited when q is None).
    """
    dem_all = np.asarray(daily_demand, dtype=float)
    lead = np.asarray(lead_days, dtype=float)
    R, H = dem_all.shape
    W = shelf.sellable_window
    if W <= 0:
        return np.zeros((R, len(existing) + 1))
    if q is not None and q < 0:
        raise ValueError("q must be non-negative")
    if not allow_truncation and np.any(lead + W > H):
        raise ValueError(f"horizon H={H} is shorter than lead time + sellable window "
                         f"(max {int(lead.max() + W)}); increase the horizon or pass allow_truncation=True")
    n = len(existing) + 1
    units = np.empty((R, n))
    avail = np.empty((R, n))
    expiry = np.empty((R, n))
    for j, lot in enumerate(existing):
        units[:, j], avail[:, j], expiry[:, j] = lot.units, lot.available_from, lot.available_from + lot.sellable_days
    units[:, -1] = _UNLIMITED if q is None else q
    avail[:, -1] = lead
    expiry[:, -1] = lead + W
    order = np.argsort(expiry, axis=1, kind="stable")      # FEFO; ties keep existing lots first
    rows = np.arange(R)
    sold = np.zeros((R, n))
    for d in range(H):
        dem = dem_all[:, d].copy()
        for rank in range(n):
            idx = order[:, rank]
            ok = (avail[rows, idx] <= d) & (d < expiry[rows, idx])
            take = np.where(ok, np.minimum(units[rows, idx], dem), 0.0)
            units[rows, idx] -= take
            sold[rows, idx] += take
            dem -= take
    return sold


def fefo_phi(daily_demand: np.ndarray, lead_days: np.ndarray, shelf: ShelfLifeSpec, kmax: int,
             existing: Sequence[Lot] = (), weights: np.ndarray | None = None,
             allow_truncation: bool = False) -> FefoResult:
    """phi_k for k = 1..kmax from scenario demand paths (R, H) and lead times (R,)."""
    R = np.shape(daily_demand)[0]
    w = np.full(R, 1.0 / R) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (R,) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per scenario, with positive sum")
    if shelf.sellable_window <= 0:
        return FefoResult(False, np.zeros(kmax), np.zeros(R), w)
    n_new = simulate_fefo(daily_demand, lead_days, shelf, existing, None, allow_truncation)[:, -1]
    ks = np.arange(1, kmax + 1)
    phi = np.clip((w[:, None] * (n_new[:, None] >= ks[None, :])).sum(axis=0), 0.0, 1.0)   # clip float round-off
    return FefoResult(True, phi, n_new, w)