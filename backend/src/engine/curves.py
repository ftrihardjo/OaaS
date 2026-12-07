"""Marginal-value curves m(k), cumulative values Phi(q), critical ratios and candidate caps K_i.

Model (per SKU, one protection interval; symbols as in contracts.py):

  non-perishable   m(k) = S(ip+k) * (p + u - g + h)     - (c - g + h)          S(x) = P(D >= x)
  perishable       m(k) = phi_k    * (p + u - g + e + h) - (c - g + e + h)     phi_k = P(k-th unit sells in time)

  gross Phi(q) = sum_{k<=q} [ P_sell(k) * G + g - h (- e) ]      (value before paying for the stock)
  net   V(q)   = Phi(q) - sum_{k<=q} c_eff                       c_eff = unit_cost * (1 + cash_price)

m(k) is non-increasing, so V is concave and V's argmax is the newsvendor order-up-to level
S* = F^-1(CR), with CR = 1 - (c_eff - g + h)/(p + u - g + h)   (perishable: add e to both brackets).
For integer demand the continuity correction makes S* = ceil(Q(CR) + 0.5) - 1, which is what
order_up_to_level() returns and what test_curves should compare against argmax V.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .contracts import SkuEconomics
from .quantile import QuantileFunction


def sell_gain(econ: SkuEconomics, perishable: bool = False) -> float:
    """G = p + u - g + h (+ e): benefit of a unit that sells instead of being left over."""
    return (econ.price + econ.lost_sale_penalty - econ.leftover_value + econ.holding_cost
            + (econ.disposal_cost if perishable else 0.0))


def leftover_cost(econ: SkuEconomics, cash_price: float = 0.0, perishable: bool = False,
                  unit_cost: float | None = None) -> float:
    """C = c_eff - g + h (+ e): net cost of a unit that is bought but not sold."""
    c = (econ.unit_cost if unit_cost is None else unit_cost) * (1.0 + cash_price)
    return c - econ.leftover_value + econ.holding_cost + (econ.disposal_cost if perishable else 0.0)


def _positive_sell_gain(econ: SkuEconomics, perishable: bool = False) -> float:
    """G = p + u - g + h (+ e), refused when it is zero to within float-cancellation noise.

    G is a difference of terms of order `scale`, so when g ~= p + u + h the computed G is a
    rounding residue of up to ~1 ulp of `scale` (1.2e-10 at price 1e6), not exactly 0. An absolute
    epsilon is not scale-free; 1e-12 * scale is ~4600x the residue and still negligible.
    """
    G = sell_gain(econ, perishable)
    scale = max(abs(econ.price), abs(econ.lost_sale_penalty), abs(econ.leftover_value),     # price > 0, so scale > 0
                abs(econ.holding_cost), abs(econ.disposal_cost))
    if not G > 1e-12 * scale:
        raise ValueError("non-positive sell gain: price + penalty must exceed leftover value net of holding")
    return G


def critical_ratio(econ: SkuEconomics, cash_price: float = 0.0, perishable: bool = False,
                   unit_cost: float | None = None) -> float:
    """CR = 1 - C/G, clipped to [0, 1]. cash_price is the Lagrange price of cash (Lambda)."""
    G = _positive_sell_gain(econ, perishable)
    return float(np.clip(1.0 - leftover_cost(econ, cash_price, perishable, unit_cost) / G, 0.0, 1.0))


def order_up_to_level(qf: QuantileFunction, econ: SkuEconomics, cash_price: float = 0.0,
                      perishable: bool = False, unit_cost: float | None = None) -> int:
    """S* = F^-1(CR) in integer units (continuity-corrected, strict: units with m(k) = 0 are not ordered)."""
    cr = critical_ratio(econ, cash_price, perishable, unit_cost)
    return max(0, int(np.ceil(float(qf.ppf(cr)) + 0.5)) - 1)


@dataclass(frozen=True, eq=False)
class ValueCurve:
    p_sell: np.ndarray        # (K,) P(k-th extra unit sells): S(ip+k) or phi_k
    gain: float               # G
    base: float               # g - h (- e)
    unit_cost: float          # effective unit cost (tier price x (1 + cash price))

    def __post_init__(self) -> None:
        """Invariants (so concavity of V is guaranteed by construction, and tested in test_curves.py):
        p_sell is a 1-D non-increasing sequence of probabilities, gain > 0, everything finite."""
        p = np.array(self.p_sell, dtype=float)            # copy; accepts lists
        if p.ndim != 1:
            raise ValueError("p_sell must be 1-D")
        if not (np.all(np.isfinite(p)) and np.all((p >= 0.0) & (p <= 1.0))):
            raise ValueError("p_sell must be finite probabilities in [0, 1]")
        if np.any(np.diff(p) > 0.0):
            raise ValueError("p_sell must be non-increasing")
        if not (np.isfinite(self.gain) and self.gain > 0.0):
            raise ValueError("gain must be finite and positive")
        if not (np.isfinite(self.base) and np.isfinite(self.unit_cost)):
            raise ValueError("base and unit_cost must be finite")
        object.__setattr__(self, "p_sell", p)

    @property
    def gross_marginal(self) -> np.ndarray:
        return self.p_sell * self.gain + self.base

    @property
    def net_marginal(self) -> np.ndarray:
        """m(k)."""
        return self.gross_marginal - self.unit_cost

    @property
    def gross_cum(self) -> np.ndarray:
        """Phi(q), q = 0..K."""
        return np.concatenate([[0.0], np.cumsum(self.gross_marginal)])

    @property
    def net_cum(self) -> np.ndarray:
        """V(q) = Phi(q) - c_eff * q, q = 0..K."""
        return np.concatenate([[0.0], np.cumsum(self.net_marginal)])

    def _quantities(self, q) -> np.ndarray:
        """Validated integer quantities. Negative values must not wrap around (numpy indexes -1 as the LAST
        element, which would price "order nothing" as the largest order)."""
        idx = np.asarray(q, dtype=int)
        if np.any((idx < 0) | (idx > len(self.p_sell))):
            raise ValueError(f"quantity out of range: expected 0..{len(self.p_sell)}")
        return idx

    def gross(self, q) -> np.ndarray:
        """Phi(q) for one quantity or an array of quantities."""
        return self.gross_cum[self._quantities(q)]

    def net(self, q) -> np.ndarray:
        """V(q) for one quantity or an array of quantities."""
        return self.net_cum[self._quantities(q)]

    def profitable_cap(self) -> int:
        """Number of units with m(k) > 0 (valid because m is non-increasing)."""
        return int(np.count_nonzero(self.net_marginal > 0))

    def argmax_q(self) -> int:
        """Smallest q maximizing V(q) (ties resolve to the smaller order)."""
        return int(np.argmax(self.net_cum))


def build_value_curve(p_sell, econ: SkuEconomics, *, cash_price: float = 0.0, perishable: bool = False,
                      unit_cost: float | None = None) -> ValueCurve:
    G = _positive_sell_gain(econ, perishable)
    ps = np.asarray(p_sell, dtype=float)
    if np.any(np.diff(ps) > 1e-9) or np.any(ps < -1e-9) or np.any(ps > 1 + 1e-9):
        raise ValueError("p_sell must be a non-increasing sequence of probabilities")
    ps = np.clip(np.minimum.accumulate(ps), 0.0, 1.0)      # remove float noise (<= 1e-9) so V is exactly concave
    base = econ.leftover_value - econ.holding_cost - (econ.disposal_cost if perishable else 0.0)
    uc = (econ.unit_cost if unit_cost is None else unit_cost) * (1.0 + cash_price)
    return ValueCurve(ps, G, base, uc)


def value_curve_from_qf(qf: QuantileFunction, econ: SkuEconomics, kmax: int, *, cash_price: float = 0.0,
                        unit_cost: float | None = None) -> ValueCurve:
    """Non-perishable curve from the protection-interval demand quantile function."""
    k = np.arange(1, kmax + 1)
    return build_value_curve(qf.sf_ge(econ.inventory_position + k), econ, cash_price=cash_price,
                             perishable=False, unit_cost=unit_cost)


def value_curve_from_phi(phi, econ: SkuEconomics, *, cash_price: float = 0.0,
                         unit_cost: float | None = None) -> ValueCurve:
    """Perishable curve from FEFO sell-in-time probabilities (see fefo.py)."""
    return build_value_curve(phi, econ, cash_price=cash_price, perishable=True, unit_cost=unit_cost)


def service_level(qf: QuantileFunction, econ: SkuEconomics, q: int) -> float:
    """SL_o = P(D <= ip + q). For perishables pass the demand QF of the sellable window."""
    return float(qf.cdf_le(econ.inventory_position + q))


def candidate_cap(econ: SkuEconomics, qf: QuantileFunction, *, moq: int = 0, case_pack: int = 1,
                  cash_cap: float | None = None, storage_cap: float | None = None,
                  shelf_cap: float | None = None, cash_price: float = 0.0, perishable: bool = False,
                  unit_cost: float | None = None) -> int:
    """K_i = max(MOQ, min(S* - ip, floor(cash cap / c), storage cap, shelf-life cap)), rounded up to a case pack.

    The max with MOQ keeps the value curve long enough to price a forced order above the profitable point.
    Use K_i as the tight big-M in q <= K_i * y."""
    s_star = order_up_to_level(qf, econ, cash_price, perishable, unit_cost)
    caps = [max(0.0, s_star - econ.inventory_position)]
    c = (econ.unit_cost if unit_cost is None else unit_cost)
    if cash_cap is not None and c > 0:
        caps.append(np.floor(cash_cap / c))
    if storage_cap is not None:
        caps.append(storage_cap)
    if shelf_cap is not None:
        caps.append(shelf_cap)
    k = max(float(moq), float(min(caps)))
    return int(np.ceil(k / case_pack) * case_pack)


def candidate_quantities(cap: int, moq: int = 0, case_pack: int = 1, max_points: int = 12,
                         must_include=()) -> list[int]:
    """Order-quantity breakpoints: 0 plus whole case packs in [max(MOQ, 1 pack), cap].

    If there are more packs than max_points - 1, keep both ends, the packs around each `must_include`
    quantity (for example the unconstrained optimum) and evenly spaced fillers. May slightly exceed
    max_points when must_include is long."""
    lo = max(1, int(np.ceil(moq / case_pack)))
    hi = int(cap // case_pack)
    if hi < lo:
        return [0]
    n = hi - lo + 1
    if n <= max_points - 1:
        packs = set(range(lo, hi + 1))
    else:
        packs = {lo, hi}
        for q in must_include:
            for pk in (int(np.floor(q / case_pack)), int(np.ceil(q / case_pack))):
                if lo <= pk <= hi:
                    packs.add(pk)
        fill = max(0, max_points - 1 - len(packs))
        if fill:
            packs.update(int(x) for x in np.rint(np.linspace(lo, hi, fill + 2)[1:-1]))
    return [0] + [p * case_pack for p in sorted(packs)]