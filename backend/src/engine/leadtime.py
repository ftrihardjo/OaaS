"""Lead-time models (blueprint 4.3): shifted lognormal / gamma fits and hierarchical shrinkage.

Why this module exists: a supplier has a handful of receipts, not a long series, so lead time is modelled
statistically and borrows strength across suppliers instead of being forecast with a foundation model.

Model.  L = shift + X, with X > 0 lognormal or gamma, parametrized by two numbers that work for both families:

    eta  = log E[X]        (log of the mean excess over the shift)
    zeta = log CV[X]       (log of the coefficient of variation)

Data handling
  * Right-censoring: an order still open after t days only tells us L > t. Dropping such orders biases the fit
    low (they are exactly the slow ones), so the likelihood uses P(L > t) for them (observations_from_dates()).
  * Robust outlier trimming on the log scale (median/MAD) for data-entry errors such as 1,000-day lead times.
  * Optional shift (a minimum transit time) by profile likelihood; family chosen by AIC when asked ("auto").

Hierarchical shrinkage (empirical Bayes, fit_hierarchy())
  Each supplier's (eta, zeta) estimate is pulled toward a prior built from its category and the whole portfolio:
      posterior = B * prior + (1 - B) * estimate,     B = v / (v + tau^2)
  v is the estimate's sampling variance and tau^2 the between-supplier variance (DerSimonian-Laird). Few receipts
  means a large v and strong shrinkage; many receipts means B -> 0. A supplier with no receipts gets the prior,
  and its stated lead time (inflated by the bias learned from suppliers that have both) when one is supplied.

The result is a LeadTimeFit; fit.quantile_function() is the QuantileFunction that goes into SupplierTerms.lead_time
and then into scenarios.generate_scenarios().  Pure numpy/scipy; fully deterministic.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy import optimize, stats

from .quantile import DEFAULT_LEVELS, QuantileFunction

Family = Literal["lognormal", "gamma"]

# the right tail matters most for delays, so add two levels beyond the model grid
LEAD_LEVELS = np.unique(np.concatenate([DEFAULT_LEVELS, [0.995, 0.999]]))
LEAD_LEVELS.setflags(write=False)

MIN_EXCESS_DAYS = 0.5  # observations are whole days: a same-day receipt counts as half a day
CV_BOUNDS = (0.02, 3.0)
DEFAULT_MEAN_DAYS = 14.0  # weak portfolio-free defaults, used only when nothing else is known
DEFAULT_CV = 0.40
DEFAULT_STATED_BIAS = 1.25  # suppliers' quoted lead times are optimistic; used until it can be learned
WEAK_TAU2_ETA = 0.35**2  # prior spread between suppliers when too few suppliers have data
WEAK_TAU2_ZETA = 0.30**2
TAU2_FLOOR = 1e-6


# --------------------------------------------------------------------------- observations
@dataclass(frozen=True, eq=False)
class LeadTimeObservations:
    """days: the lead time if received, or the age of the open order if censored (true lead time > days)."""

    days: np.ndarray
    censored: np.ndarray

    def __post_init__(self) -> None:
        d = np.array(self.days, dtype=float)
        c = np.array(self.censored, dtype=bool)
        if d.ndim != 1 or d.shape != c.shape:
            raise ValueError("days and censored must be 1-D arrays of the same length")
        if not (np.all(np.isfinite(d)) and np.all(d >= 0)):
            raise ValueError("days must be finite and non-negative")
        object.__setattr__(self, "days", d)
        object.__setattr__(self, "censored", c)

    @classmethod
    def from_array(cls, days: ArrayLike, censored: ArrayLike | None = None) -> LeadTimeObservations:
        d = np.asarray(days, dtype=float).ravel()
        return cls(d, np.zeros(len(d), dtype=bool) if censored is None else np.asarray(censored, dtype=bool).ravel())

    @property
    def n_uncensored(self) -> int:
        return int(np.count_nonzero(~self.censored))

    @property
    def n_censored(self) -> int:
        return int(np.count_nonzero(self.censored))


def observations_from_dates(order_dates: ArrayLike, receipt_dates: ArrayLike, as_of) -> LeadTimeObservations:
    """Lead times from purchase-order history as known on `as_of`.

    receipt_dates may contain NaT (still open). A receipt dated after `as_of` was not yet known on that day, so the
    order is treated as open, which keeps back-tests free of look-ahead."""
    order = np.asarray(order_dates, dtype="datetime64[D]")
    receipt = np.asarray(receipt_dates, dtype="datetime64[D]")
    asof = np.datetime64(as_of, "D")
    if order.shape != receipt.shape or order.ndim != 1:
        raise ValueError("order_dates and receipt_dates must be 1-D arrays of the same length")
    if np.any(np.isnat(order)):
        raise ValueError("order_dates must not contain NaT")
    if np.any(order > asof):
        raise ValueError("an order is dated after as_of")
    received = ~np.isnat(receipt) & (receipt <= asof)
    if np.any(received & (receipt < order)):
        raise ValueError("a receipt is dated before its order")
    end = np.where(received, receipt, asof)
    return LeadTimeObservations((end - order).astype("timedelta64[D]").astype(float), ~received)


# --------------------------------------------------------------------------- the fitted model
def _dist(family: str, eta: float, zeta: float):
    """Frozen scipy distribution of the excess X = L - shift."""
    mean, cv = float(np.exp(eta)), float(np.exp(zeta))
    if family == "lognormal":
        s2 = float(np.log1p(cv * cv))
        return stats.lognorm(s=np.sqrt(s2), scale=mean * np.exp(-0.5 * s2))
    if family == "gamma":
        return stats.gamma(a=1.0 / (cv * cv), scale=mean * cv * cv)
    raise ValueError(f"unknown family {family!r}")


def _standard_errors(zeta: float, n: int) -> tuple[float, float]:
    """Approximate sampling standard errors of (eta, zeta) from n uncensored observations."""
    s = float(np.sqrt(np.log1p(np.exp(zeta) ** 2)))
    return s / np.sqrt(max(n, 1)), 1.0 / np.sqrt(2.0 * max(n - 1, 1))


@dataclass(frozen=True, eq=False)
class LeadTimeFit:
    family: str
    shift: float
    eta: float
    zeta: float
    n_obs: int = 0  # uncensored observations used
    n_censored: int = 0
    n_dropped: int = 0  # trimmed as outliers
    source: str = "data"  # data | shrunk | stated_prior | category_prior | global_prior
    shrinkage: float = 0.0  # B for eta: 0 = pure data, 1 = pure prior
    se_eta: float = 0.0
    se_zeta: float = 0.0

    @property
    def mean_days(self) -> float:
        return self.shift + float(np.exp(self.eta))

    @property
    def cv(self) -> float:
        return float(np.exp(self.zeta))

    @property
    def sd_days(self) -> float:
        return float(np.exp(self.eta) * self.cv)

    def ppf(self, u: ArrayLike) -> np.ndarray:
        return np.asarray(self.shift + _dist(self.family, self.eta, self.zeta).ppf(np.asarray(u, dtype=float)), dtype=float)

    def quantile_function(self, levels: ArrayLike = LEAD_LEVELS) -> QuantileFunction:
        """Lead-time quantile function in days, for SupplierTerms.lead_time and scenarios.generate_scenarios()."""
        return QuantileFunction.from_ppf(self.ppf, np.asarray(levels, dtype=float), floor=self.shift)


def prior_fit(
    mean_days: float,
    cv: float = DEFAULT_CV,
    *,
    shift: float = 0.0,
    family: Family = "lognormal",
    source: str = "global_prior",
    se_eta: float = 0.0,
    se_zeta: float = 0.0,
) -> LeadTimeFit:
    """A fit built from a mean and CV instead of data (a stated or portfolio-level lead time)."""
    if not (mean_days > shift >= 0 and cv > 0):
        raise ValueError("need mean_days > shift >= 0 and cv > 0")
    eta = float(np.log(max(mean_days - shift, MIN_EXCESS_DAYS)))
    zeta = float(np.log(np.clip(cv, *CV_BOUNDS)))
    return LeadTimeFit(family, float(shift), eta, zeta, 0, 0, 0, source, 1.0, se_eta, se_zeta)


def fit_from_stated(
    stated_days: float,
    *,
    bias: float = DEFAULT_STATED_BIAS,
    cv: float = DEFAULT_CV,
    shift: float = 0.0,
    family: Family = "lognormal",
) -> LeadTimeFit:
    """Lead time for a supplier with no history: its quoted lead time times a bias (quotes are optimistic)."""
    if not (stated_days > 0 and bias > 0):
        raise ValueError("stated_days and bias must be positive")
    return prior_fit(max(stated_days * bias, shift + MIN_EXCESS_DAYS), cv, shift=shift, family=family, source="stated_prior")


# --------------------------------------------------------------------------- maximum likelihood with censoring
def _negloglik(p: np.ndarray, x_unc: np.ndarray, x_cens: np.ndarray, family: str) -> float:
    with np.errstate(all="ignore"):
        d = _dist(family, p[0], p[1])
        ll = float(d.logpdf(x_unc).sum())
        if x_cens.size:
            ll += float(d.logsf(x_cens).sum())
    return -ll if np.isfinite(ll) else 1e12


def _mle(x_unc: np.ndarray, x_cens: np.ndarray, family: str) -> tuple[float, float, float]:
    """(eta, zeta, loglik) maximizing the censored likelihood of the excesses."""
    allx = np.concatenate([x_unc, x_cens])
    m0 = max(float(allx.mean()) * (1.1 if x_cens.size else 1.0), 1e-3)
    cv0 = float(np.clip(x_unc.std(ddof=1) / max(float(x_unc.mean()), 1e-9) if len(x_unc) > 1 else 0.3, *CV_BOUNDS))
    bounds = [(np.log(1e-3), np.log(1e5)), tuple(np.log(CV_BOUNDS))]
    best = None
    for start in ([np.log(m0), np.log(cv0)], [np.log(m0 * 1.5), np.log(min(cv0 * 1.5, CV_BOUNDS[1]))]):
        res = optimize.minimize(_negloglik, start, args=(x_unc, x_cens, family), method="L-BFGS-B", bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    assert best is not None
    return float(best.x[0]), float(best.x[1]), -float(best.fun)


def _excess(days: np.ndarray, shift: float, censored: bool) -> np.ndarray:
    x = days - shift
    return np.maximum(x, 1e-9) if censored else np.maximum(x, MIN_EXCESS_DAYS)


def _trim_outliers(obs: LeadTimeObservations, z: float) -> tuple[LeadTimeObservations, int]:
    """Drop uncensored lead times whose robust z-score on the log scale exceeds z (needs >= 8 receipts)."""
    unc = ~obs.censored
    if z <= 0 or np.count_nonzero(unc) < 8:
        return obs, 0
    y = np.log(np.maximum(obs.days, MIN_EXCESS_DAYS))
    med = np.median(y[unc])
    mad = 1.4826 * np.median(np.abs(y[unc] - med))
    if mad <= 0:
        return obs, 0
    drop = unc & (np.abs(y - med) / mad > z)
    if not drop.any():
        return obs, 0
    keep = ~drop
    return LeadTimeObservations(obs.days[keep], obs.censored[keep]), int(drop.sum())


def _as_obs(x: LeadTimeObservations | ArrayLike) -> LeadTimeObservations:
    return x if isinstance(x, LeadTimeObservations) else LeadTimeObservations.from_array(x)


def fit_lead_time(
    obs: LeadTimeObservations | ArrayLike,
    *,
    family: Family | Literal["auto"] = "lognormal",
    shift: float | Literal["auto"] = 0.0,
    min_obs: int = 2,
    outlier_z: float = 6.0,
) -> LeadTimeFit | None:
    """Maximum-likelihood fit of one supplier's lead times. Returns None when fewer than `min_obs` receipts remain.

    shift="auto" estimates a minimum transit time by profile likelihood (needs >= 15 receipts and a clear gain,
    otherwise 0); family="auto" picks lognormal or gamma by AIC (needs >= 10 receipts, otherwise lognormal)."""
    if isinstance(shift, str):
        if shift != "auto":
            raise ValueError("shift must be a number or 'auto'")
    elif shift < 0:
        raise ValueError("shift must be non-negative")
    if family not in ("lognormal", "gamma", "auto"):
        raise ValueError(f"unknown family {family!r}")
    clean, n_dropped = _trim_outliers(_as_obs(obs), outlier_z)
    unc, cens = clean.days[~clean.censored], clean.days[clean.censored]
    if len(unc) < max(min_obs, 1):
        return None

    def fit_at(sh: float, fam: str) -> tuple[float, float, float]:
        return _mle(_excess(unc, sh, False), _excess(cens, sh, True), fam)

    fams = ["lognormal", "gamma"] if (family == "auto" and len(unc) >= 10) else [family if family != "auto" else "lognormal"]
    if shift == "auto" and len(unc) >= 15:
        grid = np.linspace(0.0, 0.9 * float(unc.min()), 19)
        base_ll = fit_at(0.0, fams[0])[2]
        lls = [fit_at(float(s), fams[0])[2] for s in grid]
        sh = float(grid[int(np.argmax(lls))]) if max(lls) - base_ll > 2.0 else 0.0
    else:
        sh = 0.0 if isinstance(shift, str) else float(shift)

    best = min(((fit_at(sh, f), f) for f in fams), key=lambda t: 4.0 - 2.0 * t[0][2])  # AIC: both have 2 parameters
    (eta, zeta, _), fam = best
    se_eta, se_zeta = _standard_errors(zeta, len(unc))
    return LeadTimeFit(fam, sh, eta, zeta, len(unc), len(cens), n_dropped, "data", 0.0, se_eta, se_zeta)


# --------------------------------------------------------------------------- empirical-Bayes building blocks
def estimate_tau2(theta: ArrayLike, var: ArrayLike) -> float:
    """DerSimonian-Laird between-group variance of estimates `theta` with sampling variances `var` (nan if < 2)."""
    t, v = np.asarray(theta, dtype=float), np.asarray(var, dtype=float)
    if t.shape != v.shape or t.ndim != 1 or np.any(v <= 0):
        raise ValueError("theta and var must be 1-D arrays of equal length with positive variances")
    if len(t) < 2:
        return float("nan")
    w = 1.0 / v
    mean = float((w * t).sum() / w.sum())
    q = float((w * (t - mean) ** 2).sum())
    denom = float(w.sum() - (w**2).sum() / w.sum())
    return max(0.0, (q - (len(t) - 1)) / denom) if denom > 0 else 0.0


def pooled_mean(theta: ArrayLike, var: ArrayLike, tau2: float) -> float:
    t, v = np.asarray(theta, dtype=float), np.asarray(var, dtype=float)
    w = 1.0 / (v + tau2)
    return float((w * t).sum() / w.sum())


def shrink(theta: ArrayLike, var: ArrayLike, prior_mean: ArrayLike, prior_var: ArrayLike):
    """Normal-normal posterior. Returns (posterior mean, posterior variance, B) with B = var / (var + prior_var)."""
    t, v = np.asarray(theta, dtype=float), np.asarray(var, dtype=float)
    pm, pv = np.asarray(prior_mean, dtype=float), np.asarray(prior_var, dtype=float)
    if np.any(v <= 0) or np.any(pv <= 0):
        raise ValueError("variances must be positive")
    b = v / (v + pv)
    return b * pm + (1.0 - b) * t, (1.0 - b) * v, b


def learn_stated_bias(
    fits: Mapping[str, LeadTimeFit], stated: Mapping[str, float], *, min_suppliers: int = 3
) -> tuple[float, float]:
    """(bias, variance of the log ratio): how much longer actual mean lead times are than the quoted ones.

    Uses suppliers with data and a quote; below `min_suppliers` it returns the default bias with a weak variance."""
    r = [
        float(np.log(f.mean_days / stated[k])) for k, f in fits.items() if f.source == "data" and k in stated and stated[k] > 0
    ]
    if len(r) < min_suppliers:
        return DEFAULT_STATED_BIAS, 0.25**2
    return float(np.clip(np.exp(np.mean(r)), 0.5, 4.0)), max(float(np.var(r, ddof=1)), 0.05**2)


# --------------------------------------------------------------------------- the hierarchy
def fit_hierarchy(
    data: Mapping[str, LeadTimeObservations | ArrayLike],
    *,
    parent_of: Mapping[str, str | None] | None = None,
    stated: Mapping[str, float] | None = None,
    family: Family = "lognormal",
    shift: float | Mapping[str, float] = 0.0,
    min_obs: int = 4,
    outlier_z: float = 6.0,
    category_pseudo_groups: float = 3.0,
    default_mean_days: float = DEFAULT_MEAN_DAYS,
    default_cv: float = DEFAULT_CV,
) -> dict[str, LeadTimeFit]:
    """One LeadTimeFit per key, shrunk toward its category and the portfolio.

    data: supplier -> receipts (suppliers with no receipts are allowed: pass an empty array).
    parent_of: supplier -> category (for example supplier country or product class); None or missing = no category.
    stated: supplier -> quoted lead time in days (used for suppliers with little or no data).
    min_obs: receipts needed to estimate both eta and zeta; with 1..min_obs-1 only eta is updated (CV from the prior).
    The shift is fixed per supplier (a float or a mapping), because shrinkage needs a common scale."""
    parent_of, stated = dict(parent_of or {}), dict(stated or {})
    obs = {k: _trim_outliers(_as_obs(v), outlier_z) for k, v in data.items()}
    sh = {k: float(shift[k] if isinstance(shift, Mapping) else shift) for k in data}
    if any(v < 0 for v in sh.values()):
        raise ValueError("shift must be non-negative")

    # 1. individual fits for suppliers with enough receipts
    own: dict[str, LeadTimeFit] = {}
    for k, (o, dropped) in obs.items():
        f = fit_lead_time(o, family=family, shift=sh[k], min_obs=min_obs, outlier_z=0.0)
        if f is not None:
            own[k] = LeadTimeFit(
                f.family, f.shift, f.eta, f.zeta, f.n_obs, f.n_censored, dropped, "data", 0.0, f.se_eta, f.se_zeta
            )

    # 2. portfolio prior over (eta, zeta)
    keys = list(own)
    if len(keys) >= 2:
        eta_h = np.array([own[k].eta for k in keys])
        ze_h = np.array([own[k].zeta for k in keys])
        v_eta = np.array([own[k].se_eta ** 2 for k in keys])
        v_ze = np.array([own[k].se_zeta ** 2 for k in keys])
        tau_eta = max(estimate_tau2(eta_h, v_eta), TAU2_FLOOR)
        tau_ze = max(estimate_tau2(ze_h, v_ze), TAU2_FLOOR)
        g_eta, g_ze = pooled_mean(eta_h, v_eta, tau_eta), pooled_mean(ze_h, v_ze, tau_ze)
    elif len(keys) == 1:
        g_eta, g_ze, tau_eta, tau_ze = own[keys[0]].eta, own[keys[0]].zeta, WEAK_TAU2_ETA, WEAK_TAU2_ZETA
    else:
        g_eta, g_ze = float(np.log(default_mean_days)), float(np.log(default_cv))
        tau_eta, tau_ze = WEAK_TAU2_ETA, WEAK_TAU2_ZETA

    # 3. category priors: pooled mean of the category's suppliers, pulled toward the portfolio when it has few
    def category_prior(cat: str | None) -> tuple[float, float, bool]:
        members = [k for k in own if cat is not None and parent_of.get(k) == cat]
        if not members:
            return g_eta, g_ze, False
        lam = len(members) / (len(members) + category_pseudo_groups)
        e = pooled_mean([own[k].eta for k in members], [own[k].se_eta ** 2 for k in members], tau_eta)
        z = pooled_mean([own[k].zeta for k in members], [own[k].se_zeta ** 2 for k in members], tau_ze)
        return lam * e + (1 - lam) * g_eta, lam * z + (1 - lam) * g_ze, True

    bias, tau_s = learn_stated_bias(own, stated)

    out: dict[str, LeadTimeFit] = {}
    for k, (o, dropped) in obs.items():
        cat_eta, cat_ze, has_cat = category_prior(parent_of.get(k))
        p_eta, pv_eta = cat_eta, tau_eta
        has_stated = k in stated and stated[k] > 0
        if has_stated:  # combine the category prior and the quote by precision
            eta_s = float(np.log(max(stated[k] * bias - sh[k], MIN_EXCESS_DAYS)))
            prec = 1.0 / pv_eta + 1.0 / tau_s
            p_eta, pv_eta = (p_eta / pv_eta + eta_s / tau_s) / prec, 1.0 / prec
        base_source = "stated_prior" if has_stated else ("category_prior" if has_cat else "global_prior")

        if k in own:  # enough data for both parameters
            f = own[k]
            eta, v_e, b = shrink(f.eta, max(f.se_eta**2, 1e-12), p_eta, pv_eta)
            zeta, v_z, _ = shrink(f.zeta, max(f.se_zeta**2, 1e-12), cat_ze, tau_ze)
            out[k] = LeadTimeFit(
                f.family,
                f.shift,
                float(eta),
                float(zeta),
                f.n_obs,
                f.n_censored,
                dropped,
                "shrunk",
                float(b),
                float(np.sqrt(v_e)),
                float(np.sqrt(v_z)),
            )
            continue
        unc = o.days[~o.censored]
        if len(unc) >= 1:  # sparse: update eta only, with the CV taken from the prior
            x = np.maximum(unc - sh[k], MIN_EXCESS_DAYS)
            sig2 = float(np.log1p(np.exp(cat_ze) ** 2))
            eta, v_e, b = shrink(float(np.log(x.mean())), sig2 / len(x), p_eta, pv_eta)
            out[k] = LeadTimeFit(
                family,
                sh[k],
                float(eta),
                float(cat_ze),
                len(unc),
                o.n_censored,
                dropped,
                "shrunk",
                float(b),
                float(np.sqrt(v_e)),
                float(np.sqrt(tau_ze)),
            )
        else:  # nothing observed: the prior is the answer
            out[k] = LeadTimeFit(
                family,
                sh[k],
                float(p_eta),
                float(cat_ze),
                0,
                o.n_censored,
                dropped,
                base_source,
                1.0,
                float(np.sqrt(pv_eta)),
                float(np.sqrt(tau_ze)),
            )
    return out
