"""Statistical helpers for injection-recovery rate limits.

Conventions
-----------
* ``n_det`` / ``n_sim`` are integer counts of recovered / injected transients.
* ``VT`` is the effective (efficiency-weighted) volume-time in Gpc^3 yr.
* With zero real candidates, the classical Poisson upper limit at confidence
  level CL is ``R_CL = -ln(1 - CL) / VT`` (e.g. 2.996/VT at 95%).

Pooling independent Monte Carlo realisations
--------------------------------------------
Every realisation draws ``n_sim`` transients from the same injection volume, so
``VT_i = (n_det_i / n_sim_i) * K`` with a common normalisation ``K`` (volume x
duration).  The minimum-variance estimate of VT from M realisations is therefore
the injection-weighted mean ``VT = sum(VT_i * n_sim_i) / sum(n_sim_i)`` and the
rate limit is ``R = -ln(1-CL) / VT``.  The *median of per-run limits* is a
biased estimator (Jensen's inequality) and should not be used for headline
numbers; it is kept only for diagnostics.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, Optional, Sequence

import numpy as np
import pandas as pd

LN20 = -math.log(0.05)  # 2.995732...


def _is_bool_like(val) -> bool:
    while isinstance(val, np.ndarray) and val.ndim == 0 and val.dtype == object:
        val = val.item()
    return isinstance(val, (bool, np.bool_)) or (isinstance(val, np.ndarray) and val.dtype == np.bool_)


def validate_eps_pipe(eps_pipe: float) -> float:
    """Validate real-data pipeline efficiency ``eps_pipe`` in ``(0, 1]``."""
    if _is_bool_like(eps_pipe):
        raise ValueError(f"eps_pipe must be a finite float in (0, 1], got bool {eps_pipe!r}")
    try:
        val = float(eps_pipe)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"eps_pipe must be a finite float in (0, 1], got {eps_pipe!r}") from exc
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"eps_pipe must lie in (0, 1], got {eps_pipe!r}")
    return val


def validate_eps_pipe_err(eps_pipe_err: float) -> float:
    """Validate real-data pipeline efficiency uncertainty ``eps_pipe_err >= 0``."""
    if _is_bool_like(eps_pipe_err):
        raise ValueError(f"eps_pipe_err must be finite and >= 0, got bool {eps_pipe_err!r}")
    try:
        val = float(eps_pipe_err)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"eps_pipe_err must be finite and >= 0, got {eps_pipe_err!r}") from exc
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"eps_pipe_err must be finite and >= 0, got {eps_pipe_err!r}")
    return val


def _validate_n_obs(n_obs: int) -> int:
    if _is_bool_like(n_obs) or not isinstance(n_obs, (int, np.integer)):
        raise ValueError(f"n_obs must be a non-negative integer, got {n_obs!r}")
    val = int(n_obs)
    if val < 0:
        raise ValueError(f"n_obs must be >= 0, got {n_obs!r}")
    return val


def poisson_factor(cl: float = 0.95, n_obs: int = 0) -> float:
    """Classical (frequentist) Poisson upper-limit factor for ``n_obs`` observed events.

    For ``n_obs == 0`` this is ``-ln(1 - cl)``. For ``n_obs > 0`` (no background)
    it is the upper end of the central/one-sided Neyman interval, computed via
    the chi-square relation ``mu_up = 0.5 * chi2.ppf(cl, 2 * (n_obs + 1))``.
    """
    if _is_bool_like(cl):
        raise ValueError("cl must be a float in (0, 1), not bool")
    try:
        cl_f = float(cl)
    except (TypeError, ValueError) as exc:
        raise ValueError("cl must be finite and in (0, 1)") from exc
    if not math.isfinite(cl_f) or not (0.0 < cl_f < 1.0):
        raise ValueError("cl must be finite and in (0, 1)")
    n_int = _validate_n_obs(n_obs)
    if n_int == 0:
        return -math.log(1.0 - cl_f)
    from scipy.stats import chi2

    return 0.5 * float(chi2.ppf(cl_f, 2 * (n_int + 1)))


def rate_upper_limit(vt_gpc3_yr, cl: float = 0.95, n_obs: int = 0, eps_pipe: float = 1.0):
    """Upper limit on the volumetric rate [Gpc^-3 yr^-1] for effective VT [Gpc^3 yr]."""
    eps = validate_eps_pipe(eps_pipe)
    pf = poisson_factor(cl, n_obs)
    vt = np.asarray(vt_gpc3_yr, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.isfinite(vt) & (vt > 0.0), pf / (vt * eps), np.nan)
    return float(out) if out.ndim == 0 else out


def pooled_vt(df: pd.DataFrame, vt_col: str = "vt_gpc3_yr", nsim_col: str = "n_simulated",
              ndet_col: str = "n_detected") -> Dict[str, float]:
    """Injection-weighted pooled VT and its Monte Carlo uncertainty.

    Returns a dict with pooled VT, two uncertainty estimates (binomial from the
    pooled detection count and empirical run-to-run scatter / sqrt(M)), the
    total counts and the number of realisations.
    """
    if df.empty or not ({vt_col, nsim_col, ndet_col} <= set(df.columns)):
        return dict(vt=np.nan, vt_err_binomial=np.nan, vt_err_empirical=np.nan,
                    n_det=0, n_sim=0, n_runs=0, efficiency=np.nan)
    sub = df[[vt_col, nsim_col, ndet_col]].dropna()
    if sub.empty:
        return dict(vt=np.nan, vt_err_binomial=np.nan, vt_err_empirical=np.nan,
                    n_det=0, n_sim=0, n_runs=0, efficiency=np.nan)
    w = sub[nsim_col].to_numpy(float)
    vt_i = sub[vt_col].to_numpy(float)
    d_i = sub[ndet_col].to_numpy(float)
    finite = np.isfinite(w) & np.isfinite(vt_i) & np.isfinite(d_i) & (w > 0)
    w, vt_i, d_i = w[finite], vt_i[finite], d_i[finite]
    w_sum = float(np.sum(w))
    if w.size == 0 or w_sum <= 0.0:
        return dict(vt=np.nan, vt_err_binomial=np.nan, vt_err_empirical=np.nan,
                    n_det=0, n_sim=0, n_runs=0, efficiency=np.nan)
    n_det = int(np.sum(d_i))
    n_sim = int(w_sum)
    vt = float(np.sum(vt_i * w) / w_sum)
    eff = n_det / n_sim if n_sim > 0 else np.nan
    # Binomial relative error on the pooled efficiency (and hence VT)
    if n_det > 0 and np.isfinite(eff):
        rel_binom = math.sqrt(max(0.0, 1.0 - eff) / n_det)
    else:
        rel_binom = np.inf
    m = len(vt_i)
    vt_err_emp = float(np.std(vt_i, ddof=1) / math.sqrt(m)) if m > 1 else np.nan
    return dict(vt=vt, vt_err_binomial=vt * rel_binom, vt_err_empirical=vt_err_emp,
                n_det=n_det, n_sim=n_sim, n_runs=m, efficiency=eff)


def summarize_runs(
    runs: pd.DataFrame,
    by: Sequence[str] = ("model",),
    cl: float = 0.95,
    eps_pipe: float = 1.0,
    eps_pipe_err: float = 0.0,
    n_obs: int = 0,
) -> pd.DataFrame:
    """Per-group pooled VT, rate limits at 90/95/99% CL, and MC uncertainties.

    ``vt_gpc3_yr`` preserves the raw simulated volume-time, while ``vt_eff_gpc3_yr``
    and ``r90``/``r95``/``r99`` apply ``eps_pipe`` and ``n_obs`` once.
    """
    eps = validate_eps_pipe(eps_pipe)
    eps_err = validate_eps_pipe_err(eps_pipe_err)
    poisson_factor(cl, n_obs)
    n_obs_int = _validate_n_obs(n_obs)

    canon_cols = list(by) + [
        "n_runs", "n_simulated", "n_detected", "efficiency",
        "vt_gpc3_yr", "vt_err_binomial", "vt_err_empirical",
        "vt_eff_gpc3_yr", "vt_eff_err_mc",
        "r90", "r95", "r99", "r95_err_mc", "median_of_run_r95",
    ]
    if runs.empty:
        return pd.DataFrame(columns=canon_cols)

    rows = []
    for key, g in runs.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        p = pooled_vt(g)
        vt_sim = p["vt"]
        vt_eff = vt_sim * eps if np.isfinite(vt_sim) else np.nan
        r90 = rate_upper_limit(vt_sim, 0.90, n_obs=n_obs_int, eps_pipe=eps)
        r95 = rate_upper_limit(vt_sim, 0.95, n_obs=n_obs_int, eps_pipe=eps)
        r99 = rate_upper_limit(vt_sim, 0.99, n_obs=n_obs_int, eps_pipe=eps)
        err = p["vt_err_empirical"] if np.isfinite(p["vt_err_empirical"]) else p["vt_err_binomial"]
        if np.isfinite(vt_sim) and vt_sim > 0.0 and np.isfinite(err):
            rel_err = math.hypot(err / vt_sim, eps_err / eps)
            vt_eff_err = vt_eff * rel_err
            r95_err_mc = r95 * rel_err
        else:
            vt_eff_err = np.nan
            r95_err_mc = np.nan
        run_r95 = rate_upper_limit(g["vt_gpc3_yr"].to_numpy(float), cl, n_obs=n_obs_int, eps_pipe=eps)
        med_r95 = float(np.nanmedian(run_r95)) if np.any(np.isfinite(run_r95)) else np.nan

        r = dict(zip(by, key))
        r.update(
            n_runs=p["n_runs"], n_simulated=p["n_sim"], n_detected=p["n_det"],
            efficiency=p["efficiency"], vt_gpc3_yr=vt_sim,
            vt_err_binomial=p["vt_err_binomial"], vt_err_empirical=p["vt_err_empirical"],
            vt_eff_gpc3_yr=vt_eff, vt_eff_err_mc=vt_eff_err,
            r90=r90, r95=r95, r99=r99,
            r95_err_mc=r95_err_mc, median_of_run_r95=med_r95,
        )
        rows.append(r)
    return pd.DataFrame(rows, columns=canon_cols)


def hypergeom_subsample_counts(k_total: int, n_total: int, n_sub: int, size: int,
                               rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Detection counts obtained by drawing ``n_sub`` injections (without replacement)
    from a realised simulation with ``k_total`` detections among ``n_total`` injections.

    This is exactly the distribution of the number of detections in a random
    subset of the simulated injections, so it is a *real* sub-sampling of an
    existing simulation (not a synthetic re-draw from an assumed efficiency).
    """
    rng = np.random.default_rng() if rng is None else rng
    if n_sub > n_total:
        raise ValueError("n_sub must be <= n_total")
    return rng.hypergeometric(k_total, n_total - k_total, n_sub, size=size)


def clopper_pearson(k: int, n: int, cl: float = 0.6827) -> tuple:
    """Exact binomial confidence interval for an efficiency k/n."""
    if _is_bool_like(k) or _is_bool_like(n) or _is_bool_like(cl):
        raise ValueError("k, n, and cl must not be bool")
    if not isinstance(n, (int, np.integer)) or int(n) <= 0:
        raise ValueError(f"n must be a positive integer, got {n!r}")
    if not isinstance(k, (int, np.integer)) or not (0 <= int(k) <= int(n)):
        raise ValueError(f"k must be an integer in [0, {n}], got {k!r}")
    cl_f = float(cl)
    if not math.isfinite(cl_f) or not (0.0 < cl_f < 1.0):
        raise ValueError("cl must be finite and in (0, 1)")
    k_i, n_i = int(k), int(n)
    from scipy.stats import beta

    a = 1.0 - cl_f
    lo = 0.0 if k_i == 0 else float(beta.ppf(a / 2, k_i, n_i - k_i + 1))
    hi = 1.0 if k_i == n_i else float(beta.ppf(1 - a / 2, k_i + 1, n_i - k_i))
    return lo, hi


def binned_efficiency(values: Iterable[float], edges: np.ndarray, n_injected_per_bin: np.ndarray,
                      cl: float = 0.6827) -> pd.DataFrame:
    """Efficiency per bin with Clopper-Pearson errors given detected values and injected counts."""
    counts, _ = np.histogram(np.asarray(list(values), dtype=float), bins=edges)
    rows = []
    for i, (k, n) in enumerate(zip(counts, n_injected_per_bin)):
        n = int(round(n))
        lo, hi = clopper_pearson(int(k), n, cl) if n > 0 else (np.nan, np.nan)
        rows.append(dict(lo_edge=edges[i], hi_edge=edges[i + 1], center=0.5 * (edges[i] + edges[i + 1]),
                         n_detected=int(k), n_injected=n, efficiency=k / n if n else np.nan,
                         eff_lo=lo, eff_hi=hi))
    return pd.DataFrame(rows)
