"""Vasicek one-factor model and the asymptotic single risk factor (ASRF) loss (Idea 4, Step 4).

Latent "health" of borrower ``i``: ``A_i = sqrt(rho) Y + sqrt(1 - rho) eps_i`` with
``Y, eps_i ~ N(0, 1)`` independent; default iff ``A_i < N^-1(PD_i)``.

* Conditional PD given the economy ``Y = y``:
  ``PD(y) = N((N^-1(PD) - sqrt(rho) y) / sqrt(1 - rho))``.
* Homogeneous, infinitely granular portfolio: the default rate equals
  ``PD(Y)``; its CDF is ``F(x) = N((sqrt(1 - rho) N^-1(x) - N^-1(PD)) / sqrt(rho))``.
* ASRF loss quantile: with infinitely many small loans, the ``q`` quantile of
  the loss is the conditional expected loss at ``y* = N^-1(1 - q)``:
  ``VaR_q = sum_i EAD_i LGD_i PD_i(y*)``.

This module is the **single source** of the conditional-PD formula;
:mod:`bc4.basel` imports it for the regulatory bracket. It does not depend on
:mod:`bc4.basel`: correlations are passed in, so the same functions serve the
Basel-rho economic model (Step 4c) and flat-rho sensitivities (Step 7).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

FloatArray = NDArray[np.float64]


def _arr(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=np.float64)


def _check_unit_interval(name: str, x: FloatArray) -> None:
    if np.any(np.isnan(x)) or np.any((x <= 0.0) | (x >= 1.0)):
        raise ValueError(f"{name} must lie strictly between 0 and 1")


# ---------------------------------------------------------------------------
# Conditional default probability
# ---------------------------------------------------------------------------


def conditional_pd(pd_: ArrayLike, rho: ArrayLike, y: ArrayLike) -> FloatArray:
    """Default probability given the systematic factor ``Y = y``.

    ``PD(y) = N((N^-1(PD) - sqrt(rho) y) / sqrt(1 - rho))``. Broadcasts over
    ``pd_``, ``rho`` and ``y``.
    """
    p, r = _arr(pd_), _arr(rho)
    _check_unit_interval("PD", p)
    _check_unit_interval("rho", r)
    return norm.cdf((norm.ppf(p) - np.sqrt(r) * _arr(y)) / np.sqrt(1.0 - r))


def worst_economy(confidence_level: float) -> float:
    """Systematic factor value exceeded (downwards) with probability ``1 - q``: ``y* = N^-1(1 - q)``."""
    return float(norm.ppf(1.0 - confidence_level))


def stressed_pd(pd_: ArrayLike, rho: ArrayLike, confidence_level: float) -> FloatArray:
    """Conditional PD in the worst ``1 - q`` economy, ``PD(y*)`` with ``y* = N^-1(1 - q)``.

    Equals the Basel term ``N((N^-1(PD) + sqrt(rho) N^-1(q)) / sqrt(1 - rho))``.
    """
    return conditional_pd(pd_, rho, worst_economy(confidence_level))


# ---------------------------------------------------------------------------
# Vasicek default-rate distribution (homogeneous, infinitely granular)
# ---------------------------------------------------------------------------


def default_rate_cdf(x: ArrayLike, pd_: float, rho: float) -> FloatArray:
    """``F(x) = P(default rate <= x) = N((sqrt(1 - rho) N^-1(x) - N^-1(PD)) / sqrt(rho))``.

    Defined for ``x`` in [0, 1]; returns 0 at 0 and 1 at 1.
    """
    xx = np.clip(_arr(x), 0.0, 1.0)
    with np.errstate(divide="ignore"):
        z = (np.sqrt(1.0 - rho) * norm.ppf(xx) - norm.ppf(pd_)) / np.sqrt(rho)
    return norm.cdf(z)


def default_rate_pdf(x: ArrayLike, pd_: float, rho: float) -> FloatArray:
    """Density of the default rate, ``f(x) = dF/dx``.

    ``f(x) = sqrt((1 - rho) / rho) * exp(N^-1(x)^2 / 2 - (sqrt(1 - rho) N^-1(x) - N^-1(PD))^2 / (2 rho))``
    for ``x`` in (0, 1); 0 outside.
    """
    xx = _arr(x)
    out = np.zeros_like(xx)
    inside = (xx > 0.0) & (xx < 1.0)
    u = norm.ppf(xx[inside])
    out[inside] = np.sqrt((1.0 - rho) / rho) * np.exp(0.5 * u**2 - (np.sqrt(1.0 - rho) * u - norm.ppf(pd_)) ** 2 / (2.0 * rho))
    return out


def default_rate_quantile(alpha: ArrayLike, pd_: float, rho: float) -> FloatArray:
    """Closed-form inverse of :func:`default_rate_cdf`.

    ``F^-1(alpha) = N((N^-1(PD) + sqrt(rho) N^-1(alpha)) / sqrt(1 - rho)) = PD(y)`` at
    ``y = N^-1(1 - alpha)``: the ``alpha`` quantile of the default rate is the
    conditional PD in the economy that is worse with probability ``1 - alpha``.
    """
    a = _arr(alpha)
    _check_unit_interval("alpha", a)
    return conditional_pd(pd_, rho, norm.ppf(1.0 - a))


def default_rate_std(pd_: float, rho: float) -> float:
    """Standard deviation of the default rate: ``Var = N2(N^-1(PD), N^-1(PD); rho) - PD^2``.

    ``N2`` is the bivariate standard normal CDF with correlation ``rho``
    (the joint default probability of two borrowers).
    """
    k = norm.ppf(pd_)
    joint = multivariate_normal(mean=[0.0, 0.0], cov=[[1.0, rho], [rho, 1.0]]).cdf([k, k])
    return float(np.sqrt(max(joint - pd_**2, 0.0)))


def default_rate_mean(pd_: float, rho: float) -> float:
    """Mean of the default rate by numerical integration, ``E[X] = int_0^1 (1 - F(x)) dx``.

    Equals ``PD`` for every ``rho`` (correlation moves risk into the tail
    without changing the average); computed numerically as a check of
    :func:`default_rate_cdf`.
    """
    # Split the range at the median, where most of the mass sits, for accuracy.
    m = float(default_rate_quantile(0.5, pd_, rho))
    pieces = [(0.0, m), (m, 1.0)]
    return float(sum(quad(lambda x: 1.0 - float(default_rate_cdf(x, pd_, rho)), a, b, limit=200, epsabs=1e-13)[0]
                     for a, b in pieces))


def quantile_label(q: float) -> str:
    """Column-name stem of a quantile: 0.5 -> ``median``, 0.99 -> ``q99``, 0.999 -> ``q99_9``."""
    return "median" if q == 0.5 else f"q{q * 100:g}".replace(".", "_")


def default_rate_summary(pd_: float, rhos: ArrayLike, quantiles: tuple[float, ...] = (0.5, 0.99, 0.999)) -> pd.DataFrame:
    """Mean (numerical), standard deviation and quantiles of the default rate for several ``rho``.

    Returns
    -------
    pandas.DataFrame
        One row per ``rho``; rates in %. ``tail_multiplier_x`` is the
        highest quantile divided by ``PD``.
    """
    rows = []
    for r in np.atleast_1d(_arr(rhos)):
        row: dict[str, float] = {
            "rho_pct": 100.0 * r,
            "pd_pct": 100.0 * pd_,
            "mean_pct": 100.0 * default_rate_mean(pd_, r),
            "std_pct": 100.0 * default_rate_std(pd_, r),
        }
        for q in quantiles:
            row[f"{quantile_label(q)}_pct"] = 100.0 * float(default_rate_quantile(q, pd_, r))
        row["tail_multiplier_x"] = float(default_rate_quantile(max(quantiles), pd_, r)) / pd_
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# ASRF portfolio loss quantile
# ---------------------------------------------------------------------------


def asrf_conditional_loss(
    ead: ArrayLike, lgd: ArrayLike, pd_: ArrayLike, rho: ArrayLike, confidence_level: float
) -> FloatArray:
    """Per-loan contribution to the ASRF loss quantile, ``EAD_i LGD_i PD_i(y*)`` (EUR).

    With infinitely many small loans the portfolio loss converges, given
    ``Y``, to its conditional mean; the loss is then a decreasing function of
    ``Y`` alone, so its ``q`` quantile is the conditional mean at
    ``y* = N^-1(1 - q)`` and decomposes additively by loan.
    """
    return _arr(ead) * _arr(lgd) * stressed_pd(pd_, rho, confidence_level)


def asrf_var(ead: ArrayLike, lgd: ArrayLike, pd_: ArrayLike, rho: ArrayLike, confidence_level: float) -> float:
    """ASRF ("analytic") portfolio VaR at ``confidence_level`` (EUR)."""
    return float(asrf_conditional_loss(ead, lgd, pd_, rho, confidence_level).sum())


# ---------------------------------------------------------------------------
# Monte Carlo check of the default-rate distribution
# ---------------------------------------------------------------------------


def simulate_default_rates(
    pd_: float,
    rho: float,
    n_loans: int,
    n_years: int,
    rng: np.random.Generator,
    block_years: int = 1_000,
) -> FloatArray:
    """Simulate the default rate of a homogeneous portfolio loan by loan.

    Each year draws one ``Y`` and ``n_loans`` idiosyncratic ``eps_i``; loan
    ``i`` defaults iff ``sqrt(rho) Y + sqrt(1 - rho) eps_i < N^-1(PD)``. This
    uses the latent-variable model directly (not the conditional-PD formula),
    so it is an independent check of :func:`default_rate_cdf`. Computed in
    blocks of ``block_years`` to bound memory (float32 draws).

    Returns
    -------
    numpy.ndarray
        Default rate of each simulated year, shape ``(n_years,)``.
    """
    threshold = norm.ppf(pd_)
    a, b = np.float32(np.sqrt(rho)), np.float32(np.sqrt(1.0 - rho))
    out = np.empty(n_years, dtype=np.float64)
    for start in range(0, n_years, block_years):
        n = min(block_years, n_years - start)
        y = rng.standard_normal(n, dtype=np.float32)[:, None]
        eps = rng.standard_normal((n, n_loans), dtype=np.float32)
        out[start:start + n] = np.count_nonzero(a * y + b * eps < threshold, axis=1) / n_loans
    return out
