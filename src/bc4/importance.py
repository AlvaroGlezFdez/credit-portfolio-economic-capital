"""Importance sampling for the tail of the credit-loss distribution (Step 11).

Plain Monte Carlo estimates the 99.9% tail from about ``S / 1,000`` scenarios.
Importance sampling draws bad years more often and gives every scenario its
likelihood ratio as a weight (:class:`bc4.simulation.ImportanceSampling`).
This module chooses the sampler and measures how well it works.

Choice of the sampler, in three steps
-------------------------------------
1. **Target loss** ``x``: the VaR 99.9% of a plain *pilot* run on its own
   random stream.
2. **Design point** (:func:`design_point`): the most likely systematic
   scenario that produces the loss ``x`` on average. It minimises the negative
   log density of the systematic draws subject to
   ``E[L | u, V] >= x``:

   * Gaussian copula: ``min |u|^2 / 2`` over the independent factor normals ``u``;
   * Student-t copula: ``min |u|^2 / 2 + V / 2 - (nu / 2 - 1) log V`` over ``u``
     and the chi-square ``V`` (small ``V`` = a "panic" year).

   It is the mode of the zero-variance sampling density, approximated
   (Glasserman and Li 2005). The shift is ``mu = c x u*``, and the chi-square
   scale ``s = V* / (nu - 2)`` puts the mode of ``s chi2_nu`` at ``V*``.
3. **Pilot second moment** (:func:`tune_sampler`): ``c`` is chosen on a grid
   by minimising the estimated relative variance of the tail-probability
   estimator ``P(L > x)`` on a second pilot run (common random numbers across
   ``c``).

A defensive mixture is used: a share ``pi`` of the scenarios comes from the
shifted distribution and the rest from the original one. This bounds every
likelihood ratio by ``1 / (1 - pi)``, so the weights, the self-normalised
estimators and everything downstream stay well behaved.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.stats import norm

from bc4 import risk_measures as rm
from bc4.simulation import (DependenceModel, FactorModel, GaussianCopula, ImportanceSampling, SimulationPortfolio,
                            StudentTCopula, simulate_systems)

FloatArray = NDArray[np.float64]

#: Default share of scenarios drawn from the shifted distribution (likelihood ratio <= 1 / (1 - 0.8) = 5).
DEFAULT_SHARE: float = 0.8
#: Default grid of multipliers of the design-point shift tried on the pilot run.
DEFAULT_MULTIPLIERS: tuple[float, ...] = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
#: Decimals kept in the shift and scale (stable cache keys; any shift gives a valid estimator).
ROUND_DECIMALS: int = 4


def _nu(copula: DependenceModel) -> float | None:
    return getattr(copula, "nu", None)


def conditional_expected_loss(portfolio: SimulationPortfolio, factor_model: FactorModel, copula: GaussianCopula | StudentTCopula,
                              u: FloatArray, v: float | None = None) -> float:
    """``E[L | u, V]``: expected loss given the independent factor normals ``u`` and, for the t copula, ``V``.

    Loan ``i`` defaults iff ``X_i < tau_i sqrt(V / nu)`` (t copula; ``tau_i =
    t_nu^-1(PD_i)``) or ``X_i < tau_i`` (Gaussian; ``tau_i = N^-1(PD_i)``),
    with ``X_i = beta_i' L u + sigma_i eps_i``. Hence the conditional default
    probability is ``N((tau_i sqrt(V / nu) - beta_i' L u) / sigma_i)``.
    """
    z = factor_model.cholesky @ np.asarray(u, dtype=np.float64)
    tau = copula.thresholds(portfolio.pd)
    nu = _nu(copula)
    scale = 1.0 if nu is None else float(np.sqrt(float(v) / nu))
    p = norm.cdf((tau * scale - factor_model.loadings @ z) / factor_model.idiosyncratic_weight)
    return float(portfolio.exposure @ p)


@dataclass(frozen=True)
class DesignPoint:
    """The most likely systematic scenario with ``E[L | u, V] = target``."""

    u: FloatArray
    v: float | None
    target_loss: float
    conditional_loss: float
    converged: bool

    @property
    def norm(self) -> float:
        """``|u|``, the size of the shift in standard deviations."""
        return float(np.linalg.norm(self.u))


def design_point(portfolio: SimulationPortfolio, factor_model: FactorModel, copula: GaussianCopula | StudentTCopula,
                 target_loss: float) -> DesignPoint:
    """Minimise the negative log density of the systematic draws subject to ``E[L | u, V] >= target_loss`` (SLSQP).

    Raises
    ------
    RuntimeError
        If the optimiser fails or the constraint is not met.
    """
    if target_loss <= portfolio.expected_loss:
        raise ValueError("the target loss must exceed the expected loss")
    k = factor_model.n_factors
    nu = _nu(copula)
    x = float(target_loss)

    if nu is None:
        def objective(p: FloatArray) -> float:
            return 0.5 * float(p @ p)

        def constraint(p: FloatArray) -> float:
            return conditional_expected_loss(portfolio, factor_model, copula, p) / x - 1.0

        p0 = -2.0 * np.ones(k) / np.sqrt(k)
    else:
        def objective(p: FloatArray) -> float:  # p = (u, log V)
            return 0.5 * float(p[:k] @ p[:k]) + 0.5 * float(np.exp(p[k])) - (nu / 2.0 - 1.0) * float(p[k])

        def constraint(p: FloatArray) -> float:
            return conditional_expected_loss(portfolio, factor_model, copula, p[:k], float(np.exp(p[k]))) / x - 1.0

        p0 = np.r_[-1.0 * np.ones(k) / np.sqrt(k), np.log(max(nu - 2.0, 0.5))]
    res = minimize(objective, p0, method="SLSQP", constraints=[{"type": "ineq", "fun": constraint}],
                   options={"ftol": 1e-12, "maxiter": 1000})
    u = res.x[:k]
    v = None if nu is None else float(np.exp(res.x[k]))
    loss = conditional_expected_loss(portfolio, factor_model, copula, u, v)
    if not res.success or loss < x * (1 - 1e-6):
        raise RuntimeError(f"design point not found: {res.message} (E[L | u] = {loss:,.0f} vs target {x:,.0f})")
    return DesignPoint(u=u, v=v, target_loss=x, conditional_loss=loss, converged=bool(res.success))


def sampler_from_design(copula: GaussianCopula | StudentTCopula, design: DesignPoint, multiplier: float = 1.0,
                        share: float = DEFAULT_SHARE) -> ImportanceSampling:
    """The defensive-mixture sampler with ``mu = multiplier x u*`` and, for the t copula, ``s = V* / (nu - 2)``."""
    mu = tuple(round(float(m), ROUND_DECIMALS) for m in multiplier * design.u)
    nu = _nu(copula)
    if nu is None:
        s = 1.0
    else:
        if nu <= 2.0 or design.v is None:
            raise ValueError("the chi-square scale rule needs nu > 2")
        s = min(1.0, round(design.v / (nu - 2.0), ROUND_DECIMALS))
    return ImportanceSampling(copula, mu, s, share)


def relative_variance_of_tail_probability(losses: FloatArray, weights: FloatArray, likelihood_ratio_mean: float,
                                          threshold: float) -> tuple[float, float]:
    """``(p, relative variance)`` of the unbiased estimator of ``P(L > threshold)`` per scenario.

    With ``Y = LR x 1{L > threshold}``, the relative variance is ``Var(Y) / p^2``
    (it is ``(1 - p) / p``, about 999, for plain Monte Carlo at the 99.9% level).
    The likelihood ratios are recovered from the normalised weights and their mean.
    """
    lr = np.asarray(weights) * weights.size * likelihood_ratio_mean
    y = lr * (np.asarray(losses) > threshold)
    p = float(y.mean())
    return p, (float(y.var()) / p**2 if p > 0 else np.inf)


def tune_sampler(portfolio: SimulationPortfolio, factor_model: FactorModel, copula: GaussianCopula | StudentTCopula,
                 design: DesignPoint, n_pilot: int, spawn_key: Sequence[int], share: float = DEFAULT_SHARE,
                 multipliers: Sequence[float] = DEFAULT_MULTIPLIERS,
                 block_size: int = 10_000) -> tuple[ImportanceSampling, pd.DataFrame]:
    """Pick the shift multiplier that minimises the pilot estimate of the tail-probability relative variance.

    All candidates run on the same random numbers (:func:`bc4.simulation.simulate_systems`).

    Returns
    -------
    (sampler, candidates)
        ``candidates`` has one row per multiplier: shift size, chi-square scale,
        estimated ``P(L > target)``, relative variance, variance-reduction factor
        against plain Monte Carlo, effective sample size and whether it was chosen.
    """
    samplers = [sampler_from_design(copula, design, c, share) for c in multipliers]
    pilot = simulate_systems(portfolio, [(factor_model, smp) for smp in samplers], n_pilot, spawn_key,
                             block_size=block_size)
    rows = []
    for k, (c, smp) in enumerate(zip(multipliers, samplers, strict=True)):
        lr_mean = pilot.meta["likelihood_ratio_mean"][k]  # type: ignore[index]
        p, rv = relative_variance_of_tail_probability(pilot.total_loss[k], pilot.weights[k], float(lr_mean),
                                                      design.target_loss)
        rows.append({"multiplier": c, "shift_norm": float(np.linalg.norm(smp.factor_shift)), "mixing_scale": smp.mixing_scale,
                     "share": share, "prob_pct": 100.0 * p, "relative_variance": rv,
                     "variance_reduction_x": ((1.0 - p) / p) / rv if p > 0 and rv > 0 else np.nan,
                     "share_of_scenarios_in_tail_pct": 100.0 * float(np.mean(pilot.total_loss[k] > design.target_loss)),
                     "ess_pct": 100.0 * rm.effective_sample_size(pilot.weights[k]) / n_pilot})
    table = pd.DataFrame(rows)
    best = int(table["relative_variance"].idxmin())
    table["chosen"] = table.index == best
    return samplers[best], table


def weight_diagnostics(losses: FloatArray, weights: FloatArray, likelihood_ratio_mean: float | None,
                       alpha: float) -> dict[str, float]:
    """Diagnostics of a weighted sample at level ``alpha``.

    Returns the mean likelihood ratio (should be about one), Kish's effective
    sample size (count and share of ``S``), the largest weight relative to
    ``1 / S``, the VaR, the share of *scenarios* beyond VaR and the share of
    *weight* beyond VaR (``1 - alpha`` by construction, up to the atom at VaR).
    """
    x = np.asarray(losses, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    n = x.size
    var = rm.weighted_var(x, alpha, w)
    beyond = x > var
    ess = rm.effective_sample_size(w)
    return {
        "likelihood_ratio_mean": float("nan") if likelihood_ratio_mean is None else float(likelihood_ratio_mean),
        "ess": ess, "ess_pct": 100.0 * ess / n, "max_weight_x": float(w.max() * n),
        "var": var, "scenarios_beyond_var": int(beyond.sum()), "scenarios_beyond_var_pct": 100.0 * float(beyond.mean()),
        "weight_beyond_var_pct": 100.0 * float(w[beyond].sum()),
    }
