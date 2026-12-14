"""Monte Carlo engine for portfolio credit losses (Step 5; reused in Steps 6-8, 10, 11).

Structure
---------
The engine combines three independent, swappable pieces:

* :class:`SimulationPortfolio`: the loans (EAD, LGD, PD, rho, sector), in EUR.
* :class:`FactorModel`: how loans load on the systematic factors. Latent
  variable of loan ``i``:
  ``A_i = sum_k beta_ik Z_k + sqrt(1 - beta_i' Sigma beta_i) eps_i``, where
  ``Z ~ N(0, Sigma)`` are the systematic factors. With one factor and
  ``beta_i = sqrt(rho_i)``, this is the Vasicek model of Step 4. Step 6
  will use six correlated sector factors (``Sigma`` = the sector correlation
  matrix, drawn via Cholesky) with each loan loading on its own sector.
* A dependence model (:class:`DependenceModel` protocol): draws the
  systematic factors, the idiosyncratic terms and, if any, a common mixing
  variable, and gives the default thresholds. Steps 5-10 use
  :class:`GaussianCopula`. Step 11's :class:`StudentTCopula` adds a mixing
  variable ``chi2_nu / nu`` per scenario (``A_i -> A_i / sqrt(chi2_nu / nu)``)
  and Student-t thresholds. :class:`ImportanceSampling` wraps either one: it
  shifts the mean of the independent factor normals and scales the chi-square
  draw, and gives each scenario its likelihood ratio.

Each piece draws from its own random stream, all derived from
:data:`bc4.config.SEED` and a spawn key. Each independent factor normal
``u_j`` also has its own stream, the first being the one-factor stream.
Two simulations with the same key therefore share:

* the systematic draws, even if their portfolios differ in size;
* the idiosyncratic draws, if they have the same loans;
* across factor models, the first independent normal: ``u_1`` of a k-factor
  model is the ``Y`` of the one-factor model.

These common random numbers make comparisons isolate the change in the
portfolio or the model.

Every result carries a weight per scenario: ``1 / S`` for plain Monte Carlo;
under importance sampling, the likelihood ratios normalised to sum to one
(self-normalised estimator). Every statistic in :mod:`bc4.risk_measures` and
:mod:`bc4.allocation` accepts weights.

Performance: scenarios are processed in blocks (default 10,000 x loans).
Latent variables are float32 (a relative error of about 1e-7 in the default
threshold, negligible); losses are accumulated in float64 from the sparse
default indicators.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.stats import chi2, norm
from scipy.stats import t as student_t

from bc4 import config

FloatArray = NDArray[np.float64]
ArrayLike1d = Sequence[float] | NDArray[np.float64]
ArrayLike2d = Sequence[Sequence[float]] | NDArray[np.float64]

#: Bumped whenever the engine's random-number usage or outputs change, so stale caches are not reused.
ENGINE_VERSION: str = "1"

#: Sub-stream indices appended to a simulation's spawn key.
_FACTOR_STREAM, _MIXING_STREAM, _IDIOSYNCRATIC_STREAM = 0, 1, 2


# ---------------------------------------------------------------------------
# Portfolio
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulationPortfolio:
    """Loan-level inputs of the simulation (amounts in EUR, rates as fractions)."""

    loan_id: NDArray[np.str_]
    ead: FloatArray
    lgd: FloatArray
    pd: FloatArray
    rho: FloatArray
    sector: NDArray[np.int64]
    sector_names: tuple[str, ...] = config.SECTOR_ORDER
    rating_grade: NDArray[np.int64] | None = None

    def __post_init__(self) -> None:
        n = self.ead.size
        for name in ("loan_id", "lgd", "pd", "rho", "sector"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")
        if self.rating_grade is not None and self.rating_grade.shape != (n,):
            raise ValueError(f"rating_grade must have shape ({n},)")
        if np.any(self.ead <= 0) or np.any((self.lgd < 0) | (self.lgd > 1)):
            raise ValueError("EAD must be positive and LGD in [0, 1]")
        if np.any((self.pd <= 0) | (self.pd >= 1)) or np.any((self.rho < 0) | (self.rho >= 1)):
            raise ValueError("PD must lie in (0, 1) and rho in [0, 1)")
        if self.sector.min() < 0 or self.sector.max() >= len(self.sector_names):
            raise ValueError("sector codes out of range")

    @classmethod
    def from_loans(cls, loans: pd.DataFrame, rho: ArrayLike1d, sector_names: Sequence[str] = config.SECTOR_ORDER) -> SimulationPortfolio:
        """Build from the loan table and a per-loan correlation ``rho``."""
        codes = pd.Categorical(loans["sector"].astype(str), categories=list(sector_names)).codes.astype(np.int64)
        if np.any(codes < 0):
            raise ValueError("unknown sector in loans")
        return cls(
            loan_id=loans["loan_id"].astype(str).to_numpy(),
            ead=loans["ead"].to_numpy(np.float64),
            lgd=loans["lgd"].to_numpy(np.float64),
            pd=loans["pd"].to_numpy(np.float64),
            rho=np.asarray(rho, dtype=np.float64),
            sector=codes,
            sector_names=tuple(sector_names),
            rating_grade=loans["rating_grade"].to_numpy(np.int64) if "rating_grade" in loans else None,
        )

    @property
    def n_loans(self) -> int:
        """Number of loans."""
        return int(self.ead.size)

    @property
    def exposure(self) -> FloatArray:
        """Loss given default in EUR, ``EAD x LGD``."""
        return self.ead * self.lgd

    @property
    def expected_loss(self) -> float:
        """Analytic expected loss ``sum PD x LGD x EAD`` (EUR)."""
        return float(np.sum(self.pd * self.exposure))

    def split_loans(self, mask: NDArray[np.bool_], n_pieces: int) -> SimulationPortfolio:
        """Split each loan in ``mask`` into ``n_pieces`` equal loans with the same PD, LGD, rho and sector.

        Total EAD and EL are preserved. The other loans keep their positions;
        the pieces of a split loan replace it, at its position.
        Piece ids are ``<loan_id>#<k>``.
        """
        if n_pieces < 1:
            raise ValueError("n_pieces must be >= 1")
        reps = np.where(mask, n_pieces, 1)
        idx = np.repeat(np.arange(self.n_loans), reps)
        piece = np.concatenate([np.arange(r) for r in reps])
        ids = np.array([f"{self.loan_id[i]}#{p + 1:03d}" if mask[i] else self.loan_id[i] for i, p in zip(idx, piece)])
        return SimulationPortfolio(
            loan_id=ids,
            ead=self.ead[idx] / reps[idx],
            lgd=self.lgd[idx],
            pd=self.pd[idx],
            rho=self.rho[idx],
            sector=self.sector[idx],
            sector_names=self.sector_names,
            rating_grade=None if self.rating_grade is None else self.rating_grade[idx],
        )

    def fingerprint(self) -> str:
        """SHA-256 of the numerical inputs (cache key)."""
        h = hashlib.sha256()
        for a in (self.ead, self.lgd, self.pd, self.rho, self.sector):
            h.update(np.ascontiguousarray(a).tobytes())
        h.update("|".join(self.sector_names).encode())
        return h.hexdigest()



# ---------------------------------------------------------------------------
# Factor model
# ---------------------------------------------------------------------------


def cholesky_factor(corr: ArrayLike2d, allow_semidefinite: bool = False, tol: float = 1e-12) -> FloatArray:
    """Lower-triangular ``L`` with ``L L' = corr``.

    Parameters
    ----------
    corr : array-like
        Symmetric correlation matrix.
    allow_semidefinite : bool
        If False (default) the matrix must be positive definite (all
        eigenvalues > ``tol``), as required for the sector correlation
        matrix. If True, singular positive semi-definite matrices are accepted
        and factorised by a Cholesky recursion that sets the columns with a
        zero pivot to zero. For example, the all-ones matrix gives
        ``L[:, 0] = 1`` and every other column 0: every factor equals the first
        draw, i.e. the one-factor model.

    Raises
    ------
    ValueError
        If the matrix is not square and symmetric, or is not positive
        (semi-)definite. The message reports the smallest eigenvalue.
    """
    c = np.asarray(corr, dtype=np.float64)
    if c.ndim != 2 or c.shape[0] != c.shape[1] or not np.allclose(c, c.T, atol=1e-12):
        raise ValueError("correlation matrix must be square and symmetric")
    min_eig = float(np.linalg.eigvalsh(c).min())
    if min_eig > tol:
        return np.linalg.cholesky(c)
    if not allow_semidefinite or min_eig < -1e-10:
        kind = "positive semi-definite" if allow_semidefinite else "positive definite"
        raise ValueError(f"correlation matrix is not {kind}: smallest eigenvalue {min_eig:.3e}")
    k = c.shape[0]
    low = np.zeros_like(c)
    for j in range(k):
        pivot = c[j, j] - low[j, :j] @ low[j, :j]
        if pivot <= 1e-10:
            continue  # zero pivot: this direction carries no new randomness
        low[j, j] = np.sqrt(pivot)
        low[j + 1:, j] = (c[j + 1:, j] - low[j + 1:, :j] @ low[j, :j]) / low[j, j]
    if not np.allclose(low @ low.T, c, atol=1e-9):
        raise ValueError("semi-definite Cholesky failed to reproduce the matrix")
    return low



@dataclass(frozen=True)
class FactorModel:
    """Loadings of the loans on correlated standard-normal systematic factors.

    Attributes
    ----------
    loadings : numpy.ndarray
        ``beta``, shape ``(n_loans, n_factors)``.
    factor_correlation : numpy.ndarray
        ``Sigma``, shape ``(n_factors, n_factors)``, positive definite with unit diagonal.
    factor_names : tuple of str
        Labels of the factors.
    name : str
        Short description (stored with results).
    """

    loadings: FloatArray
    factor_correlation: FloatArray
    factor_names: tuple[str, ...]
    name: str

    def __post_init__(self) -> None:
        k = self.factor_correlation.shape[0]
        if self.loadings.ndim != 2 or self.loadings.shape[1] != k or self.factor_correlation.shape != (k, k):
            raise ValueError("loadings must be (n_loans, k) and factor_correlation (k, k)")
        if len(self.factor_names) != k:
            raise ValueError("one name per factor")
        if not np.allclose(np.diag(self.factor_correlation), 1.0):
            raise ValueError("factor_correlation must have a unit diagonal")
        cholesky_factor(self.factor_correlation, allow_semidefinite=True)  # raises if not PSD
        sv = self.systematic_variance
        if np.any(sv < 0) or np.any(sv >= 1):
            raise ValueError("systematic variance of every loan must lie in [0, 1)")

    @classmethod
    def single_factor(cls, rho: ArrayLike1d) -> FactorModel:
        """One economy for everybody: ``beta_i = sqrt(rho_i)``."""
        r = np.asarray(rho, dtype=np.float64)
        return cls(loadings=np.sqrt(r)[:, None], factor_correlation=np.ones((1, 1)), factor_names=("Economy",),
                   name="single factor (Basel rho)")

    @classmethod
    def sector_factors(
        cls, rho: ArrayLike1d, sector: NDArray[np.int64], correlation: ArrayLike2d, sector_names: Sequence[str],
    ) -> FactorModel:
        """One factor per sector, correlated by ``correlation``; loan ``i`` loads ``sqrt(rho_i)`` on its own sector only.

        ``A_i = sqrt(rho_i) Z_s(i) + sqrt(1 - rho_i) eps_i`` with ``Z ~ N(0, C)``.
        The systematic variance stays ``rho_i``, as in the one-factor model;
        only the correlation *between* sectors changes (``C_st`` instead of 1).
        """
        r = np.asarray(rho, dtype=np.float64)
        codes = np.asarray(sector, dtype=np.int64)
        k = len(sector_names)
        loadings = np.zeros((r.size, k))
        loadings[np.arange(r.size), codes] = np.sqrt(r)
        return cls(loadings=loadings, factor_correlation=np.asarray(correlation, dtype=np.float64),
                   factor_names=tuple(sector_names), name=f"{k} correlated sector factors (Basel rho)")

    @property
    def n_factors(self) -> int:
        """Number of systematic factors."""
        return int(self.factor_correlation.shape[0])

    @property
    def systematic_variance(self) -> FloatArray:
        """``beta_i' Sigma beta_i`` per loan (= rho_i in the single-factor model)."""
        return np.einsum("ik,kl,il->i", self.loadings, self.factor_correlation, self.loadings)

    @property
    def idiosyncratic_weight(self) -> FloatArray:
        """``sqrt(1 - beta_i' Sigma beta_i)`` per loan."""
        return np.sqrt(1.0 - self.systematic_variance)

    @property
    def cholesky(self) -> FloatArray:
        """Lower-triangular ``L`` with ``L L' = Sigma`` (see :func:`cholesky_factor`)."""
        return cholesky_factor(self.factor_correlation, allow_semidefinite=True)

    def fingerprint(self) -> str:
        """SHA-256 of the loadings and correlation (cache key)."""
        h = hashlib.sha256(np.ascontiguousarray(self.loadings).tobytes())
        h.update(np.ascontiguousarray(self.factor_correlation).tobytes())
        return h.hexdigest()


# ---------------------------------------------------------------------------
# Dependence model (copula)
# ---------------------------------------------------------------------------


class DependenceModel(Protocol):
    """Draws the random pieces of the latent variables; each piece is swappable."""

    name: str

    def draw_factors(self, rngs: Sequence[np.random.Generator], n: int, factor_model: FactorModel) -> FloatArray:
        """Systematic factors, shape ``(n, n_factors)``, from one independent stream per factor (``rngs``)."""
        ...

    def draw_mixing(self, rng: np.random.Generator, n: int) -> FloatArray | None:
        """Common mixing variable per scenario (``None`` if the model has none)."""
        ...

    def draw_idiosyncratic(self, rng: np.random.Generator, n: int, n_loans: int) -> NDArray[np.float32]:
        """Idiosyncratic terms, shape ``(n, n_loans)``, float32."""
        ...

    def thresholds(self, pd_: FloatArray) -> FloatArray:
        """Default thresholds: loan ``i`` defaults iff ``A_i < threshold_i``."""
        ...

    def log_likelihood_ratio(self, z: FloatArray, mixing: FloatArray | None, factor_model: FactorModel) -> FloatArray | None:
        """Log of the likelihood ratio (original over sampling density) per scenario; ``None`` for plain Monte Carlo."""
        ...


@dataclass(frozen=True)
class GaussianCopula:
    """Gaussian dependence: normal factors and idiosyncratic terms, no mixing, threshold ``N^-1(PD)``."""

    name: str = "gaussian"

    def draw_factors(self, rngs: Sequence[np.random.Generator], n: int, factor_model: FactorModel) -> FloatArray:
        k = factor_model.n_factors
        # Independent normals u_j, each from its own stream: u_1 is exactly the one-factor draw.
        u = np.column_stack([rngs[j].standard_normal(n) for j in range(k)])
        return u if k == 1 else u @ factor_model.cholesky.T  # Z = L u, row by row

    def draw_mixing(self, rng: np.random.Generator, n: int) -> FloatArray | None:
        return None

    def draw_idiosyncratic(self, rng: np.random.Generator, n: int, n_loans: int) -> NDArray[np.float32]:
        return rng.standard_normal((n, n_loans), dtype=np.float32)

    def thresholds(self, pd_: FloatArray) -> FloatArray:
        return norm.ppf(pd_)

    def log_likelihood_ratio(self, z: FloatArray, mixing: FloatArray | None, factor_model: FactorModel) -> FloatArray | None:
        return None


@dataclass(frozen=True)
class StudentTCopula:
    """Student-t dependence with ``nu`` degrees of freedom (Step 11).

    The Gaussian latent variable ``X_i`` of the factor model (same factors,
    same idiosyncratic draws) is divided by ``sqrt(V / nu)`` with
    ``V ~ chi2_nu`` drawn once per scenario and shared by every loan:
    ``A_i = sqrt(W) X_i`` with ``W = nu / V``. The vector ``A`` is then
    multivariate Student-t with the same correlation matrix. The threshold
    ``t_nu^-1(PD_i)`` keeps each loan's default probability exactly at
    ``PD_i``, because each ``A_i`` is a standard Student-t variable; only the
    dependence changes.

    ``V`` is drawn by inversion, ``V = F^-1_{chi2_nu}(U)``, from one uniform
    per scenario on the mixing stream. Two copulas with different ``nu`` and the
    same spawn key therefore share ``U`` (and the factors and the idiosyncratic
    draws): common random numbers across ``nu``.
    """

    nu: float

    def __post_init__(self) -> None:
        if not (np.isfinite(self.nu) and self.nu > 0):
            raise ValueError("nu must be a positive finite number (use GaussianCopula for nu = infinity)")

    @property
    def name(self) -> str:
        """Label, part of the cache key."""
        return f"student-t(nu={float(self.nu)!r})"

    def draw_factors(self, rngs: Sequence[np.random.Generator], n: int, factor_model: FactorModel) -> FloatArray:
        return GaussianCopula().draw_factors(rngs, n, factor_model)

    def draw_mixing(self, rng: np.random.Generator, n: int) -> FloatArray | None:
        # U in (0, 1) strictly (random() is k / 2^53 with k < 2^53), so V is finite and positive.
        u = rng.random(n) + 2.0**-54
        return chi2.ppf(u, self.nu) / self.nu

    def draw_idiosyncratic(self, rng: np.random.Generator, n: int, n_loans: int) -> NDArray[np.float32]:
        return GaussianCopula().draw_idiosyncratic(rng, n, n_loans)

    def thresholds(self, pd_: FloatArray) -> FloatArray:
        return student_t.ppf(pd_, self.nu)

    def log_likelihood_ratio(self, z: FloatArray, mixing: FloatArray | None, factor_model: FactorModel) -> FloatArray | None:
        return None


#: Lower bound on the chi-square scale of a pure (share = 1) importance sampler: at or below 1/2 the
#: likelihood ratio has an infinite second moment. A defensive mixture (share < 1) bounds the ratio instead.
MIN_MIXING_SCALE_PURE: float = 0.5


def _shifted_rows(n: int, share: float) -> NDArray[np.bool_]:
    """Rows of a block drawn from the shifted component: ``floor(n x share)`` of them, evenly spread."""
    j = np.arange(n, dtype=np.float64)
    return (np.floor((j + 1.0) * share) - np.floor(j * share)) > 0.5


@dataclass(frozen=True)
class ImportanceSampling:
    """Defensive-mixture importance sampling around a Gaussian or Student-t copula (Step 11).

    A fixed share ``pi`` of the scenarios of every block (evenly spread) is
    drawn from a *shifted* distribution; the others from the original one
    (Hesterberg's defensive mixture with deterministic allocation, Owen and
    Zhou 2000). The shifted distribution changes two things and nothing else:

    * **Mean shift of the factors.** The independent factor normals are drawn
      from ``N(mu, I)`` instead of ``N(0, I)`` (``u = u_0 + mu``, with ``u_0``
      the base draws), so that ``Z = L u`` lands in bad economies more often.
    * **Scale of the chi-square** (Student-t only). ``V`` is drawn as
      ``s x chi2_nu``, ``0 < s <= 1``: small ``V``, i.e. a large ``W``, a
      "panic" year, becomes more frequent. This is an exponential tilt of
      the gamma distribution.

    The idiosyncratic draws are not changed. With ``r(u, V)`` the density
    ratio shifted / original,

    ``r = exp(mu' u - mu' mu / 2) x s^(-nu/2) exp(-V (1 - s) / (2 s))``,

    every scenario's likelihood ratio (original over sampling density) is
    ``1 / (1 - pi + pi r)``. It is bounded by ``1 / (1 - pi)``, whatever the
    shift, so the weights stay well behaved also far in the tail. ``pi = 1``
    is the pure shift (ratio ``1 / r``), for which ``s`` must exceed 1/2. The
    ratio's mean under the sampling distribution is one. With ``mu = 0`` and
    ``s = 1`` the draws, losses and weights equal the base copula's exactly.
    """

    base: GaussianCopula | StudentTCopula
    factor_shift: tuple[float, ...]
    mixing_scale: float = 1.0
    share: float = 1.0

    def __post_init__(self) -> None:
        if not np.all(np.isfinite(self.factor_shift)):
            raise ValueError("factor_shift must be finite")
        if not 0.0 < self.share <= 1.0:
            raise ValueError("share must lie in (0, 1]")
        low = MIN_MIXING_SCALE_PURE if self.share == 1.0 else 0.0
        if not low < self.mixing_scale <= 1.0:
            raise ValueError(f"mixing_scale must lie in ({low}, 1] (share {self.share})")
        if self.mixing_scale != 1.0 and self.nu is None:
            raise ValueError("a chi-square scale needs a Student-t base copula")

    @property
    def nu(self) -> float | None:
        """Degrees of freedom of the base copula (``None`` for the Gaussian)."""
        return getattr(self.base, "nu", None)

    @property
    def is_identity(self) -> bool:
        """True when the sampling distribution equals the base copula's (no shift, no scale)."""
        return not any(m != 0.0 for m in self.factor_shift) and self.mixing_scale == 1.0

    @property
    def name(self) -> str:
        """Label, part of the cache key (exact values of the shift, scale and share)."""
        shift = ",".join(repr(float(m)) for m in self.factor_shift)
        return f"{self.base.name}|IS(mu=[{shift}],s={float(self.mixing_scale)!r},pi={float(self.share)!r})"

    def _check(self, factor_model: FactorModel) -> None:
        if len(self.factor_shift) != factor_model.n_factors:
            raise ValueError(f"factor_shift has {len(self.factor_shift)} entries for {factor_model.n_factors} factors")

    def draw_factors(self, rngs: Sequence[np.random.Generator], n: int, factor_model: FactorModel) -> FloatArray:
        self._check(factor_model)
        k = factor_model.n_factors
        u = np.column_stack([rngs[j].standard_normal(n) for j in range(k)])
        if any(m != 0.0 for m in self.factor_shift):
            rows = _shifted_rows(n, self.share)
            u[rows] += np.asarray(self.factor_shift, dtype=np.float64)
        return u if k == 1 else u @ factor_model.cholesky.T

    def draw_mixing(self, rng: np.random.Generator, n: int) -> FloatArray | None:
        m = self.base.draw_mixing(rng, n)
        if m is None or self.mixing_scale == 1.0:
            return m
        rows = _shifted_rows(n, self.share)
        m[rows] *= self.mixing_scale
        return m

    def draw_idiosyncratic(self, rng: np.random.Generator, n: int, n_loans: int) -> NDArray[np.float32]:
        return self.base.draw_idiosyncratic(rng, n, n_loans)

    def thresholds(self, pd_: FloatArray) -> FloatArray:
        return self.base.thresholds(pd_)

    def log_density_ratio(self, z: FloatArray, mixing: FloatArray | None, factor_model: FactorModel) -> FloatArray:
        """``log r``: log density of the shifted component over the original one, per scenario."""
        self._check(factor_model)
        mu = np.asarray(self.factor_shift, dtype=np.float64)
        # mu' u with u = L^-1 z, computed as (L^-T mu)' z
        eta = mu if factor_model.n_factors == 1 else solve_triangular(factor_model.cholesky.T, mu, lower=False)
        out = np.asarray(z, dtype=np.float64) @ eta - 0.5 * float(mu @ mu)
        s = self.mixing_scale
        if s != 1.0:
            if mixing is None:
                raise ValueError("a chi-square scale needs the mixing draws")
            nu = float(self.nu)  # type: ignore[arg-type]
            v = nu * np.asarray(mixing, dtype=np.float64)  # the drawn chi-square
            out = out - 0.5 * nu * np.log(s) - v * (1.0 - s) / (2.0 * s)
        return out

    def log_likelihood_ratio(self, z: FloatArray, mixing: FloatArray | None, factor_model: FactorModel) -> FloatArray | None:
        if self.is_identity:
            return None  # the sampling distribution is the original one: equal weights, exactly
        log_r = self.log_density_ratio(z, mixing, factor_model)
        if self.share == 1.0:
            return -log_r
        return -np.logaddexp(np.log1p(-self.share), np.log(self.share) + log_r)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    """Per-scenario outputs of a simulation (amounts in EUR).

    Attributes
    ----------
    total_loss : numpy.ndarray
        Portfolio loss per scenario, shape ``(S,)``.
    sector_loss : numpy.ndarray
        Loss per scenario and sector, shape ``(S, n_sectors)``; rows sum to ``total_loss``.
    factors : numpy.ndarray
        Systematic factor draws, shape ``(S, n_factors)``.
    weights : numpy.ndarray
        Scenario weights, shape ``(S,)``, summing to one: ``1 / S``, or the
        normalised likelihood ratios under importance sampling.
    n_defaults : numpy.ndarray
        Number of defaults per scenario.
    loan_default_counts : numpy.ndarray
        Number of scenarios in which each loan defaulted, shape ``(n_loans,)``.
    group_default_counts : dict
        For each requested grouping, defaults per scenario and group, shape ``(S, n_groups)``.
    tracked_defaults : numpy.ndarray
        Default indicators of the tracked loans, shape ``(S, n_tracked)``.
    mixing : numpy.ndarray
        The mixing draw per scenario, ``V / nu`` (Student-t copula), shape
        ``(S,)``; empty for the Gaussian copula. ``W = 1 / mixing``.
    meta : dict
        Settings, fingerprints and runtime.
    """

    total_loss: FloatArray
    sector_loss: FloatArray
    factors: FloatArray
    weights: FloatArray
    n_defaults: NDArray[np.int32]
    loan_default_counts: NDArray[np.int64]
    group_default_counts: dict[str, NDArray[np.int32]] = field(default_factory=dict)
    tracked_defaults: NDArray[np.bool_] = field(default_factory=lambda: np.zeros((0, 0), dtype=bool))
    mixing: FloatArray = field(default_factory=lambda: np.zeros(0))
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_scenarios(self) -> int:
        """Number of scenarios ``S``."""
        return int(self.total_loss.size)

    def head(self, n: int) -> SimulationResult:
        """The first ``n`` scenarios, with weights renormalised (used for convergence studies)."""
        w = self.weights[:n]
        return SimulationResult(
            total_loss=self.total_loss[:n], sector_loss=self.sector_loss[:n], factors=self.factors[:n],
            weights=w / w.sum(), n_defaults=self.n_defaults[:n], loan_default_counts=np.zeros(0, dtype=np.int64),
            group_default_counts={k: v[:n] for k, v in self.group_default_counts.items()},
            tracked_defaults=self.tracked_defaults[:n], mixing=self.mixing[:n],
            meta={**self.meta, "n_scenarios": n, "subset_of": self.n_scenarios},
        )

    def save(self, path: Path) -> Path:
        """Write to an uncompressed ``.npz`` (fast to reload)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {
            "total_loss": self.total_loss, "sector_loss": self.sector_loss, "factors": self.factors,
            "weights": self.weights, "n_defaults": self.n_defaults, "loan_default_counts": self.loan_default_counts,
            "tracked_defaults": self.tracked_defaults, "mixing": self.mixing, "meta_json": np.array(json.dumps(self.meta)),
        }
        arrays.update({f"group__{k}": v for k, v in self.group_default_counts.items()})
        np.savez(path, **arrays)
        return path

    @classmethod
    def load(cls, path: Path) -> SimulationResult:
        """Read a result written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            groups = {k.removeprefix("group__"): z[k] for k in z.files if k.startswith("group__")}
            return cls(
                total_loss=z["total_loss"], sector_loss=z["sector_loss"], factors=z["factors"], weights=z["weights"],
                n_defaults=z["n_defaults"], loan_default_counts=z["loan_default_counts"], group_default_counts=groups,
                tracked_defaults=z["tracked_defaults"], mixing=z["mixing"] if "mixing" in z.files else np.zeros(0),
                meta=json.loads(str(z["meta_json"])),
            )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


def simulation_key(
    portfolio: SimulationPortfolio,
    factor_model: FactorModel,
    copula: DependenceModel,
    n_scenarios: int,
    block_size: int,
    spawn_key: Sequence[int],
    seed: int = config.SEED,
    group_codes: Mapping[str, NDArray[np.int64]] | None = None,
    track: NDArray[np.int64] | None = None,
) -> str:
    """Fingerprint of everything that determines a simulation's output (cache key)."""
    h = hashlib.sha256()
    parts = [ENGINE_VERSION, portfolio.fingerprint(), factor_model.fingerprint(), copula.name, n_scenarios, block_size,
             tuple(spawn_key), seed]
    h.update(repr(parts).encode())
    for k, v in sorted((group_codes or {}).items()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(v).tobytes())
    if track is not None:
        h.update(np.ascontiguousarray(track).tobytes())
    return h.hexdigest()


def _default_blocks(
    portfolio: SimulationPortfolio,
    factor_model: FactorModel,
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int,
    seed: int,
) -> Iterator[tuple[slice, FloatArray, FloatArray | None, NDArray[np.bool_]]]:
    """The scenario blocks of a simulation: ``(slice, factor draws Z, mixing draws or None, default indicators)``.

    The single source of the random draws for :func:`simulate` and
    :func:`replay_defaults`, so both see exactly the same numbers.
    """
    n = portfolio.n_loans
    streams = {piece: np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(*spawn_key, piece)))
               for piece in (_FACTOR_STREAM, _MIXING_STREAM, _IDIOSYNCRATIC_STREAM)}
    # One stream per independent factor draw. The first is the factor stream itself, so the one-factor
    # model and factor 1 of a k-factor model see the same numbers (common random numbers).
    factor_streams = [streams[_FACTOR_STREAM]] + [
        np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(*spawn_key, _FACTOR_STREAM, j)))
        for j in range(1, factor_model.n_factors)]
    beta = factor_model.loadings.astype(np.float32)
    idio_w = factor_model.idiosyncratic_weight.astype(np.float32)
    thr = copula.thresholds(portfolio.pd).astype(np.float32)
    for start in range(0, n_scenarios, block_size):
        b = min(block_size, n_scenarios - start)
        z = copula.draw_factors(factor_streams, b, factor_model)
        mixing = copula.draw_mixing(streams[_MIXING_STREAM], b)
        a = copula.draw_idiosyncratic(streams[_IDIOSYNCRATIC_STREAM], b, n)
        a *= idio_w
        a += z.astype(np.float32) @ beta.T
        if mixing is not None:
            a /= np.sqrt(mixing).astype(np.float32)[:, None]
        yield slice(start, start + b), z, mixing, a < thr


def simulate(
    portfolio: SimulationPortfolio,
    factor_model: FactorModel,
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int = 10_000,
    seed: int = config.SEED,
    group_codes: Mapping[str, NDArray[np.int64]] | None = None,
    track: NDArray[np.int64] | None = None,
) -> SimulationResult:
    """Simulate one-year portfolio losses.

    Per scenario: draw the systematic factors ``Z`` (and the mixing variable,
    if any), then each loan's ``eps_i``. Form
    ``A_i = beta_i' Z + sqrt(1 - beta_i' Sigma beta_i) eps_i``; loan ``i``
    defaults iff ``A_i < threshold_i`` and loses ``EAD_i x LGD_i``.

    Parameters
    ----------
    portfolio, factor_model, copula
        The three pieces of the model (see the module docstring).
    n_scenarios : int
        Number of simulated years ``S``.
    spawn_key : sequence of int
        Random stream: ``SeedSequence(seed, spawn_key=(*spawn_key, piece))``,
        one sub-stream per piece (factors, mixing, idiosyncratic).
    block_size : int
        Scenarios per block (memory ~ ``block_size x n_loans x 4`` bytes per array).
    group_codes : mapping, optional
        ``name -> integer group code per loan``: defaults per scenario and group are recorded.
    track : array of int, optional
        Positions of loans whose default indicator is stored for every scenario.

    Returns
    -------
    SimulationResult
    """
    n = portfolio.n_loans
    if factor_model.loadings.shape[0] != n:
        raise ValueError("factor model and portfolio have different numbers of loans")
    if n_scenarios < 1 or block_size < 1:
        raise ValueError("n_scenarios and block_size must be positive")
    t0 = time.perf_counter()
    exposure = portfolio.exposure
    n_sec = len(portfolio.sector_names)
    groups = dict(group_codes or {})
    n_groups = {k: int(v.max()) + 1 for k, v in groups.items()}
    track_idx = np.asarray(track if track is not None else [], dtype=np.int64)

    total = np.empty(n_scenarios)
    sector_loss = np.empty((n_scenarios, n_sec))
    factors = np.empty((n_scenarios, factor_model.n_factors))
    n_def = np.empty(n_scenarios, dtype=np.int32)
    loan_counts = np.zeros(n, dtype=np.int64)
    group_counts = {k: np.empty((n_scenarios, g), dtype=np.int32) for k, g in n_groups.items()}
    tracked = np.empty((n_scenarios, track_idx.size), dtype=bool)
    mixing_all: FloatArray | None = None
    log_lr: FloatArray | None = None
    llr_fn = getattr(copula, "log_likelihood_ratio", None)

    for sl, z, mixing, default in _default_blocks(portfolio, factor_model, copula, n_scenarios, spawn_key, block_size, seed):
        b = sl.stop - sl.start
        if mixing is not None:
            if mixing_all is None:
                mixing_all = np.empty(n_scenarios)
            mixing_all[sl] = mixing
        llr = llr_fn(z, mixing, factor_model) if llr_fn is not None else None
        if llr is not None:
            if log_lr is None:
                log_lr = np.zeros(n_scenarios)
            log_lr[sl] = llr
        rows, cols = np.nonzero(default)
        factors[sl] = z
        sector_loss[sl] = np.bincount(rows * n_sec + portfolio.sector[cols], weights=exposure[cols],
                                      minlength=b * n_sec).reshape(b, n_sec)
        total[sl] = sector_loss[sl].sum(axis=1)
        n_def[sl] = np.bincount(rows, minlength=b)
        loan_counts += np.bincount(cols, minlength=n)
        for k, codes in groups.items():
            g = n_groups[k]
            group_counts[k][sl] = np.bincount(rows * g + codes[cols], minlength=b * g).reshape(b, g)
        tracked[sl] = default[:, track_idx]

    meta: dict[str, object] = {
        "engine_version": ENGINE_VERSION, "n_scenarios": n_scenarios, "block_size": block_size, "seed": seed,
        "spawn_key": list(spawn_key), "copula": copula.name, "factor_model": factor_model.name,
        "n_loans": n, "sector_names": list(portfolio.sector_names), "tracked_loan_ids": portfolio.loan_id[track_idx].tolist(),
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "key": simulation_key(portfolio, factor_model, copula, n_scenarios, block_size, spawn_key, seed, groups,
                              track_idx if track is not None else None),
    }
    weights = _normalised_weights(log_lr, n_scenarios)
    if log_lr is not None:
        meta["likelihood_ratio_mean"] = float(np.exp(log_lr).mean())
    return SimulationResult(total_loss=total, sector_loss=sector_loss, factors=factors, weights=weights, n_defaults=n_def,
                            loan_default_counts=loan_counts, group_default_counts=group_counts,
                            tracked_defaults=tracked, mixing=mixing_all if mixing_all is not None else np.zeros(0),
                            meta=meta)


def _normalised_weights(log_lr: FloatArray | None, n_scenarios: int) -> FloatArray:
    """Scenario weights summing to one: ``1 / S``, or the likelihood ratios ``exp(log_lr)`` normalised."""
    if log_lr is None:
        return np.full(n_scenarios, 1.0 / n_scenarios)
    lr = np.exp(log_lr)
    if not np.isfinite(lr).all():
        raise FloatingPointError("likelihood ratio overflow; the importance-sampling shift is too large")
    return lr / lr.sum()


def simulate_cached(
    cache_path: Path,
    portfolio: SimulationPortfolio,
    factor_model: FactorModel,
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int = 10_000,
    seed: int = config.SEED,
    group_codes: Mapping[str, NDArray[np.int64]] | None = None,
    track: NDArray[np.int64] | None = None,
    force: bool = False,
    write: bool = True,
) -> tuple[SimulationResult, bool]:
    """Reuse ``cache_path`` if it holds a simulation with the same key; otherwise simulate.

    Returns
    -------
    (result, from_cache)
    """
    key = simulation_key(portfolio, factor_model, copula, n_scenarios, block_size, spawn_key, seed, group_codes, track)
    if not force and cache_path.is_file():
        cached = SimulationResult.load(cache_path)
        if cached.meta.get("key") == key:
            return cached, True
    result = simulate(portfolio, factor_model, copula, n_scenarios, spawn_key, block_size, seed, group_codes, track)
    if write:
        result.save(cache_path)
    return result, False



def replay_defaults(
    portfolio: SimulationPortfolio,
    factor_model: FactorModel,
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    scenarios: NDArray[np.int64],
    block_size: int = 10_000,
    seed: int = config.SEED,
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Re-generate a simulation and return the loan default indicators of chosen scenarios.

    The draws come from the same block generator as :func:`simulate`, so the
    indicators are exactly those of the original run. The returned total
    losses let the caller check this against a cached result.

    Parameters
    ----------
    scenarios : array of int
        Scenario positions (0-based, any order, no duplicates needed).

    Returns
    -------
    (defaults, total_loss)
        ``defaults`` has shape ``(len(scenarios), n_loans)``, in the order of
        ``scenarios``; ``total_loss`` is each chosen scenario's total loss (EUR).
    """
    idx = np.asarray(scenarios, dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= n_scenarios):
        raise ValueError("scenario positions out of range")
    n, n_sec = portfolio.n_loans, len(portfolio.sector_names)
    defaults = np.zeros((idx.size, n), dtype=bool)
    total = np.zeros(idx.size)
    order = np.argsort(idx, kind="stable")
    sorted_idx = idx[order]
    exposure = portfolio.exposure
    for sl, _, _, default in _default_blocks(portfolio, factor_model, copula, n_scenarios, spawn_key, block_size, seed):
        lo, hi = np.searchsorted(sorted_idx, [sl.start, sl.stop])
        if lo == hi:
            continue
        pos = order[lo:hi]
        d = default[sorted_idx[lo:hi] - sl.start]
        defaults[pos] = d
        rows, cols = np.nonzero(d)
        b = d.shape[0]  # same arithmetic as simulate(): sector sums first, then the total
        total[pos] = np.bincount(rows * n_sec + portfolio.sector[cols], weights=exposure[cols],
                                 minlength=b * n_sec).reshape(b, n_sec).sum(axis=1)
    return defaults, total

# ---------------------------------------------------------------------------
# Many factor models on the same scenarios (sensitivity studies)
# ---------------------------------------------------------------------------


@dataclass
class MultiModelLosses:
    """Total loss per scenario of several factor models simulated on the same random numbers.

    Attributes
    ----------
    total_loss : numpy.ndarray
        Shape ``(n_models, S)``; row ``k`` equals
        ``simulate(portfolio, factor_models[k], ...).total_loss`` bit for bit.
    model_names : tuple of str
        One label per row.
    meta : dict
        Settings, fingerprint (``key``) and runtime.
    """

    total_loss: FloatArray
    model_names: tuple[str, ...]
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_scenarios(self) -> int:
        """Number of scenarios ``S``."""
        return int(self.total_loss.shape[1])

    def save(self, path: Path) -> Path:
        """Write to an uncompressed ``.npz``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, total_loss=self.total_loss, model_names=np.array(self.model_names),
                 meta_json=np.array(json.dumps(self.meta)))
        return path

    @classmethod
    def load(cls, path: Path) -> MultiModelLosses:
        """Read a result written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            return cls(total_loss=z["total_loss"], model_names=tuple(str(m) for m in z["model_names"]),
                       meta=json.loads(str(z["meta_json"])))


def multi_model_key(
    portfolio: SimulationPortfolio,
    factor_models: Sequence[FactorModel],
    copula: DependenceModel,
    n_scenarios: int,
    block_size: int,
    spawn_key: Sequence[int],
    seed: int = config.SEED,
) -> str:
    """Fingerprint of everything that determines :func:`simulate_many`'s output (cache key)."""
    parts = [ENGINE_VERSION, "total-loss-only", portfolio.fingerprint(), [fm.fingerprint() for fm in factor_models],
             copula.name, n_scenarios, block_size, tuple(spawn_key), seed]
    return hashlib.sha256(repr(parts).encode()).hexdigest()


def _total_losses(
    portfolio: SimulationPortfolio,
    systems: Sequence[tuple[FactorModel, DependenceModel]],
    variants: Sequence[tuple[int, FloatArray]],
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int,
    seed: int,
) -> tuple[FloatArray, list[FloatArray | None]]:
    """Total loss of each ``(system index, PD vector)`` variant on the same random numbers.

    A *system* is a ``(factor model, copula)`` pair. Each system draws its
    factors and its mixing variable from its own copies of the streams of
    ``spawn_key``, so it sees exactly the numbers of a separate
    :func:`simulate` call. The idiosyncratic draws, by far the most expensive
    part, are made once per block and shared: every copula of this module
    draws them the same way (float32 standard normals). Each system's latent
    variables are formed once and compared with the default threshold of every
    variant that uses it. Every row is bit-identical to
    ``simulate(...).total_loss`` for the portfolio with that PD vector (same
    float32 operations).

    Returns
    -------
    (total, log_lr)
        ``total`` has shape ``(n_variants, S)``; ``log_lr[k]`` is system ``k``'s
        log likelihood ratio per scenario, or ``None`` for plain Monte Carlo.
    """
    n = portfolio.n_loans
    if not systems or not variants:
        raise ValueError("at least one system and one variant are required")
    if any(fm.loadings.shape[0] != n for fm, _ in systems):
        raise ValueError("every factor model must have one row of loadings per loan")
    if n_scenarios < 1 or block_size < 1:
        raise ValueError("n_scenarios and block_size must be positive")
    for m, pd_ in variants:
        if not 0 <= m < len(systems):
            raise ValueError(f"system index {m} out of range")
        if np.shape(pd_) != (n,) or np.any((np.asarray(pd_) <= 0) | (np.asarray(pd_) >= 1)):
            raise ValueError("each PD vector must have one PD in (0, 1) per loan")

    def stream(*piece: int) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(*spawn_key, *piece)))

    # Per system: its factor streams (the first is the factor stream itself, as in _default_blocks) and mixing stream.
    own = [([stream(_FACTOR_STREAM)] + [stream(_FACTOR_STREAM, j) for j in range(1, fm.n_factors)], stream(_MIXING_STREAM))
           for fm, _ in systems]
    idio = stream(_IDIOSYNCRATIC_STREAM)
    prepared = [(fm, cop, fm.loadings.astype(np.float32), fm.idiosyncratic_weight.astype(np.float32),
                 getattr(cop, "log_likelihood_ratio", None)) for fm, cop in systems]
    thresholds = [(m, systems[m][1].thresholds(np.asarray(pd_, dtype=np.float64)).astype(np.float32)) for m, pd_ in variants]
    exposure = portfolio.exposure
    n_sec = len(portfolio.sector_names)
    total = np.empty((len(variants), n_scenarios))
    log_lr: list[FloatArray | None] = [None] * len(systems)
    work = np.empty((min(block_size, n_scenarios), n), dtype=np.float32)
    first_copula = systems[0][1]

    for start in range(0, n_scenarios, block_size):
        b = min(block_size, n_scenarios - start)
        sl = slice(start, start + b)
        eps = first_copula.draw_idiosyncratic(idio, b, n)
        for m, ((fm, cop, beta, idio_w, llr_fn), (f_streams, m_stream)) in enumerate(zip(prepared, own, strict=True)):
            z = cop.draw_factors(f_streams, b, fm)
            mixing = cop.draw_mixing(m_stream, b)
            llr = llr_fn(z, mixing, fm) if llr_fn is not None else None
            if llr is not None:
                if log_lr[m] is None:
                    log_lr[m] = np.zeros(n_scenarios)
                log_lr[m][sl] = llr  # type: ignore[index]
            a = np.multiply(eps, idio_w, out=work[:b])  # same float32 operations as simulate()
            a += z.astype(np.float32) @ beta.T
            if mixing is not None:
                a /= np.sqrt(mixing).astype(np.float32)[:, None]
            for v, (vm, thr) in enumerate(thresholds):
                if vm != m:
                    continue
                rows, cols = np.nonzero(a < thr)
                sector_loss = np.bincount(rows * n_sec + portfolio.sector[cols], weights=exposure[cols],
                                          minlength=b * n_sec).reshape(b, n_sec)
                total[v, sl] = sector_loss.sum(axis=1)
    return total, log_lr


def simulate_many(
    portfolio: SimulationPortfolio,
    factor_models: Sequence[FactorModel],
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int = 10_000,
    seed: int = config.SEED,
    model_names: Sequence[str] | None = None,
) -> MultiModelLosses:
    """Total losses of several factor models on the *same* random numbers, in one pass.

    Equivalent to calling :func:`simulate` once per model with the same
    ``spawn_key`` and keeping ``total_loss``: every row is bit-identical to
    that call (unit-tested). The idiosyncratic draws, by far the most expensive
    part, are made once per block and shared by every model; each model's
    factor draws come from copies of the same streams. Only the total loss is
    kept, so memory is ``8 x n_models x S`` bytes.
    """
    if not factor_models:
        raise ValueError("at least one factor model is required")
    names = tuple(model_names) if model_names is not None else tuple(fm.name for fm in factor_models)
    if len(names) != len(factor_models):
        raise ValueError("one name per factor model")
    t0 = time.perf_counter()
    total, _ = _total_losses(portfolio, [(fm, copula) for fm in factor_models],
                             [(m, portfolio.pd) for m in range(len(factor_models))], n_scenarios, spawn_key, block_size, seed)
    meta: dict[str, object] = {
        "engine_version": ENGINE_VERSION, "n_scenarios": n_scenarios, "block_size": block_size, "seed": seed,
        "spawn_key": list(spawn_key), "copula": copula.name, "n_loans": portfolio.n_loans,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "key": multi_model_key(portfolio, factor_models, copula, n_scenarios, block_size, spawn_key, seed),
    }
    return MultiModelLosses(total_loss=total, model_names=names, meta=meta)


def variants_key(
    portfolio: SimulationPortfolio,
    factor_models: Sequence[FactorModel],
    variants: Sequence[tuple[int, FloatArray]],
    copula: DependenceModel,
    n_scenarios: int,
    block_size: int,
    spawn_key: Sequence[int],
    seed: int = config.SEED,
) -> str:
    """Fingerprint of everything that determines :func:`simulate_variants`'s output (cache key)."""
    h = hashlib.sha256()
    parts = [ENGINE_VERSION, "variants-total-loss-only", portfolio.fingerprint(), [fm.fingerprint() for fm in factor_models],
             [m for m, _ in variants], copula.name, n_scenarios, block_size, tuple(spawn_key), seed]
    h.update(repr(parts).encode())
    for _, pd_ in variants:
        h.update(np.ascontiguousarray(pd_, dtype=np.float64).tobytes())
    return h.hexdigest()


def simulate_variants(
    portfolio: SimulationPortfolio,
    factor_models: Sequence[FactorModel],
    variants: Sequence[tuple[int, ArrayLike1d]],
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int = 10_000,
    seed: int = config.SEED,
    names: Sequence[str] | None = None,
) -> MultiModelLosses:
    """Total losses of several PD vectors (and factor models) on the *same* random numbers, in one pass.

    ``variants[k] = (m, pd)`` simulates the portfolio with PDs ``pd`` (EAD, LGD
    and sectors unchanged) under ``factor_models[m]``. Row ``k`` is
    bit-identical to ``simulate(portfolio with pd, factor_models[m], ...)``
    with the same ``spawn_key`` (unit-tested): only the default thresholds
    move, the economies and idiosyncratic draws are the same. Used for PD
    stress tests (Step 10).
    """
    vs = [(int(m), np.asarray(pd_, dtype=np.float64)) for m, pd_ in variants]
    labels = tuple(names) if names is not None else tuple(f"variant {k}" for k in range(len(vs)))
    if len(labels) != len(vs):
        raise ValueError("one name per variant")
    t0 = time.perf_counter()
    total, _ = _total_losses(portfolio, [(fm, copula) for fm in factor_models], vs, n_scenarios, spawn_key, block_size, seed)
    meta: dict[str, object] = {
        "engine_version": ENGINE_VERSION, "n_scenarios": n_scenarios, "block_size": block_size, "seed": seed,
        "spawn_key": list(spawn_key), "copula": copula.name, "n_loans": portfolio.n_loans,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "key": variants_key(portfolio, factor_models, vs, copula, n_scenarios, block_size, spawn_key, seed),
    }
    return MultiModelLosses(total_loss=total, model_names=labels, meta=meta)


def simulate_variants_cached(
    cache_path: Path,
    portfolio: SimulationPortfolio,
    factor_models: Sequence[FactorModel],
    variants: Sequence[tuple[int, ArrayLike1d]],
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int = 10_000,
    seed: int = config.SEED,
    names: Sequence[str] | None = None,
    force: bool = False,
    write: bool = True,
) -> tuple[MultiModelLosses, bool]:
    """Reuse ``cache_path`` if its key matches; otherwise run :func:`simulate_variants`.

    Returns
    -------
    (result, from_cache)
    """
    vs = [(int(m), np.asarray(pd_, dtype=np.float64)) for m, pd_ in variants]
    key = variants_key(portfolio, factor_models, vs, copula, n_scenarios, block_size, spawn_key, seed)
    if not force and cache_path.is_file():
        cached = MultiModelLosses.load(cache_path)
        if cached.meta.get("key") == key:
            return cached, True
    result = simulate_variants(portfolio, factor_models, vs, copula, n_scenarios, spawn_key, block_size, seed, names)
    if write:
        result.save(cache_path)
    return result, False


def simulate_many_cached(
    cache_path: Path,
    portfolio: SimulationPortfolio,
    factor_models: Sequence[FactorModel],
    copula: DependenceModel,
    n_scenarios: int,
    spawn_key: Sequence[int],
    block_size: int = 10_000,
    seed: int = config.SEED,
    model_names: Sequence[str] | None = None,
    force: bool = False,
    write: bool = True,
) -> tuple[MultiModelLosses, bool]:
    """Reuse ``cache_path`` if its key matches; otherwise run :func:`simulate_many`.

    Returns
    -------
    (result, from_cache)
    """
    key = multi_model_key(portfolio, factor_models, copula, n_scenarios, block_size, spawn_key, seed)
    if not force and cache_path.is_file():
        cached = MultiModelLosses.load(cache_path)
        if cached.meta.get("key") == key:
            return cached, True
    result = simulate_many(portfolio, factor_models, copula, n_scenarios, spawn_key, block_size, seed, model_names)
    if write:
        result.save(cache_path)
    return result, False


# ---------------------------------------------------------------------------
# Several (factor model, copula) systems on the same random numbers (Step 11)
# ---------------------------------------------------------------------------


@dataclass
class SystemLosses:
    """Total losses of several ``(factor model, copula)`` systems and PD vectors on the same random numbers.

    Attributes
    ----------
    total_loss : numpy.ndarray
        Shape ``(n_variants, S)``; row ``k`` equals ``simulate(...).total_loss``
        for its system and PD vector, bit for bit.
    weights : numpy.ndarray
        Shape ``(n_systems, S)``; each row sums to one (``1 / S`` for plain Monte Carlo).
    variant_system : numpy.ndarray
        The system of each variant, shape ``(n_variants,)``.
    variant_names, system_names : tuple of str
        Labels.
    meta : dict
        Settings, fingerprint (``key``), the mean likelihood ratio per system and runtime.
    """

    total_loss: FloatArray
    weights: FloatArray
    variant_system: NDArray[np.int64]
    variant_names: tuple[str, ...]
    system_names: tuple[str, ...]
    meta: dict[str, object] = field(default_factory=dict)

    @property
    def n_scenarios(self) -> int:
        """Number of scenarios ``S``."""
        return int(self.total_loss.shape[1])

    def variant(self, name: str) -> tuple[FloatArray, FloatArray]:
        """``(total_loss, weights)`` of the variant called ``name``."""
        k = self.variant_names.index(name)
        return self.total_loss[k], self.weights[int(self.variant_system[k])]

    def save(self, path: Path) -> Path:
        """Write to an uncompressed ``.npz``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, total_loss=self.total_loss, weights=self.weights, variant_system=self.variant_system,
                 variant_names=np.array(self.variant_names), system_names=np.array(self.system_names),
                 meta_json=np.array(json.dumps(self.meta)))
        return path

    @classmethod
    def load(cls, path: Path) -> SystemLosses:
        """Read a result written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            return cls(total_loss=z["total_loss"], weights=z["weights"], variant_system=z["variant_system"],
                       variant_names=tuple(str(m) for m in z["variant_names"]),
                       system_names=tuple(str(m) for m in z["system_names"]), meta=json.loads(str(z["meta_json"])))


def systems_key(
    portfolio: SimulationPortfolio,
    systems: Sequence[tuple[FactorModel, DependenceModel]],
    variants: Sequence[tuple[int, FloatArray]],
    n_scenarios: int,
    block_size: int,
    spawn_key: Sequence[int],
    seed: int = config.SEED,
) -> str:
    """Fingerprint of everything that determines :func:`simulate_systems`'s output (cache key)."""
    h = hashlib.sha256()
    parts = [ENGINE_VERSION, "systems-total-loss-only", portfolio.fingerprint(),
             [(fm.fingerprint(), cop.name) for fm, cop in systems], [m for m, _ in variants], n_scenarios, block_size,
             tuple(spawn_key), seed]
    h.update(repr(parts).encode())
    for _, pd_ in variants:
        h.update(np.ascontiguousarray(pd_, dtype=np.float64).tobytes())
    return h.hexdigest()


def simulate_systems(
    portfolio: SimulationPortfolio,
    systems: Sequence[tuple[FactorModel, DependenceModel]],
    n_scenarios: int,
    spawn_key: Sequence[int],
    variants: Sequence[tuple[int, ArrayLike1d]] | None = None,
    block_size: int = 10_000,
    seed: int = config.SEED,
    system_names: Sequence[str] | None = None,
    variant_names: Sequence[str] | None = None,
) -> SystemLosses:
    """Total losses of several dependence models (and PD vectors) on the *same* random numbers, in one pass.

    ``systems[m] = (factor model, copula)``; ``variants[k] = (m, pd)``
    simulates the portfolio with PDs ``pd`` under system ``m`` (default: one
    variant per system with the portfolio's own PDs). Each row is bit-identical
    to the corresponding :func:`simulate` call with the same ``spawn_key``
    (unit-tested): all systems share the idiosyncratic draws, and the factor and
    mixing streams start from the same state, so Gaussian, Student-t and
    importance-sampling runs are compared on common random numbers. Used for the
    Step 11 sensitivity to ``nu``.
    """
    vs = ([(m, portfolio.pd) for m in range(len(systems))] if variants is None
          else [(int(m), np.asarray(pd_, dtype=np.float64)) for m, pd_ in variants])
    s_names = tuple(system_names) if system_names is not None else tuple(f"{fm.name} | {cop.name}" for fm, cop in systems)
    v_names = tuple(variant_names) if variant_names is not None else (
        s_names if variants is None else tuple(f"variant {k}" for k in range(len(vs))))
    if len(s_names) != len(systems) or len(v_names) != len(vs):
        raise ValueError("one name per system and per variant")
    t0 = time.perf_counter()
    total, log_lr = _total_losses(portfolio, systems, vs, n_scenarios, spawn_key, block_size, seed)
    weights = np.vstack([_normalised_weights(llr, n_scenarios) for llr in log_lr])
    meta: dict[str, object] = {
        "engine_version": ENGINE_VERSION, "n_scenarios": n_scenarios, "block_size": block_size, "seed": seed,
        "spawn_key": list(spawn_key), "copulas": [cop.name for _, cop in systems], "n_loans": portfolio.n_loans,
        "likelihood_ratio_mean": [None if llr is None else float(np.exp(llr).mean()) for llr in log_lr],
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "key": systems_key(portfolio, systems, vs, n_scenarios, block_size, spawn_key, seed),
    }
    return SystemLosses(total_loss=total, weights=weights, variant_system=np.array([m for m, _ in vs], dtype=np.int64),
                        variant_names=v_names, system_names=s_names, meta=meta)


def simulate_systems_cached(
    cache_path: Path,
    portfolio: SimulationPortfolio,
    systems: Sequence[tuple[FactorModel, DependenceModel]],
    n_scenarios: int,
    spawn_key: Sequence[int],
    variants: Sequence[tuple[int, ArrayLike1d]] | None = None,
    block_size: int = 10_000,
    seed: int = config.SEED,
    system_names: Sequence[str] | None = None,
    variant_names: Sequence[str] | None = None,
    force: bool = False,
    write: bool = True,
) -> tuple[SystemLosses, bool]:
    """Reuse ``cache_path`` if its key matches; otherwise run :func:`simulate_systems`.

    Returns
    -------
    (result, from_cache)
    """
    vs = ([(m, portfolio.pd) for m in range(len(systems))] if variants is None
          else [(int(m), np.asarray(pd_, dtype=np.float64)) for m, pd_ in variants])
    key = systems_key(portfolio, systems, vs, n_scenarios, block_size, spawn_key, seed)
    if not force and cache_path.is_file():
        cached = SystemLosses.load(cache_path)
        if cached.meta.get("key") == key:
            return cached, True
    result = simulate_systems(portfolio, systems, n_scenarios, spawn_key, vs, block_size, seed, system_names, variant_names)
    if write:
        result.save(cache_path)
    return result, False
