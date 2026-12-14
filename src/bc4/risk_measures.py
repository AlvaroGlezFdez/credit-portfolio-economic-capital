"""Risk measures of a simulated loss distribution, with per-scenario weights (Steps 4-11).

Every estimator takes losses ``L_1..L_S`` and optional weights ``w_1..w_S``
(non-negative; normalised internally to sum to one). Equal weights give the
usual empirical estimators; Step 11's importance sampling passes likelihood
ratios.

Definitions (weighted empirical distribution ``F_w(x) = sum_{L_s <= x} w_s``):

* ``VaR_a = min{x : F_w(x) >= a}``, the lower ``a``-quantile. With equal
  weights it is the order statistic ``L_(ceil(S a))`` (``numpy.quantile`` with
  ``method="inverted_cdf"``).
* ``ES_a = [E_w(L 1{L > VaR_a}) + VaR_a (F_w(VaR_a) - a)] / (1 - a)``
  (Acerbi and Tasche, 2002): the average loss in the worst ``1 - a`` of
  probability mass, splitting the atom at VaR when needed. With equal
  weights and ``S (1 - a)`` an integer it is the mean of the
  ``S (1 - a)`` largest losses.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import beta, norm

FloatArray = NDArray[np.float64]

#: Two-sided 95% normal quantile.
Z95: float = float(norm.ppf(0.975))


def _prepare(losses: ArrayLike, weights: ArrayLike | None) -> tuple[FloatArray, FloatArray]:
    x = np.asarray(losses, dtype=np.float64).ravel()
    if x.size == 0:
        raise ValueError("losses must not be empty")
    if weights is None:
        return x, np.full(x.size, 1.0 / x.size)
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.shape != x.shape:
        raise ValueError(f"shape mismatch: losses {x.shape} vs weights {w.shape}")
    if np.any(w < 0) or not np.isfinite(w).all() or w.sum() <= 0:
        raise ValueError("weights must be finite, non-negative and not all zero")
    return x, w / w.sum()


def _check_level(alpha: float) -> None:
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")


def is_uniform(weights: ArrayLike | None) -> bool:
    """True when ``weights`` is ``None`` or all weights are equal."""
    if weights is None:
        return True
    w = np.asarray(weights, dtype=np.float64)
    return bool(np.allclose(w, w.flat[0], rtol=1e-12, atol=0.0))


def weighted_mean(losses: ArrayLike, weights: ArrayLike | None = None) -> float:
    """Weighted mean ``sum w L / sum w`` (expected loss)."""
    x, w = _prepare(losses, weights)
    return float(np.dot(w, x))


def mean_standard_error(losses: ArrayLike, weights: ArrayLike | None = None) -> float:
    """Standard error of :func:`weighted_mean`: ``sqrt(sum w^2 (L - mean)^2)`` with normalised weights.

    Equal weights give ``s / sqrt(S)`` with the population standard deviation ``s``.
    """
    x, w = _prepare(losses, weights)
    m = float(np.dot(w, x))
    return float(np.sqrt(np.sum(w**2 * (x - m) ** 2)))


def _sorted_with_cdf(x: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    if is_uniform(ws):  # exact k / S, free of cumulative rounding
        return xs, ws, np.arange(1, xs.size + 1, dtype=np.float64) / xs.size
    return xs, ws, np.cumsum(ws)


def _var_index(cdf: FloatArray, alpha: float) -> int:
    # Tolerance so that alpha = k/S with equal weights hits L_(k) despite rounding in cumsum.
    return min(int(np.searchsorted(cdf, alpha - 1e-12, side="left")), cdf.size - 1)


def weighted_var(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> float:
    """Value at risk at level ``alpha``: the lower ``alpha``-quantile of the weighted distribution."""
    _check_level(alpha)
    x, w = _prepare(losses, weights)
    xs, _, cdf = _sorted_with_cdf(x, w)
    return float(xs[_var_index(cdf, alpha)])


def weighted_es(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> float:
    """Expected shortfall at level ``alpha`` (Acerbi-Tasche; see the module docstring)."""
    _check_level(alpha)
    x, w = _prepare(losses, weights)
    return _es_sorted(*_sorted_with_cdf(x, w), alpha)


def _es_sorted(xs: FloatArray, ws: FloatArray, cdf: FloatArray, alpha: float) -> float:
    k = _var_index(cdf, alpha)
    var = xs[k]
    last = int(np.searchsorted(xs, var, side="right")) - 1  # last position with L <= VaR
    tail = float(np.dot(ws[last + 1:], xs[last + 1:]))
    at_var = float(cdf[last]) - alpha  # F_w(VaR) - alpha, >= 0
    return (tail + var * max(at_var, 0.0)) / (1.0 - alpha)


def var_es(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> tuple[float, float]:
    """VaR and ES at the same level with a single sort."""
    _check_level(alpha)
    x, w = _prepare(losses, weights)
    xs, ws, cdf = _sorted_with_cdf(x, w)
    return float(xs[_var_index(cdf, alpha)]), _es_sorted(xs, ws, cdf, alpha)


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def order_statistic_ranks(n: int, alpha: float, z: float = Z95) -> tuple[int, int]:
    """1-based ranks ``(l, u)`` of a distribution-free interval for the ``alpha``-quantile.

    The number of observations below the true quantile is Binomial(n, alpha);
    with the normal approximation, ``[L_(l), L_(u)]`` covers the quantile with
    probability about 95% for ``z = 1.96``:
    ``l = floor(n a - z sqrt(n a (1 - a)))``, ``u = ceil(n a + z sqrt(n a (1 - a)))``,
    clipped to ``[1, n]``.
    """
    _check_level(alpha)
    half = z * np.sqrt(n * alpha * (1.0 - alpha))
    lo = int(np.floor(n * alpha - half))
    hi = int(np.ceil(n * alpha + half))
    return max(lo, 1), min(hi, n)


def quantile_ci(losses: ArrayLike, alpha: float, z: float = Z95, assume_sorted: bool = False) -> tuple[float, float]:
    """Order-statistics 95% interval for the ``alpha``-quantile (equal weights only)."""
    x = np.asarray(losses, dtype=np.float64).ravel()
    xs = x if assume_sorted else np.sort(x)
    lo, hi = order_statistic_ranks(xs.size, alpha, z)
    return float(xs[lo - 1]), float(xs[hi - 1])


def bootstrap(
    losses: ArrayLike,
    statistic: Callable[[FloatArray, FloatArray], NDArray[np.float64]],
    n_resamples: int,
    rng: np.random.Generator,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Non-parametric bootstrap over scenarios.

    Each resample draws ``S`` scenario indices uniformly with replacement;
    each drawn scenario keeps its own weight, renormalised within the
    resample. ``statistic(losses, weights)`` returns a 1-d array of values.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_resamples, n_statistics)``.
    """
    x, w = _prepare(losses, weights)
    out = []
    for _ in range(n_resamples):
        idx = rng.integers(0, x.size, size=x.size)
        out.append(np.atleast_1d(statistic(x[idx], w[idx])))
    return np.vstack(out)


def percentile_interval(draws: ArrayLike, level: float = 0.95) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Percentile bootstrap interval, column by column."""
    d = np.asarray(draws, dtype=np.float64)
    a = (1.0 - level) / 2.0
    return np.quantile(d, a, axis=0), np.quantile(d, 1.0 - a, axis=0)


def binomial_interval(successes: int, trials: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a binomial proportion.

    ``[B(a/2; x, n - x + 1), B(1 - a/2; x + 1, n - x)]`` with ``B`` the beta
    quantile, and the bounds 0 (x = 0) and 1 (x = n) at the edges. It never
    covers less than ``level``, also for proportions near zero.
    """
    if trials < 1 or not 0 <= successes <= trials:
        raise ValueError("need 0 <= successes <= trials and trials >= 1")
    a = 1.0 - level
    lo = 0.0 if successes == 0 else float(beta.ppf(a / 2, successes, trials - successes + 1))
    hi = 1.0 if successes == trials else float(beta.ppf(1 - a / 2, successes + 1, trials - successes))
    return lo, hi


def exceedance_probability(losses: ArrayLike, threshold: float, level: float = 0.95) -> tuple[float, float, float]:
    """``P(L > threshold)`` from equally weighted scenarios, with its exact binomial interval.

    Returns ``(p, low, high)``. The count of scenarios with a loss strictly
    above ``threshold`` is binomial(S, p) when the scenarios are independent.
    """
    x = np.asarray(losses, dtype=np.float64)
    if x.ndim != 1 or x.size == 0:
        raise ValueError("losses must be a non-empty 1-D array")
    k = int(np.count_nonzero(x > threshold))
    lo, hi = binomial_interval(k, x.size, level)
    return k / x.size, lo, hi


def weighted_exceedance_probability(losses: ArrayLike, threshold: float, weights: ArrayLike | None = None,
                                    level: float = 0.95) -> tuple[float, float, float, float]:
    """``P(L > threshold)`` from weighted scenarios, with a normal interval (importance sampling).

    The estimate is ``p = sum w 1{L > threshold}`` with normalised weights; its
    standard error is the delta-method one of a self-normalised estimator,
    ``sqrt(sum w^2 (1{L > threshold} - p)^2)``. With equal weights this is the
    usual ``sqrt(p (1 - p) / S)``; prefer :func:`exceedance_probability`'s exact
    interval then.

    Returns
    -------
    (p, low, high, standard_error)
    """
    x, w = _prepare(losses, weights)
    if not 0.0 < level < 1.0:
        raise ValueError("level must lie in (0, 1)")
    hit = (x > threshold).astype(np.float64)
    p = float(w @ hit)
    se = float(np.sqrt(np.sum(w**2 * (hit - p) ** 2)))
    z = float(norm.ppf(0.5 + level / 2.0))
    return p, max(p - z * se, 0.0), min(p + z * se, 1.0), se


def effective_sample_size(weights: ArrayLike) -> float:
    """Kish's effective sample size ``(sum w)^2 / sum w^2`` (equals ``S`` for equal weights)."""
    w = np.asarray(weights, dtype=np.float64).ravel()
    if w.size == 0 or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative and not all zero")
    return float(w.sum() ** 2 / np.sum(w**2))


def tail_statistics(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> NDArray[np.float64]:
    """``[EL, VaR_a, ES_a, VaR_a - EL]`` of a (weighted) loss sample."""
    el = weighted_mean(losses, weights)
    var, es = var_es(losses, alpha, weights)
    return np.array([el, var, es, var - el])


def bootstrap_tail_statistics(
    losses: ArrayLike,
    alpha: float,
    n_resamples: int,
    rng: np.random.Generator,
    weights: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Bootstrap draws of ``[EL, VaR_a, ES_a, VaR_a - EL]``, shape ``(n_resamples, 4)``.

    With equal weights an exact shortcut avoids sorting every resample. The
    losses are sorted once. In each resample (``S`` indices drawn with
    replacement), the mean is the sum of the drawn losses / ``S``, and VaR
    and ES only involve the largest losses. So it suffices to count how many
    times each of the top ``M`` scenarios was drawn, with ``M`` about five
    times the number of scenarios beyond VaR. The result equals a full
    bootstrap as long as the resample contains enough draws from the top
    ``M``, which is checked; any resample that fails the check is recomputed in full.
    Unequal weights use the generic :func:`bootstrap`.
    """
    _check_level(alpha)
    if not is_uniform(weights):
        return bootstrap(losses, lambda l, w: tail_statistics(l, alpha, w), n_resamples, rng, weights)
    xs = np.sort(np.asarray(losses, dtype=np.float64).ravel())
    n = xs.size
    k = int(np.ceil(n * alpha - 1e-9))  # VaR = L_(k)
    need = n - k + 1  # draws needed at or above VaR
    m = min(n, 5 * need + 100)
    top = xs[n - m:]
    out = np.empty((n_resamples, 4))
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        el = float(xs[idx].sum()) / n
        counts = np.bincount(idx[idx >= n - m] - (n - m), minlength=m)
        n_top = int(counts.sum())
        if n_top < need:  # practically impossible; fall back to the full computation
            out[b] = tail_statistics(xs[idx], alpha)
            continue
        cdf = 1.0 - (n_top - np.cumsum(counts)) / n
        es_args = (top, counts / n, cdf, alpha)
        var = float(top[_var_index(cdf, alpha)])
        out[b] = (el, var, _es_sorted(*es_args), var - el)
    return out


def bootstrap_tail_statistics_paired(
    series: Sequence[ArrayLike],
    alpha: float,
    n_resamples: int,
    rng: np.random.Generator,
    weights: Sequence[ArrayLike | None] | None = None,
) -> NDArray[np.float64]:
    """Paired bootstrap of ``[EL, VaR_a, ES_a, VaR_a - EL]`` for several loss series on the same scenarios.

    Each resample draws one set of ``S`` scenario indices and applies it to
    every series. This preserves the dependence between the series, e.g.
    two models simulated with common random numbers, so the spread of the
    *difference* between two series is estimated correctly. It is usually far
    narrower than the two separate intervals suggest. Equal weights only;
    uses the same exact top-``M`` shortcut as :func:`bootstrap_tail_statistics`, counting
    how often each scenario is drawn once per resample.

    ``weights`` (one array, or ``None`` for equal weights, per series) switches
    to :func:`_bootstrap_paired_weighted`, for importance-sampling runs.

    Returns
    -------
    numpy.ndarray
        Shape ``(n_resamples, n_series, 4)``.
    """
    _check_level(alpha)
    if weights is not None:
        return _bootstrap_paired_weighted(series, weights, alpha, n_resamples, rng)
    xs = [np.asarray(x, dtype=np.float64).ravel() for x in series]
    n = xs[0].size
    if any(x.size != n for x in xs):
        raise ValueError("all series must have the same number of scenarios")
    k = int(np.ceil(n * alpha - 1e-9))
    need = n - k + 1
    m = min(n, 5 * need + 100)
    prepared = []
    for x in xs:
        top_idx = np.argsort(x, kind="stable")[n - m:]  # scenarios of the M largest losses, ascending
        prepared.append((x, top_idx, x[top_idx]))
    out = np.empty((n_resamples, len(xs), 4))
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        # how often each scenario was drawn, shared by every series; float64 so that EL is a plain BLAS dot product
        times = np.bincount(idx, minlength=n).astype(np.float64)
        for j, (x, top_idx, top) in enumerate(prepared):
            el = float(times @ x) / n
            counts = times[top_idx]
            n_top = int(counts.sum())
            if n_top < need:
                out[b, j] = tail_statistics(x[idx], alpha)
                continue
            cdf = 1.0 - (n_top - np.cumsum(counts)) / n
            var = float(top[_var_index(cdf, alpha)])
            out[b, j] = (el, var, _es_sorted(top, counts / n, cdf, alpha), var - el)
    return out


#: The top scenarios kept by the weighted bootstrap hold this multiple of the tail probability ``1 - alpha``.
TAIL_WEIGHT_MULTIPLE: float = 5.0


def top_by_tail_weight(x: FloatArray, w: FloatArray, alpha: float, multiple: float = TAIL_WEIGHT_MULTIPLE) -> NDArray[np.int64]:
    """Positions of the largest losses (ascending) holding ``multiple x (1 - alpha)`` of the weight, plus 100.

    The weighted analogue of the top ``5 (S (1 - alpha) + 1) + 100`` scenarios
    of the equal-weight bootstrap: a resample's tail lies inside them unless its
    weights moved very far (checked by the callers).
    """
    n = x.size
    order = np.argsort(x, kind="stable")
    tail_weight = np.cumsum(w[order][::-1])
    m = min(n, int(np.searchsorted(tail_weight, multiple * (1.0 - alpha))) + 101)
    return order[n - m:]


def _bootstrap_paired_weighted(
    series: Sequence[ArrayLike],
    weights: Sequence[ArrayLike | None],
    alpha: float,
    n_resamples: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Paired bootstrap of ``[EL, VaR_a, ES_a, VaR_a - EL]`` for weighted series (importance sampling).

    Scenarios are i.i.d. draws from the sampling distribution, each with its
    weight. A resample draws ``S`` scenario indices with replacement (one set
    shared by every series); a scenario drawn ``t`` times carries ``t x w``,
    and the weights are renormalised within the resample. VaR and ES only need
    the top scenarios of :func:`top_by_tail_weight`; a resample whose tail
    does not fit inside them is recomputed in full.
    """
    if len(weights) != len(series):
        raise ValueError("one weight array (or None) per series")
    prepared = []
    n = None
    for x_raw, w_raw in zip(series, weights, strict=True):
        x, w = _prepare(x_raw, w_raw)
        if n is not None and x.size != n:
            raise ValueError("all series must have the same number of scenarios")
        n = x.size
        top_idx = top_by_tail_weight(x, w, alpha)
        prepared.append((x, w, w * x, top_idx, x[top_idx], w[top_idx]))
    assert n is not None
    out = np.empty((n_resamples, len(prepared), 4))
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        times = np.bincount(idx, minlength=n).astype(np.float64)
        for j, (x, w, wx, top_idx, top, wtop) in enumerate(prepared):
            total = float(times @ w)
            el = float(times @ wx) / total
            wt = times[top_idx] * wtop / total
            w_top = float(wt.sum())
            if 1.0 - w_top >= alpha - 1e-12:
                out[b, j] = tail_statistics(x[idx], alpha, w[idx])
                continue
            cdf = 1.0 - (w_top - np.cumsum(wt))
            var = float(top[_var_index(cdf, alpha)])
            out[b, j] = (el, var, _es_sorted(top, wt, cdf, alpha), var - el)
    return out


# ---------------------------------------------------------------------------
# Asymptotic intervals for weighted samples (importance sampling)
# ---------------------------------------------------------------------------


def weighted_var_interval(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None,
                          level: float = 0.95) -> tuple[float, float]:
    """Interval for VaR_alpha by inverting the weighted CDF estimator.

    ``F(VaR)`` is estimated by ``sum w 1{L <= VaR}`` with standard error
    ``s = sqrt(sum w^2 (1{L <= VaR} - alpha)^2)`` (self-normalised weights).
    The interval is ``[VaR_{alpha - z s}, VaR_{alpha + z s}]``. With equal
    weights ``s = sqrt(alpha (1 - alpha) / S)`` and this is the
    order-statistic interval of :func:`quantile_ci` (up to one rank).
    """
    _check_level(alpha)
    x, w = _prepare(losses, weights)
    xs, ws, cdf = _sorted_with_cdf(x, w)
    var = xs[_var_index(cdf, alpha)]
    below = (x <= var).astype(np.float64)
    s = float(np.sqrt(np.sum(w**2 * (below - alpha) ** 2)))
    z = float(norm.ppf(0.5 + level / 2.0))
    lo_level, hi_level = max(alpha - z * s, 1e-12), min(alpha + z * s, 1.0 - 1e-12)
    return float(xs[_var_index(cdf, lo_level)]), float(xs[_var_index(cdf, hi_level)])


def weighted_es_standard_error(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> float:
    """Asymptotic standard error of ES_alpha from a weighted sample (influence function).

    ``psi_i = VaR + (L_i - VaR)^+ / (1 - alpha) - ES`` and
    ``se = sqrt(sum w_i^2 psi_i^2)`` (Hong and Liu 2009; valid for importance
    sampling with self-normalised weights). The error in VaR does not enter at
    first order, a known property of ES.
    """
    x, w = _prepare(losses, weights)
    var, es = var_es(x, alpha, w)
    psi = var + np.maximum(x - var, 0.0) / (1.0 - alpha) - es
    return float(np.sqrt(np.sum(w**2 * psi**2)))


def tail_intervals(losses: ArrayLike, alpha: float, weights: ArrayLike | None = None,
                   level: float = 0.95) -> dict[str, float]:
    """EL, VaR, ES and EC = VaR - EL with asymptotic intervals valid for weighted samples.

    * EL: mean +/- z standard errors (delta method);
    * VaR: :func:`weighted_var_interval`;
    * ES: +/- z :func:`weighted_es_standard_error`;
    * EC: the VaR interval shifted by EL, widened by EL's error in quadrature
      (conservative: EL and VaR errors are positively correlated).
    """
    x, w = _prepare(losses, weights)
    z = float(norm.ppf(0.5 + level / 2.0))
    el = float(w @ x)
    se_el = float(np.sqrt(np.sum(w**2 * (x - el) ** 2)))
    var, es = var_es(x, alpha, w)
    v_lo, v_hi = weighted_var_interval(x, alpha, w, level)
    se_es = weighted_es_standard_error(x, alpha, w)
    ec = var - el
    return {
        "el": el, "el_low": el - z * se_el, "el_high": el + z * se_el, "el_se": se_el,
        "var": var, "var_low": v_lo, "var_high": v_hi,
        "es": es, "es_low": es - z * se_es, "es_high": es + z * se_es, "es_se": se_es,
        "ec": ec, "ec_low": ec - float(np.hypot(var - v_lo, z * se_el)), "ec_high": ec + float(np.hypot(v_hi - var, z * se_el)),
    }
