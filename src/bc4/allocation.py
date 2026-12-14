"""Capital allocation by expected-shortfall (Euler) contributions.

The tail of a simulated loss distribution is described by **tail weights**
``q``: one per scenario, summing to one, such that

* ``ES_alpha = sum_i q_i L_i``;
* the ES (Euler) contribution of a component ``c`` (a sector, a grade, a loan)
  is ``ES_c = sum_i q_i L_{c,i}`` = E[L_c | the worst 1 - alpha of probability];
* the contributions of a partition of the portfolio sum to ES.

With equal weights and ``S (1 - alpha)`` an integer (1,000,000 years, 99.9%),
``q`` is ``1 / 1,000`` on the 1,000 worst years and zero elsewhere. In general
the probability atom at VaR is split exactly as in
:func:`bc4.risk_measures.weighted_es`. Scenario weights (importance sampling,
Step 11) are supported.

From the contributions, three sector capitals are reported (Step 8):

* **statement version**: ``share_c x (ES - EL)``, with ``share_c = ES_c / ES``;
* **headline version**: ``share_c x (VaR - EL)``, which sums to the headline EC;
* **Euler ES version**: ``ES_c - EL_c``, which sums to ``ES - EL``.

All three use the same tail; the first two use the same shares.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from bc4 import risk_measures as rm

FloatArray = NDArray[np.float64]


def tail_weights(total: ArrayLike, alpha: float, weights: ArrayLike | None = None) -> tuple[FloatArray, float]:
    """Tail weights ``q`` (summing to one) and VaR_alpha of the total loss.

    ``q_i = w_i / (1 - alpha)`` for scenarios above VaR; the probability
    ``F(VaR) - alpha`` of the atom at VaR is shared by the scenarios at VaR in
    proportion to their weights. Hence ``q @ total`` equals
    :func:`bc4.risk_measures.weighted_es`.
    """
    rm._check_level(alpha)
    x, w = rm._prepare(total, weights)
    order = np.argsort(x, kind="stable")
    xs, ws = x[order], w[order]
    cdf = np.arange(1, xs.size + 1, dtype=np.float64) / xs.size if rm.is_uniform(ws) else np.cumsum(ws)
    q_sorted = _tail_weights_sorted(xs, ws, cdf, alpha)
    q = np.empty_like(q_sorted)
    q[order] = q_sorted
    return q, float(xs[rm._var_index(cdf, alpha)])


def _tail_weights_sorted(xs: FloatArray, ws: FloatArray, cdf: FloatArray, alpha: float) -> FloatArray:
    """Tail weights of a sorted sample with probabilities ``ws`` and CDF ``cdf``."""
    var = xs[rm._var_index(cdf, alpha)]
    first = int(np.searchsorted(xs, var, side="left"))
    last = int(np.searchsorted(xs, var, side="right")) - 1  # the atom at VaR is xs[first:last + 1]
    q = np.zeros_like(ws)
    q[last + 1:] = ws[last + 1:] / (1.0 - alpha)
    at_var = max(float(cdf[last]) - alpha, 0.0)
    atom = float(ws[first:last + 1].sum())
    if at_var > 0 and atom > 0:
        q[first:last + 1] = ws[first:last + 1] / atom * at_var / (1.0 - alpha)
    return q


def euler_contributions(total: ArrayLike, components: ArrayLike, alpha: float,
                        weights: ArrayLike | None = None) -> FloatArray:
    """ES contributions ``E[L_c | tail]`` of each column of ``components`` (shape ``(S, k)``)."""
    q, _ = tail_weights(total, alpha, weights)
    comp = np.asarray(components, dtype=np.float64)
    if comp.ndim != 2 or comp.shape[0] != q.size:
        raise ValueError("components must have shape (n_scenarios, n_components)")
    return q @ comp


def allocation_table(total: ArrayLike, components: ArrayLike, names: Sequence[str], alpha: float,
                     weights: ArrayLike | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    """Allocate the tail of ``total`` to the columns of ``components`` (a partition of the total).

    Returns
    -------
    (table, totals)
        ``table`` has one row per component: ``el_eur``, ``es_contribution_eur``,
        ``tail_share_pct``, ``euler_es_ec_eur`` (= ES_c - EL_c),
        ``statement_ec_eur`` (= share x (ES - EL)) and ``headline_ec_eur``
        (= share x (VaR - EL)). ``totals`` holds ``el``, ``var``, ``es``,
        ``es_minus_el`` and ``var_minus_el`` of the total loss.
    """
    x, w = rm._prepare(total, weights)
    comp = np.asarray(components, dtype=np.float64)
    if comp.ndim != 2 or comp.shape[0] != x.size or comp.shape[1] != len(names):
        raise ValueError("components must have shape (n_scenarios, len(names))")
    q, var = tail_weights(x, alpha, w)
    es = float(q @ x)
    el = float(w @ x)
    es_c = q @ comp
    el_c = w @ comp
    share = es_c / es
    table = pd.DataFrame({
        "component": list(names), "el_eur": el_c, "es_contribution_eur": es_c, "tail_share_pct": 100.0 * share,
        "euler_es_ec_eur": es_c - el_c, "statement_ec_eur": share * (es - el), "headline_ec_eur": share * (var - el),
    })
    totals = {"el": el, "var": var, "es": es, "es_minus_el": es - el, "var_minus_el": var - el}
    return table, totals


# ---------------------------------------------------------------------------
# Bootstrap of the tail weights (equal weights)
# ---------------------------------------------------------------------------


@dataclass
class TailBootstrap:
    """Bootstrap resamples of the tail of one loss series, restricted to its top-M scenarios.

    Attributes
    ----------
    top_idx : numpy.ndarray
        The ``M`` scenarios with the largest losses (ascending). Every resample's
        tail lies inside them (checked).
    q : numpy.ndarray
        Tail weights per resample on ``top_idx``, shape ``(B, M)``; each row sums to one.
    var, es, el : numpy.ndarray
        VaR, ES and EL of each resample, shape ``(B,)``.
    """

    top_idx: NDArray[np.int64]
    q: FloatArray
    var: FloatArray
    es: FloatArray
    el: FloatArray

    def contributions(self, components_top: ArrayLike) -> FloatArray:
        """ES contributions per resample, ``(B, k)``, of components given on ``top_idx`` (shape ``(M, k)``)."""
        return self.q @ np.asarray(components_top, dtype=np.float64)

    def shares(self, components_top: ArrayLike) -> FloatArray:
        """Tail shares per resample, ``(B, k)``, of a partition of the total given on ``top_idx``."""
        return self.contributions(components_top) / self.es[:, None]


def bootstrap_tail_weights(series: Sequence[ArrayLike], alphas: Sequence[float], n_resamples: int,
                           rng: np.random.Generator,
                           weights: Sequence[ArrayLike | None] | None = None) -> dict[tuple[int, float], TailBootstrap]:
    """Paired bootstrap of the tail weights of several loss series at several levels.

    Every resample draws one set of scenario indices, shared by all series and
    levels, so the resulting intervals are paired (as in
    :func:`bc4.risk_measures.bootstrap_tail_statistics_paired`, whose VaR, ES and
    EL it reproduces exactly). Only the top ``M = 5 (S (1 - alpha) + 1) + 100``
    scenarios of each series are needed: a resample's tail always lies among
    them (checked). Equal weights only.

    ``weights`` (one array, or ``None``, per series) switches to the weighted
    version for importance-sampling runs (:func:`_bootstrap_tail_weights_weighted`).

    Returns
    -------
    dict
        ``(series position, alpha) -> TailBootstrap``.
    """
    if weights is not None:
        return _bootstrap_tail_weights_weighted(series, weights, alphas, n_resamples, rng)
    xs = [np.asarray(x, dtype=np.float64).ravel() for x in series]
    n = xs[0].size
    if any(x.size != n for x in xs):
        raise ValueError("all series must have the same number of scenarios")
    prepared = {}
    for i, x in enumerate(xs):
        order = np.argsort(x, kind="stable")
        for a in alphas:
            rm._check_level(a)
            need = n - int(np.ceil(n * a - 1e-9)) + 1
            m = min(n, 5 * need + 100)
            top_idx = order[n - m:]
            prepared[(i, a)] = (top_idx, x[top_idx], need)
    out = {key: TailBootstrap(top_idx=t, q=np.empty((n_resamples, t.size)), var=np.empty(n_resamples),
                              es=np.empty(n_resamples), el=np.empty(n_resamples))
           for key, (t, _, _) in prepared.items()}
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        times = np.bincount(idx, minlength=n).astype(np.float64)
        el = [float(times @ x) / n for x in xs]
        for (i, a), (top_idx, top, need) in prepared.items():
            counts = times[top_idx]
            n_top = counts.sum()
            if n_top < need:
                raise RuntimeError("resample tail outside the top-M scenarios; increase M")
            cdf = 1.0 - (n_top - np.cumsum(counts)) / n
            q = _tail_weights_sorted(top, counts / n, cdf, a)
            res = out[(i, a)]
            res.q[b] = q
            res.var[b] = top[rm._var_index(cdf, a)]
            res.es[b] = q @ top
            res.el[b] = el[i]
    return out


def _bootstrap_tail_weights_weighted(series: Sequence[ArrayLike], weights: Sequence[ArrayLike | None],
                                     alphas: Sequence[float], n_resamples: int,
                                     rng: np.random.Generator) -> dict[tuple[int, float], TailBootstrap]:
    """Paired bootstrap of the tail weights of weighted series (see :func:`bc4.risk_measures._bootstrap_paired_weighted`).

    A scenario drawn ``t`` times carries ``t x w``; weights are renormalised
    within each resample. The tail of every resample must lie inside the top
    scenarios of :func:`bc4.risk_measures.top_by_tail_weight` (checked).
    """
    if len(weights) != len(series):
        raise ValueError("one weight array (or None) per series")
    data = [rm._prepare(x, w) for x, w in zip(series, weights, strict=True)]
    weighted_losses = [w * x for x, w in data]
    n = data[0][0].size
    if any(x.size != n for x, _ in data):
        raise ValueError("all series must have the same number of scenarios")
    prepared = {}
    for i, (x, w) in enumerate(data):
        for a in alphas:
            rm._check_level(a)
            top_idx = rm.top_by_tail_weight(x, w, a)
            prepared[(i, a)] = (top_idx, x[top_idx], w[top_idx])
    out = {key: TailBootstrap(top_idx=t, q=np.empty((n_resamples, t.size)), var=np.empty(n_resamples),
                              es=np.empty(n_resamples), el=np.empty(n_resamples))
           for key, (t, _, _) in prepared.items()}
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        times = np.bincount(idx, minlength=n).astype(np.float64)
        totals = [float(times @ w) for _, w in data]
        el = [float(times @ wx) / t for wx, t in zip(weighted_losses, totals, strict=True)]
        for (i, a), (top_idx, top, wtop) in prepared.items():
            wt = times[top_idx] * wtop / totals[i]
            w_top = float(wt.sum())
            if 1.0 - w_top >= a - 1e-12:
                raise RuntimeError("resample tail outside the top scenarios; increase the tail-weight multiple")
            cdf = 1.0 - (w_top - np.cumsum(wt))
            q = _tail_weights_sorted(top, wt, cdf, a)
            res = out[(i, a)]
            res.q[b] = q
            res.var[b] = top[rm._var_index(cdf, a)]
            res.es[b] = q @ top
            res.el[b] = el[i]
    return out


# ---------------------------------------------------------------------------
# One-pass weighted bootstrap of tail statistics and contributions (importance sampling)
# ---------------------------------------------------------------------------


@dataclass
class WeightedTailDraws:
    """Bootstrap draws of a set of weighted loss series.

    Attributes
    ----------
    stats : dict
        ``alpha -> array (B, n_series, 4)`` of ``[EL, VaR_a, ES_a, VaR_a - EL]``.
    contributions : dict
        ``series position -> array (B, k)``: ES contributions ``E[L_c | tail]``
        of that series' components at the first level of ``alphas``.
    es : dict
        ``series position -> array (B,)``: the matching ES (to turn contributions into shares).
    """

    stats: dict[float, FloatArray]
    contributions: dict[int, FloatArray]
    es: dict[int, FloatArray]


def bootstrap_weighted_tails(series: Sequence[ArrayLike], weights: Sequence[ArrayLike | None], alphas: Sequence[float],
                             n_resamples: int, rng: np.random.Generator,
                             components: dict[int, ArrayLike] | None = None) -> WeightedTailDraws:
    """Paired bootstrap of tail statistics at several levels, and of Euler contributions, in one pass.

    Built for importance-sampling runs, whose tail is spread over hundreds of
    thousands of scenarios with small weights: nothing of size ``(B, M)`` is
    stored. Each resample draws ``S`` indices with replacement (shared by every
    series); a scenario drawn ``t`` times carries ``t x w``, renormalised
    within the resample. Per series, the top scenarios of
    :func:`bc4.risk_measures.top_by_tail_weight` at the lowest level are sorted
    once; every level and the contributions use the same resampled CDF.
    Contributions (``components[i]``, shape ``(S, k)``, a partition of series
    ``i``) are computed at ``alphas[0]``. Equal weights are allowed (``None``).

    Raises
    ------
    RuntimeError
        If a resample's tail falls outside the kept top scenarios (practically impossible).
    """
    if len(weights) != len(series):
        raise ValueError("one weight array (or None) per series")
    if not alphas:
        raise ValueError("at least one level")
    for a in alphas:
        rm._check_level(a)
    a_low = min(alphas)
    comps = dict(components or {})
    prepared = []
    n = None
    for i, (x_raw, w_raw) in enumerate(zip(series, weights, strict=True)):
        x, w = rm._prepare(x_raw, w_raw)
        if n is not None and x.size != n:
            raise ValueError("all series must have the same number of scenarios")
        n = x.size
        top_idx = rm.top_by_tail_weight(x, w, a_low)
        comp_top = None
        if i in comps:
            c = np.asarray(comps[i], dtype=np.float64)
            if c.ndim != 2 or c.shape[0] != n:
                raise ValueError("components must have shape (n_scenarios, k)")
            comp_top = c[top_idx]
        prepared.append((w, w * x, top_idx, x[top_idx], w[top_idx], comp_top))
    assert n is not None
    stats = {a: np.empty((n_resamples, len(prepared), 4)) for a in alphas}
    contrib = {i: np.empty((n_resamples, p[5].shape[1])) for i, p in enumerate(prepared) if p[5] is not None}
    es_out = {i: np.empty(n_resamples) for i in contrib}
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        times = np.bincount(idx, minlength=n).astype(np.float64)
        for i, (w, wx, top_idx, top, wtop, comp_top) in enumerate(prepared):
            total = float(times @ w)
            el = float(times @ wx) / total
            wt = times[top_idx] * wtop / total
            w_top = float(wt.sum())
            if 1.0 - w_top >= a_low - 1e-12:
                raise RuntimeError("resample tail outside the top scenarios; increase the tail-weight multiple")
            cdf = 1.0 - (w_top - np.cumsum(wt))
            for a in alphas:
                var = float(top[rm._var_index(cdf, a)])
                stats[a][b, i] = (el, var, rm._es_sorted(top, wt, cdf, a), var - el)
            if comp_top is not None:
                q = _tail_weights_sorted(top, wt, cdf, alphas[0])
                contrib[i][b] = q @ comp_top
                es_out[i][b] = float(q @ top)
    return WeightedTailDraws(stats=stats, contributions=contrib, es=es_out)
