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
                           rng: np.random.Generator) -> dict[tuple[int, float], TailBootstrap]:
    """Paired bootstrap of the tail weights of several loss series at several levels.

    Every resample draws one set of scenario indices, shared by all series and
    levels, so the resulting intervals are paired (as in
    :func:`bc4.risk_measures.bootstrap_tail_statistics_paired`, whose VaR, ES and
    EL it reproduces exactly). Only the top ``M = 5 (S (1 - alpha) + 1) + 100``
    scenarios of each series are needed: a resample's tail always lies among
    them (checked). Equal weights only.

    Returns
    -------
    dict
        ``(series position, alpha) -> TailBootstrap``.
    """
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
