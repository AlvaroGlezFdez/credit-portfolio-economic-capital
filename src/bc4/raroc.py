"""Risk-adjusted return on capital (RAROC), hurdle pricing and the Step 9 action rule.

``RAROC = net income / capital``, with the net income of
:func:`bc4.economics.net_income` (spread income - EL - operating cost, per
year, before capital) and any capital measure (economic or regulatory).

The spread that brings RAROC exactly to the hurdle h is

``spread* = (EL + c * EAD + h * Capital) / EAD``

(c = operating cost rate), so the repricing needed is
``spread* - current spread = (h * Capital - net income) / EAD``.

All amounts in EUR; spreads in basis points; rates as decimals unless the
name ends in ``_pct``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

from bc4 import config
from bc4.economics import BPS_PER_UNIT

GROW: Final[str] = "Grow"
HOLD: Final[str] = "Hold"
REPRICE: Final[str] = "Reprice"
REPRICE_AND_REDUCE: Final[str] = "Reprice and reduce limits"
ACTIONS: Final[tuple[str, ...]] = (GROW, HOLD, REPRICE, REPRICE_AND_REDUCE)

#: Largest repricing (bps) that still counts as a small gap ("Hold").
HOLD_MAX_REPRICING_BPS: Final[float] = 15.0


def raroc(net_income: ArrayLike, capital: ArrayLike) -> np.ndarray:
    """``net income / capital`` (decimal). Capital must be positive."""
    ni, cap = np.asarray(net_income, dtype=np.float64), np.asarray(capital, dtype=np.float64)
    if np.any(cap <= 0):
        raise ValueError("capital must be positive")
    return ni / cap


def required_spread_bps(
    ead: ArrayLike,
    el: ArrayLike,
    capital: ArrayLike,
    hurdle: float = config.POLICY.hurdle_rate,
    operating_cost_rate: float = config.POLICY.operating_cost_rate,
) -> np.ndarray:
    """Average spread (bps) at which RAROC equals ``hurdle``: ``(EL + c EAD + h Capital) / EAD``."""
    ead_, el_, cap_ = (np.asarray(a, dtype=np.float64) for a in (ead, el, capital))
    if np.any(ead_ <= 0):
        raise ValueError("EAD must be positive")
    return BPS_PER_UNIT * (el_ + operating_cost_rate * ead_ + hurdle * cap_) / ead_


def repricing_bps(
    ead: ArrayLike, net_income: ArrayLike, capital: ArrayLike, hurdle: float = config.POLICY.hurdle_rate
) -> np.ndarray:
    """Change in average spread (bps) that brings RAROC to ``hurdle``: ``(h Capital - NI) / EAD``.

    Negative values are the room to cut the spread and still meet the hurdle.
    """
    ead_, ni_, cap_ = (np.asarray(a, dtype=np.float64) for a in (ead, net_income, capital))
    return BPS_PER_UNIT * (hurdle * cap_ - ni_) / ead_


def income_gap(net_income: ArrayLike, capital: ArrayLike, hurdle: float = config.POLICY.hurdle_rate) -> np.ndarray:
    """Extra net income (EUR) needed to reach the hurdle; zero when it is already met."""
    ni_, cap_ = np.asarray(net_income, dtype=np.float64), np.asarray(capital, dtype=np.float64)
    return np.maximum(hurdle * cap_ - ni_, 0.0)


def action(
    raroc_reg: float,
    raroc_econ: float,
    repricing_reg_bps: float,
    hurdle: float = config.POLICY.hurdle_rate,
    hold_max_bps: float = HOLD_MAX_REPRICING_BPS,
) -> str:
    """Step 9 action for one business line (decision 9.4 in ``docs/decisions.md``).

    Regulatory capital is binding, so it drives the action; economic capital
    qualifies it. The rules are checked in this order:

    1. RAROC on economic capital below the hurdle -> "Reprice and reduce limits"
       (the line destroys value even on the bank's own risk measure);
    2. RAROC on regulatory capital at or above the hurdle -> "Grow";
    3. repricing to the regulatory hurdle of at most ``hold_max_bps`` -> "Hold";
    4. otherwise -> "Reprice" (to the regulatory-hurdle spread).
    """
    if not all(np.isfinite([raroc_reg, raroc_econ, repricing_reg_bps])):
        raise ValueError("RAROC and repricing must be finite")
    if raroc_econ < hurdle:
        return REPRICE_AND_REDUCE
    if raroc_reg >= hurdle:
        return GROW
    if repricing_reg_bps <= hold_max_bps:
        return HOLD
    return REPRICE


def actions(
    raroc_reg: Sequence[float] | np.ndarray,
    raroc_econ: Sequence[float] | np.ndarray,
    repricing_reg_bps: Sequence[float] | np.ndarray,
    hurdle: float = config.POLICY.hurdle_rate,
    hold_max_bps: float = HOLD_MAX_REPRICING_BPS,
) -> list[str]:
    """:func:`action` applied element-wise."""
    return [action(r, e, p, hurdle, hold_max_bps) for r, e, p in zip(raroc_reg, raroc_econ, repricing_reg_bps, strict=True)]


def target_spread_bps(act: str, current_bps: float, required_reg_bps: float, required_econ_bps: float) -> float:
    """Spread the action points to: current for Grow / Hold, the regulatory-hurdle spread for Reprice,
    and the higher of the two hurdle spreads for "Reprice and reduce limits"."""
    if act in (GROW, HOLD):
        return current_bps
    if act == REPRICE:
        return required_reg_bps
    if act == REPRICE_AND_REDUCE:
        return max(required_reg_bps, required_econ_bps)
    raise ValueError(f"unknown action {act!r}")


def exit_to_hurdle(net_income: ArrayLike, capital: ArrayLike, ead: ArrayLike,
                   hurdle: float = config.POLICY.hurdle_rate) -> dict[str, float | int]:
    """Exit loans, lowest RAROC first, until the rest of the group reaches ``hurdle``.

    The capital must be additive across loans (true of regulatory capital,
    which is portfolio-invariant; not of an allocated economic capital, which
    would be re-allocated after an exit).

    Returns
    -------
    dict
        ``n_loans_exited``, ``ead_exited_eur``, ``net_income_forgone_eur``,
        ``capital_freed_eur``, and ``raroc_after`` (decimal) of the loans kept.
        Nothing is exited when the group already meets the hurdle.
    """
    ni, cap, e = (np.asarray(a, dtype=np.float64) for a in (net_income, capital, ead))
    if not (ni.shape == cap.shape == e.shape) or ni.ndim != 1:
        raise ValueError("net_income, capital and ead must be 1-D arrays of the same length")
    order = np.argsort(raroc(ni, cap), kind="stable")
    keep_ni = ni.sum() - np.concatenate([[0.0], np.cumsum(ni[order])])
    keep_cap = cap.sum() - np.concatenate([[0.0], np.cumsum(cap[order])])
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = (keep_cap > 0) & (keep_ni >= hurdle * keep_cap)
    if not ok.any():
        raise ValueError("no subset of the loans (lowest RAROC first) reaches the hurdle")
    k = int(np.argmax(ok))
    gone = order[:k]
    return {
        "n_loans_exited": k,
        "ead_exited_eur": float(e[gone].sum()),
        "net_income_forgone_eur": float(ni[gone].sum()),
        "capital_freed_eur": float(cap[gone].sum()),
        "raroc_after": float(keep_ni[k] / keep_cap[k]),
    }


def raroc_frame(ead: pd.Series, net_income: pd.Series, el: pd.Series, capital: pd.Series, prefix: str,
                hurdle: float = config.POLICY.hurdle_rate) -> pd.DataFrame:
    """RAROC, hurdle spread and repricing on one capital measure, as ``<prefix>_*`` columns."""
    return pd.DataFrame({
        f"raroc_{prefix}_pct": 100.0 * raroc(net_income, capital),
        f"required_spread_{prefix}_bps": required_spread_bps(ead, el, capital, hurdle),
        f"repricing_{prefix}_bps": repricing_bps(ead, net_income, capital, hurdle),
    }, index=ead.index)
