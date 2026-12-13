"""Basel IRB capital requirement for corporate exposures (Step 3).

The risk-weight function is the Vasicek one-factor model (Idea 4) evaluated
at the 99.9% worst state of the economy (Basel Framework CRE31):

* ``w   = (1 - exp(-50 PD)) / (1 - exp(-50))``
* ``rho = 0.12 w + 0.24 (1 - w)``
* ``b   = (0.11852 - 0.05478 ln PD)^2``
* ``K   = [LGD N((N^-1(PD) + sqrt(rho) N^-1(0.999)) / sqrt(1 - rho)) - PD LGD]
  x (1 + (M - 2.5) b) / (1 - 1.5 b)``
* ``RWA = 12.5 K EAD``; regulatory capital ``= 8% RWA = K EAD``.

Regulatory inputs (decisions 1.6 and 3.x in ``docs/decisions.md``):
``PD_reg = max(PD, floor)`` is used *everywhere* PD appears (w, rho, b,
N^-1(PD) and the PD x LGD term), and ``M_reg = min(max(M, 1), 5)``. Both are
parameters of :class:`IRBAssumptions`, so the same code produces the headline
figure, the case-statement reconciliation and (Step 10) stressed PDs. There
is no 1.06 scaling factor and no SME firm-size adjustment.

The primitive functions are vectorised (``float`` or ``numpy`` arrays) and
apply no floors or bounds themselves; :func:`regulatory_inputs` does that.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

from bc4 import config
from bc4.expected_loss import expected_loss
from bc4.utils import aggregate_with_total, weighted_average

FloatArray = NDArray[np.float64]

# Coefficients of the corporate risk-weight function (CRE31.5-31.7).
RHO_MIN: float = 0.12
RHO_MAX: float = 0.24
RHO_DECAY: float = 50.0
B_INTERCEPT: float = 0.11852
B_SLOPE: float = 0.05478
M_PIVOT: float = 2.5

# ---------------------------------------------------------------------------
# Assumption sets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IRBAssumptions:
    """Regulatory treatment of the inputs of the IRB formula.

    Attributes
    ----------
    pd_floor : float
        PD floor; ``PD_reg = max(PD, pd_floor)``.
    maturity_floor, maturity_cap : float or None
        Bounds on effective maturity; ``None`` = not bounded on that side.
    confidence_level : float
        Quantile of the systematic factor (99.9% in the regulation).
    label : str
        Short description for tables and figures.
    """

    pd_floor: float = config.REGULATORY_PD_FLOOR
    maturity_floor: float | None = config.MATURITY_FLOOR_YEARS
    maturity_cap: float | None = config.MATURITY_CAP_YEARS
    confidence_level: float = config.REGULATORY_CONFIDENCE_LEVEL
    label: str = "Headline: PD floor 0.05%, M bounded to [1, 5]"


#: Our headline treatment: finalised Basel III / CRR3.
HEADLINE = IRBAssumptions()

#: The case statement as written: 0.03% floor, maturity used as given.
STATEMENT = IRBAssumptions(
    pd_floor=config.STATEMENT_PD_FLOOR, maturity_floor=None, maturity_cap=None,
    label="Case statement: PD floor 0.03%, M as given",
)

#: Intermediate sets for the reconciliation waterfall.
FLOOR_ONLY = IRBAssumptions(maturity_floor=None, maturity_cap=None, label="PD floor 0.05% only")
MATURITY_ONLY = IRBAssumptions(pd_floor=config.STATEMENT_PD_FLOOR, label="Maturity bounds [1, 5] only")

# ---------------------------------------------------------------------------
# Input treatment
# ---------------------------------------------------------------------------


def _as_array(x: ArrayLike) -> FloatArray:
    return np.asarray(x, dtype=np.float64)


def floored_pd(pd_: ArrayLike, floor: float = config.REGULATORY_PD_FLOOR) -> FloatArray:
    """``max(PD, floor)``, elementwise."""
    return np.maximum(_as_array(pd_), floor)


def bounded_maturity(
    m: ArrayLike,
    floor: float | None = config.MATURITY_FLOOR_YEARS,
    cap: float | None = config.MATURITY_CAP_YEARS,
) -> FloatArray:
    """``min(max(M, floor), cap)``, elementwise; ``None`` disables a bound."""
    out = _as_array(m)
    if floor is not None:
        out = np.maximum(out, floor)
    if cap is not None:
        out = np.minimum(out, cap)
    return out


# ---------------------------------------------------------------------------
# Formula pieces (no floors applied here)
# ---------------------------------------------------------------------------


def _check_pd(pd_: FloatArray) -> None:
    if np.any((pd_ <= 0.0) | (pd_ >= 1.0)) or np.any(np.isnan(pd_)):
        raise ValueError("PD must lie strictly between 0 and 1")


def correlation_weight(pd_: ArrayLike) -> FloatArray:
    """``w = (1 - exp(-50 PD)) / (1 - exp(-50))``: 0 for safe names, -> 1 for risky ones."""
    p = _as_array(pd_)
    _check_pd(p)
    return (1.0 - np.exp(-RHO_DECAY * p)) / (1.0 - np.exp(-RHO_DECAY))


def asset_correlation(pd_: ArrayLike) -> FloatArray:
    """Regulatory asset correlation ``rho = 0.12 w + 0.24 (1 - w)``, between 12% and 24%."""
    w = correlation_weight(pd_)
    return RHO_MIN * w + RHO_MAX * (1.0 - w)


def maturity_slope(pd_: ArrayLike) -> FloatArray:
    """Maturity adjustment slope ``b = (0.11852 - 0.05478 ln PD)^2``."""
    p = _as_array(pd_)
    _check_pd(p)
    return (B_INTERCEPT - B_SLOPE * np.log(p)) ** 2


def maturity_adjustment(pd_: ArrayLike, m: ArrayLike) -> FloatArray:
    """Maturity factor ``(1 + (M - 2.5) b) / (1 - 1.5 b)``; equals ``1 / (1 - 1.5 b)`` at M = 2.5."""
    b = maturity_slope(pd_)
    return (1.0 + (_as_array(m) - M_PIVOT) * b) / (1.0 - 1.5 * b)


def conditional_pd(pd_: ArrayLike, rho: ArrayLike, y: ArrayLike) -> FloatArray:
    """Default probability given the systematic factor ``Y = y`` (Vasicek):

    ``PD(y) = N((N^-1(PD) - sqrt(rho) y) / sqrt(1 - rho))``.
    """
    p, r = _as_array(pd_), _as_array(rho)
    _check_pd(p)
    return norm.cdf((norm.ppf(p) - np.sqrt(r) * _as_array(y)) / np.sqrt(1.0 - r))


def stressed_pd(pd_: ArrayLike, rho: ArrayLike, confidence_level: float = config.REGULATORY_CONFIDENCE_LEVEL) -> FloatArray:
    """Conditional PD in the worst ``1 - confidence_level`` economy, ``y* = N^-1(1 - q)``.

    Equivalent to the regulatory term ``N((N^-1(PD) + sqrt(rho) N^-1(q)) / sqrt(1 - rho))``.
    """
    return conditional_pd(pd_, rho, norm.ppf(1.0 - confidence_level))


def capital_k(
    pd_: ArrayLike,
    lgd: ArrayLike,
    m: ArrayLike,
    confidence_level: float = config.REGULATORY_CONFIDENCE_LEVEL,
) -> FloatArray:
    """Capital requirement per euro of EAD, ``K`` (inputs taken as given, no floors).

    ``K = [LGD x PD_stressed - PD x LGD] x maturity factor``.
    """
    p, l = _as_array(pd_), _as_array(lgd)
    rho = asset_correlation(p)
    ul = l * (stressed_pd(p, rho, confidence_level) - p)
    return ul * maturity_adjustment(p, m)


# ---------------------------------------------------------------------------
# Loan level
# ---------------------------------------------------------------------------


def regulatory_inputs(loans: pd.DataFrame, assumptions: IRBAssumptions = HEADLINE) -> pd.DataFrame:
    """Regulatory PD and maturity per loan under ``assumptions``."""
    return pd.DataFrame({
        "pd_reg": floored_pd(loans["pd"], assumptions.pd_floor),
        "maturity_reg": bounded_maturity(loans["maturity"], assumptions.maturity_floor, assumptions.maturity_cap),
    }, index=loans.index)


def irb_capital(loans: pd.DataFrame, assumptions: IRBAssumptions = HEADLINE) -> pd.DataFrame:
    """Every component of the IRB calculation, per loan (same index as ``loans``).

    Columns (decimals unless stated): ``pd_reg``, ``maturity_reg`` (years),
    ``w``, ``rho``, ``b``, ``maturity_factor``, ``stressed_pd``,
    ``stress_multiplier`` (stressed PD / PD_reg), ``ul_per_eur``
    (LGD x (stressed PD - PD_reg)), ``k``, and in EUR ``rwa_eur`` and
    ``capital_eur`` (= 8% RWA = K x EAD).
    """
    reg = regulatory_inputs(loans, assumptions)
    p, m, lgd, ead = reg["pd_reg"].to_numpy(), reg["maturity_reg"].to_numpy(), loans["lgd"].to_numpy(float), loans["ead"].to_numpy(float)
    rho = asset_correlation(p)
    spd = stressed_pd(p, rho, assumptions.confidence_level)
    mf = maturity_adjustment(p, m)
    ul = lgd * (spd - p)
    k = ul * mf
    rwa = config.RWA_MULTIPLIER * k * ead
    return pd.DataFrame({
        "pd_reg": p,
        "maturity_reg": m,
        "w": correlation_weight(p),
        "rho": rho,
        "b": maturity_slope(p),
        "maturity_factor": mf,
        "stressed_pd": spd,
        "stress_multiplier": spd / p,
        "ul_per_eur": ul,
        "k": k,
        "rwa_eur": rwa,
        "capital_eur": config.MIN_CAPITAL_RATIO * rwa,
    }, index=loans.index)


def loan_capital_table(loans: pd.DataFrame, assumptions: IRBAssumptions = HEADLINE) -> pd.DataFrame:
    """Loan-level output (one row per loan, input order) for reporting and reuse in Step 9."""
    irb = irb_capital(loans, assumptions)
    return pd.DataFrame({
        "loan_id": loans["loan_id"].astype(str),
        "sector": loans["sector"].astype(str),
        "rating_grade": loans["rating_grade"],
        "ead_eur": loans["ead"],
        "pd_pct": 100.0 * loans["pd"],
        "pd_reg_pct": 100.0 * irb["pd_reg"],
        "lgd_pct": 100.0 * loans["lgd"],
        "maturity_years": loans["maturity"],
        "maturity_reg_years": irb["maturity_reg"],
        "rho_pct": 100.0 * irb["rho"],
        "b_ratio": irb["b"],
        "maturity_factor_ratio": irb["maturity_factor"],
        "stressed_pd_pct": 100.0 * irb["stressed_pd"],
        "k_pct": 100.0 * irb["k"],
        "rwa_eur": irb["rwa_eur"],
        "capital_eur": irb["capital_eur"],
        "el_eur": expected_loss(loans),
    }).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def capital_by_group(
    loans: pd.DataFrame,
    by: str = "sector",
    assumptions: IRBAssumptions = HEADLINE,
    total_label: str = "Portfolio",
) -> pd.DataFrame:
    """RWA and regulatory capital aggregated by ``by``, with a total row.

    ``k_avg_pct`` is the EAD-weighted average K (= capital / EAD) and
    ``rwa_density_pct`` = RWA / EAD (= 12.5 x K). ``capital_to_el_x`` compares
    regulatory capital with the expected loss of Step 2 (estimated PDs).
    """
    irb = irb_capital(loans, assumptions)
    work = loans.assign(_rwa=irb["rwa_eur"], _cap=irb["capital_eur"], _el=expected_loss(loans),
                        _pd_reg=irb["pd_reg"], _rho=irb["rho"])
    total_ead, total_cap = loans["ead"].sum(), irb["capital_eur"].sum()

    def _row(g: pd.DataFrame) -> dict[str, float]:
        ead, rwa, cap, el = g["ead"].sum(), g["_rwa"].sum(), g["_cap"].sum(), g["_el"].sum()
        return {
            "n_loans": len(g),
            "ead_eur": ead,
            "ead_share_pct": 100.0 * ead / total_ead,
            "pd_ead_weighted_pct": 100.0 * weighted_average(g["pd"], g["ead"]),
            "pd_reg_ead_weighted_pct": 100.0 * weighted_average(g["_pd_reg"], g["ead"]),
            "rho_ead_weighted_pct": 100.0 * weighted_average(g["_rho"], g["ead"]),
            "rwa_eur": rwa,
            "rwa_density_pct": 100.0 * rwa / ead,
            "capital_eur": cap,
            "k_avg_pct": 100.0 * cap / ead,
            "capital_share_pct": 100.0 * cap / total_cap,
            "capital_to_ead_share_ratio": (cap / total_cap) / (ead / total_ead),
            "el_eur": el,
            "capital_to_el_x": cap / el,
        }

    out = aggregate_with_total(work, by, _row, total_label)
    out["n_loans"] = out["n_loans"].astype("int64")
    return out


def total_capital(loans: pd.DataFrame, assumptions: IRBAssumptions = HEADLINE) -> float:
    """Total regulatory capital (EUR) under ``assumptions``."""
    return float(irb_capital(loans, assumptions)["capital_eur"].sum())


def reconciliation(loans: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Capital under the statement's assumptions vs our headline, and the bridge.

    Returns
    -------
    scenarios : pandas.DataFrame
        One row per assumption set (statement, floor only, maturity only,
        headline): RWA, RWA density, capital, difference vs statement.
    waterfall : pandas.DataFrame
        Statement capital -> + PD floor effect -> + maturity effect ->
        + interaction -> headline capital (EUR). The two effects are measured
        one at a time from the statement baseline; the interaction (loans hit
        by both) closes the bridge exactly.
    """
    total_ead = loans["ead"].sum()
    sets = {"a": STATEMENT, "b": FLOOR_ONLY, "c": MATURITY_ONLY, "d": HEADLINE}
    caps = {k: total_capital(loans, a) for k, a in sets.items()}
    floor_hit = loans["pd"] < config.REGULATORY_PD_FLOOR
    mat_hit = (loans["maturity"] > config.MATURITY_CAP_YEARS) | (loans["maturity"] < config.MATURITY_FLOOR_YEARS)
    affected = {"a": pd.Series(False, index=loans.index), "b": floor_hit, "c": mat_hit, "d": floor_hit | mat_hit}
    scenarios = pd.DataFrame([{
        "scenario": f"({k}) {a.label}",
        "pd_floor_pct": 100.0 * a.pd_floor,
        "maturity_bounds": "none" if a.maturity_cap is None else f"[{a.maturity_floor:g}, {a.maturity_cap:g}]",
        "loans_affected": int(affected[k].sum()),
        "ead_affected_eur": float(loans.loc[affected[k], "ead"].sum()),
        "rwa_eur": config.RWA_MULTIPLIER * caps[k],
        "rwa_density_pct": 100.0 * config.RWA_MULTIPLIER * caps[k] / total_ead,
        "capital_eur": caps[k],
        "change_vs_statement_eur": caps[k] - caps["a"],
        "change_vs_statement_pct": 100.0 * (caps[k] / caps["a"] - 1.0),
    } for k, a in sets.items()])
    floor_eff, mat_eff = caps["b"] - caps["a"], caps["c"] - caps["a"]
    inter = caps["d"] - caps["a"] - floor_eff - mat_eff
    waterfall = pd.DataFrame([
        {"step": "Capital, case-statement assumptions (a)", "amount_eur": caps["a"], "cumulative_eur": caps["a"]},
        {"step": "+ PD floor 0.03% -> 0.05% (b - a)", "amount_eur": floor_eff, "cumulative_eur": caps["a"] + floor_eff},
        {"step": "+ Maturity bounded to [1, 5] years (c - a)", "amount_eur": mat_eff,
         "cumulative_eur": caps["a"] + floor_eff + mat_eff},
        {"step": "+ Interaction (loans hit by both)", "amount_eur": inter, "cumulative_eur": caps["d"]},
        {"step": "Capital, headline assumptions (d)", "amount_eur": caps["d"], "cumulative_eur": caps["d"]},
    ])
    return scenarios, waterfall


# ---------------------------------------------------------------------------
# Anatomy of K
# ---------------------------------------------------------------------------


def k_anatomy(
    cases: pd.DataFrame,
    assumptions: IRBAssumptions = HEADLINE,
) -> pd.DataFrame:
    """Step-by-step IRB calculation for a few illustrative loans.

    Parameters
    ----------
    cases : pandas.DataFrame
        Columns ``case``, ``pd``, ``lgd``, ``maturity``, ``ead``.

    Returns
    -------
    pandas.DataFrame
        One row per case: PD -> PD_reg -> rho -> stressed PD (and multiplier)
        -> worst-case loss and EL per euro -> unexpected loss per euro ->
        maturity factor -> K -> RWA density -> capital (EUR).
    """
    irb = irb_capital(cases.assign(loan_id=cases["case"]), assumptions)
    lgd = cases["lgd"].to_numpy(float)
    return pd.DataFrame({
        "case": cases["case"].to_numpy(),
        "pd_pct": 100.0 * cases["pd"].to_numpy(float),
        "pd_reg_pct": 100.0 * irb["pd_reg"].to_numpy(),
        "lgd_pct": 100.0 * lgd,
        "maturity_reg_years": irb["maturity_reg"].to_numpy(),
        "rho_pct": 100.0 * irb["rho"].to_numpy(),
        "stressed_pd_pct": 100.0 * irb["stressed_pd"].to_numpy(),
        "stress_multiplier_x": irb["stress_multiplier"].to_numpy(),
        "worst_case_loss_pct": 100.0 * lgd * irb["stressed_pd"].to_numpy(),
        "el_reg_pct": 100.0 * lgd * irb["pd_reg"].to_numpy(),
        "ul_pct": 100.0 * irb["ul_per_eur"].to_numpy(),
        "b_ratio": irb["b"].to_numpy(),
        "maturity_factor_x": irb["maturity_factor"].to_numpy(),
        "k_pct": 100.0 * irb["k"].to_numpy(),
        "rwa_density_pct": 100.0 * config.RWA_MULTIPLIER * irb["k"].to_numpy(),
        "ead_eur": cases["ead"].to_numpy(float),
        "capital_eur": irb["capital_eur"].to_numpy(),
    })
