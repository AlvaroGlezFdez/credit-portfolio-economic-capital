"""Step 8 - Concentration and who uses the cushion (Euler allocation of capital).

(a) Concentration: Herfindahl index and effective number, by borrower and
by sector (Step 1's functions, reported again here).
(b) Capital by sector: in the base model (Step 6, six correlated sectors), keep
the years in the worst 0.1% of total loss. Each sector's share of the loss in
those years is its share of the cushion (Euler / expected-shortfall
allocation). Two sector capitals use those shares:
the statement's ``share x (ES - EL)``, and the headline ``share x (VaR - EL)``,
which sums to the economic capital of Step 6 and is the one Step 9 uses.
(c) Shares of EAD, EL and EC by sector, by rating grade and by loan.

Called by ``pipeline.py`` and ``notebooks/08_allocation.ipynb``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from bc4 import allocation as al
from bc4 import basel as bs
from bc4 import config, plotting
from bc4 import portfolio as pf
from bc4 import risk_measures as rm
from bc4.data import PortfolioData, load_data
from bc4.reporting import metric_table, save_table
from bc4.simulation import GaussianCopula, SimulationPortfolio, SimulationResult, replay_defaults
from bc4.steps import step05_monte_carlo as s5
from bc4.steps import step06_sectors as s6
from bc4.utils import rng_stream

LOG = logging.getLogger(__name__)

STEP: str = "step08"
EUR_PRECISION_TABLES: frozenset[str] = frozenset()

ALPHA: float = s5.ALPHA  # 99.9%: the worst 0.1% of years
ROBUST_ALPHA: float = 0.995  # robustness check: the worst 0.5% of years
BOOTSTRAP_KEY: tuple[int, ...] = (8, 1)
N_BOOTSTRAP: int = s5.N_BOOTSTRAP
REPLAY_CACHE_FILE: str = "step08_tail_defaults.npz"
SECTOR_CAPITAL_TABLE: str = f"{STEP}_sector_capital"

MODELS: dict[str, str] = {"six_sectors": "Six sectors (Step 6, base)", "one_factor": "One factor (Step 5)"}
_M = config.EUR_PER_MILLION


@dataclass
class TailData:
    """Simulations, the bootstrap of their tails, and the loan defaults of the base model's top scenarios."""

    sims: dict[str, SimulationResult]
    boot: dict[tuple[str, float], al.TailBootstrap]
    top_defaults: np.ndarray  # (M, n_loans) default indicators on boot[("six_sectors", ALPHA)].top_idx
    from_cache: dict[str, bool] = field(default_factory=dict)


@dataclass
class Step08Results:
    """All Step 8 outputs."""

    data: PortfolioData
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: dict[str, Figure] = field(default_factory=dict)
    tail: TailData | None = None


# ---------------------------------------------------------------------------
# Simulations, bootstrap and the replay of the tail scenarios
# ---------------------------------------------------------------------------


def _replay_key(sim: SimulationResult, scenarios: np.ndarray) -> str:
    h = hashlib.sha256(str(sim.meta["key"]).encode())
    h.update(np.ascontiguousarray(scenarios, dtype=np.int64).tobytes())
    return h.hexdigest()


def tail_loan_defaults(data: PortfolioData, sim: SimulationResult, scenarios: np.ndarray, write_cache: bool = True,
                       force: bool = False) -> tuple[np.ndarray, bool]:
    """Loan default indicators of the six-sector run in ``scenarios`` (re-generated from the seed, cached).

    The replayed total losses must equal the cached simulation's exactly, or
    the function raises: the indicators are then provably those of that run.
    """
    path = config.CACHE_DIR / REPLAY_CACHE_FILE
    key = _replay_key(sim, scenarios)
    n_loans = len(data.loans)
    if not force and path.is_file():
        with np.load(path, allow_pickle=False) as z:
            if str(z["key"]) == key:
                return np.unpackbits(z["defaults"], axis=1, count=n_loans).astype(bool), True
    book = s5.actual_portfolio(data.loans)
    meta = sim.meta
    defaults, total = replay_defaults(book, s6.sector_factor_model(book, data.correlations), GaussianCopula(),
                                      int(meta["n_scenarios"]), tuple(meta["spawn_key"]), scenarios,
                                      int(meta["block_size"]), int(meta["seed"]))
    if not np.array_equal(total, sim.total_loss[scenarios]):
        raise RuntimeError("replayed tail scenarios do not reproduce the cached simulation")
    if write_cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, defaults=np.packbits(defaults, axis=1), key=np.array(key),
                 meta_json=np.array(json.dumps({"scenarios": int(scenarios.size), "simulation_key": meta["key"]})))
    return defaults, False


def prepare(data: PortfolioData, force: bool = False, write_cache: bool = True,
            n_scenarios: int = s5.N_SCENARIOS, n_resamples: int = N_BOOTSTRAP) -> TailData:
    """Load Steps 5-6 simulations, bootstrap their tails, and replay the base model's top scenarios."""
    sims, cached = s6.run_simulations(data, force=force, write_cache=write_cache, n_scenarios=n_scenarios)
    order = ("six_sectors", "one_factor")
    raw = al.bootstrap_tail_weights([sims[m].total_loss for m in order], (ALPHA, ROBUST_ALPHA), n_resamples,
                                    rng_stream(*BOOTSTRAP_KEY))
    boot = {(order[i], a): v for (i, a), v in raw.items()}
    top = boot[("six_sectors", ALPHA)].top_idx
    defaults, hit = tail_loan_defaults(data, sims["six_sectors"], top, write_cache=write_cache, force=force)
    LOG.info("Step 8 tail loan defaults (%d scenarios): %s", top.size, "reused cache" if hit else "replayed")
    return TailData(sims=sims, boot=boot, top_defaults=defaults, from_cache={**cached, "tail_defaults": hit})


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------


def _ci(draws: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)


def _sector_frame(book: SimulationPortfolio) -> pd.DataFrame:
    names = list(book.sector_names)
    ead = np.bincount(book.sector, weights=book.ead, minlength=len(names))
    return pd.DataFrame({"sector": names, "n_loans": np.bincount(book.sector, minlength=len(names)), "ead_eur": ead,
                         "ead_share_pct": 100.0 * ead / ead.sum()})


def sector_allocation(tail: TailData, book: SimulationPortfolio, model: str, alpha: float) -> tuple[pd.DataFrame, dict]:
    """Sector shares of EAD, EL and EC, and the three sector capitals, with bootstrap 95% intervals."""
    sim = tail.sims[model]
    table, totals = al.allocation_table(sim.total_loss, sim.sector_loss, book.sector_names, alpha, sim.weights)
    tb = tail.boot[(model, alpha)]
    comp_top = sim.sector_loss[tb.top_idx]
    shares = 100.0 * tb.shares(comp_top)
    headline = shares / 100.0 * (tb.var - tb.el)[:, None]
    share_lo, share_hi = _ci(shares)
    head_lo, head_hi = _ci(headline)
    out = _sector_frame(book).assign(
        el_eur=table["el_eur"].to_numpy(),
        el_share_pct=100.0 * table["el_eur"].to_numpy() / totals["el"],
        es_contribution_eur=table["es_contribution_eur"].to_numpy(),
        ec_share_pct=table["tail_share_pct"].to_numpy(), ec_share_ci95_low_pct=share_lo, ec_share_ci95_high_pct=share_hi,
        headline_ec_eur=table["headline_ec_eur"].to_numpy(), headline_ec_ci95_low_eur=head_lo, headline_ec_ci95_high_eur=head_hi,
        statement_ec_eur=table["statement_ec_eur"].to_numpy(),
        euler_es_ec_eur=table["euler_es_ec_eur"].to_numpy(),
    )
    out["euler_es_ec_share_pct"] = 100.0 * out["euler_es_ec_eur"] / totals["es_minus_el"]
    out["ec_share_to_ead_share_x"] = out["ec_share_pct"] / out["ead_share_pct"]
    out["ec_share_to_el_share_x"] = out["ec_share_pct"] / out["el_share_pct"]
    out = out.sort_values("ec_share_to_ead_share_x", ascending=False).reset_index(drop=True)
    total_row = {"sector": "Portfolio", "n_loans": int(out["n_loans"].sum()), "ead_eur": out["ead_eur"].sum(), "ead_share_pct": 100.0,
                 "el_eur": out["el_eur"].sum(), "el_share_pct": 100.0, "es_contribution_eur": out["es_contribution_eur"].sum(),
                 "ec_share_pct": out["ec_share_pct"].sum(), "headline_ec_eur": out["headline_ec_eur"].sum(),
                 "statement_ec_eur": out["statement_ec_eur"].sum(), "euler_es_ec_eur": out["euler_es_ec_eur"].sum(),
                 "euler_es_ec_share_pct": out["euler_es_ec_share_pct"].sum(), "ec_share_to_ead_share_x": 1.0,
                 "ec_share_to_el_share_x": 1.0}
    return pd.concat([out, pd.DataFrame([total_row])], ignore_index=True), totals


def totals_table(tail: TailData) -> pd.DataFrame:
    """EL, VaR, ES and the two capital totals of each model, with the check that the allocations add up."""
    rows = []
    for model in MODELS:
        sim = tail.sims[model]
        for a in (ALPHA, ROBUST_ALPHA):
            q, var = al.tail_weights(sim.total_loss, a, sim.weights)
            es, el = float(q @ sim.total_loss), rm.weighted_mean(sim.total_loss, sim.weights)
            rows.append({"model": model, "tail": f"worst {100 * (1 - a):.1f}%", "tail_years": int(round((1 - a) * sim.n_scenarios)),
                         "el_eur": el, "var_eur": var, "es_eur": es, "var_minus_el_eur": var - el, "es_minus_el_eur": es - el,
                         "check_es_equals_risk_measures": bool(np.isclose(es, rm.weighted_es(sim.total_loss, a, sim.weights),
                                                                          rtol=1e-12))})
    return pd.DataFrame(rows)


def robustness_table(tail: TailData, book: SimulationPortfolio) -> pd.DataFrame:
    """Sector share of EC: base (six sectors, worst 0.1%) against the worst 0.5% and the one-factor model."""
    base = _sector_frame(book)
    for model, a, tag in (("six_sectors", ALPHA, "six_sectors_0_1pct"), ("six_sectors", ROBUST_ALPHA, "six_sectors_0_5pct"),
                          ("one_factor", ALPHA, "one_factor_0_1pct")):
        sim = tail.sims[model]
        q, _ = al.tail_weights(sim.total_loss, a, sim.weights)
        share = 100.0 * (q @ sim.sector_loss) / (q @ sim.total_loss)
        tb = tail.boot[(model, a)]
        lo, hi = _ci(100.0 * tb.shares(sim.sector_loss[tb.top_idx]))
        base[f"{tag}_ec_share_pct"], base[f"{tag}_ci95_low_pct"], base[f"{tag}_ci95_high_pct"] = share, lo, hi
    base["shift_0_5pct_minus_0_1pct_pp"] = base["six_sectors_0_5pct_ec_share_pct"] - base["six_sectors_0_1pct_ec_share_pct"]
    base["shift_one_factor_minus_six_sectors_pp"] = base["one_factor_0_1pct_ec_share_pct"] - base["six_sectors_0_1pct_ec_share_pct"]
    return base


def loan_contributions(tail: TailData, data: PortfolioData, book: SimulationPortfolio) -> tuple[pd.DataFrame, np.ndarray]:
    """Every loan's share of EAD, EL and EC (base model), with bootstrap intervals for the EC share.

    Returns the table (sorted by EC share) and the bootstrap EC shares, ``(B, n_loans)`` in book order.
    """
    sim = tail.sims["six_sectors"]
    tb = tail.boot[("six_sectors", ALPHA)]
    loss_top = tail.top_defaults * book.exposure  # (M, n_loans), EUR
    q, var = al.tail_weights(sim.total_loss, ALPHA, sim.weights)
    q_top = q[tb.top_idx]
    if not np.isclose(q_top.sum(), 1.0):
        raise RuntimeError("the tail is not contained in the replayed scenarios")
    es = float(q @ sim.total_loss)
    el_sim = sim.loan_default_counts * book.exposure / sim.n_scenarios
    share = q_top @ loss_top / es
    draws = tb.shares(loss_top)
    lo, hi = _ci(100.0 * draws)
    loans = data.loans
    el_total = float(el_sim.sum())
    out = pd.DataFrame({
        "loan_id": book.loan_id, "sector": loans["sector"].to_numpy(), "rating_grade": loans["rating_grade"].to_numpy(),
        "ead_eur": book.ead, "pd_pct": 100.0 * book.pd, "lgd_pct": 100.0 * book.lgd,
        "ead_share_pct": 100.0 * book.ead / book.ead.sum(), "el_eur": el_sim, "el_share_pct": 100.0 * el_sim / el_total,
        "ec_share_pct": 100.0 * share, "ec_share_ci95_low_pct": lo, "ec_share_ci95_high_pct": hi,
        "headline_ec_eur": share * (var - el_total),
        "default_rate_in_tail_years_pct": 100.0 * tail.top_defaults[q_top > 0].mean(axis=0),
        "large_loan": s5.large_loan_mask(book),
    })
    out["ec_share_to_ead_share_x"] = out["ec_share_pct"] / out["ead_share_pct"]
    return out.sort_values("ec_share_pct", ascending=False).reset_index(drop=True), draws


def large_loans_summary(contrib: pd.DataFrame, draws: np.ndarray, book: SimulationPortfolio) -> pd.DataFrame:
    """The six large loans together against the rest of the book."""
    mask = s5.large_loan_mask(book)
    lo, hi = _ci(100.0 * draws[:, mask].sum(axis=1))
    rows = []
    for label, m in (("Six large loans (EAD >= EUR 20 M)", contrib["large_loan"]), ("Rest of the book", ~contrib["large_loan"])):
        g = contrib[m]
        rows.append({"group": label, "n_loans": int(m.sum()), "ead_eur": g["ead_eur"].sum(), "ead_share_pct": g["ead_share_pct"].sum(),
                     "el_share_pct": g["el_share_pct"].sum(), "ec_share_pct": g["ec_share_pct"].sum(),
                     "headline_ec_eur": g["headline_ec_eur"].sum()})
    out = pd.DataFrame(rows)
    out["ec_share_ci95_low_pct"] = [lo, 100.0 - hi]
    out["ec_share_ci95_high_pct"] = [hi, 100.0 - lo]
    out["ec_share_to_ead_share_x"] = out["ec_share_pct"] / out["ead_share_pct"]
    return out


def sector_large_loan_split(contrib: pd.DataFrame, draws: np.ndarray, book: SimulationPortfolio) -> pd.DataFrame:
    """Each sector's shares of EAD, EL and EC split into its large loans (EAD >= EUR 20 M) and the rest."""
    large = s5.large_loan_mask(book)
    names = list(book.sector_names)
    rows = []
    for j, s in enumerate(names):
        for label, part in (("large loans", large), ("other loans", ~large)):
            m = (book.sector == j) & part
            if not m.any():
                continue
            g = contrib[contrib["loan_id"].isin(book.loan_id[m])]
            lo, hi = _ci(100.0 * draws[:, m].sum(axis=1))
            rows.append({"sector": s, "loans": label, "n_loans": int(m.sum()), "ead_share_pct": g["ead_share_pct"].sum(),
                         "el_share_pct": g["el_share_pct"].sum(), "ec_share_pct": g["ec_share_pct"].sum(),
                         "ec_share_ci95_low_pct": float(lo), "ec_share_ci95_high_pct": float(hi),
                         "headline_ec_eur": g["headline_ec_eur"].sum()})
    out = pd.DataFrame(rows)
    out["ec_share_to_ead_share_x"] = out["ec_share_pct"] / out["ead_share_pct"]
    return out


def grade_allocation(contrib: pd.DataFrame, draws: np.ndarray, data: PortfolioData) -> pd.DataFrame:
    """Shares of EAD, EL, EC (base model) and regulatory capital (Step 3) by rating grade."""
    loans = data.loans
    grade_of_loan = loans["rating_grade"].to_numpy()
    codes = np.sort(np.unique(grade_of_loan))
    agg = contrib.groupby("rating_grade").agg(n_loans=("loan_id", "size"), ead_eur=("ead_eur", "sum"),
                                              ead_share_pct=("ead_share_pct", "sum"), el_share_pct=("el_share_pct", "sum"),
                                              ec_share_pct=("ec_share_pct", "sum"), headline_ec_eur=("headline_ec_eur", "sum"))
    # draws are in book (= data.loans) order
    g_draws = np.stack([100.0 * draws[:, grade_of_loan == g].sum(axis=1) for g in codes], axis=1)
    lo, hi = _ci(g_draws)
    agg["ec_share_ci95_low_pct"], agg["ec_share_ci95_high_pct"] = lo, hi
    reg = bs.capital_by_group(loans, "rating_grade")["capital_share_pct"]  # indexed by grade, plus a total row
    agg["regulatory_capital_share_pct"] = [float(reg.loc[g]) for g in agg.index]
    agg["pd_pct"] = loans.groupby("rating_grade")["pd"].mean().reindex(agg.index).to_numpy() * 100.0
    agg["ec_share_to_ead_share_x"] = agg["ec_share_pct"] / agg["ead_share_pct"]
    agg["ec_share_to_el_share_x"] = agg["ec_share_pct"] / agg["el_share_pct"]
    return agg.reset_index()


def sector_drivers(tail: TailData, data: PortfolioData, book: SimulationPortfolio, alloc: pd.DataFrame) -> pd.DataFrame:
    """Why a sector uses more (or less) cushion than its size: its risk, concentration and tail behaviour."""
    loans = data.loans
    names = list(book.sector_names)
    c = data.correlations.loc[names, names].to_numpy(float)
    large = s5.large_loan_mask(book)
    risky = np.isin(loans["rating_grade"].to_numpy(), config.HIGH_RISK_GRADES)
    sim = tail.sims["six_sectors"]
    t6 = s5.tail_indices(sim, ALPHA)
    rows = []
    for j, s in enumerate(names):
        m = book.sector == j
        e = book.ead[m]
        rows.append({
            "sector": s, "ead_weighted_pd_pct": 100.0 * float(e @ book.pd[m] / e.sum()),
            "ead_weighted_lgd_pct": 100.0 * float(e @ book.lgd[m] / e.sum()),
            "el_rate_pct": 100.0 * float((book.exposure[m] @ book.pd[m]) / e.sum()),
            "ead_weighted_basel_rho_pct": 100.0 * float(e @ book.rho[m] / e.sum()),
            "large_loans_share_of_sector_ead_pct": 100.0 * float(book.ead[m & large].sum() / e.sum()),
            "grades_5_7_share_of_sector_ead_pct": 100.0 * float(book.ead[m & risky].sum() / e.sum()),
            "mean_correlation_with_other_sectors": float(np.delete(c[j], j).mean()),
            "mean_sector_factor_in_tail_years": float(sim.factors[t6, j].mean()),
        })
    out = pd.DataFrame(rows)
    ratio = alloc.set_index("sector")["ec_share_to_ead_share_x"]
    out["ec_share_to_ead_share_x"] = out["sector"].map(ratio)
    return out.sort_values("ec_share_to_ead_share_x", ascending=False).reset_index(drop=True)


def sector_capital_table(alloc: pd.DataFrame) -> pd.DataFrame:
    """The sector capital Step 9 uses (headline version, sums to the economic capital of Step 6)."""
    t = alloc[alloc["sector"] != "Portfolio"][["sector", "ead_eur", "ec_share_pct", "headline_ec_eur", "headline_ec_ci95_low_eur",
                                               "headline_ec_ci95_high_eur", "statement_ec_eur"]]
    t = t.sort_values("sector", key=lambda s: s.map({n: i for i, n in enumerate(config.SECTOR_ORDER)}))
    return t.reset_index(drop=True)


def load_sector_capital() -> pd.DataFrame:
    """Read the saved sector capital (EUR) for Step 9."""
    t = pd.read_csv(config.TABLES_DIR / f"{SECTOR_CAPITAL_TABLE}.csv")
    for col in [c for c in t.columns if c.endswith("_eur_m")]:
        t[col.removesuffix("_m")] = t.pop(col) * _M
    return t


def settings_table(tail: TailData) -> pd.DataFrame:
    """Settings and what the allocation is computed from."""
    sim = tail.sims["six_sectors"]
    m = tail.boot[("six_sectors", ALPHA)].top_idx.size
    return metric_table([
        ("Base model", "six correlated sector factors (Step 6), cached simulation", "-"),
        ("Comparison model", "one factor (Step 5), cached simulation", "-"),
        ("Scenarios (simulated years)", int(sim.n_scenarios), "count"),
        ("Tail for the allocation", "years with total loss above VaR 99.9% (the worst 0.1%)", "-"),
        ("Tail years", int(round((1 - ALPHA) * sim.n_scenarios)), "count"),
        ("Robustness tail", "worst 0.5% (VaR 99.5%)", "-"),
        ("Robustness tail years", int(round((1 - ROBUST_ALPHA) * sim.n_scenarios)), "count"),
        ("Bootstrap resamples (paired across models, levels, sectors, grades and loans)", N_BOOTSTRAP, "count"),
        ("Loan-level defaults", f"re-generated from the seed for the {m:,} worst years; totals checked equal to the cache", "-"),
    ])


def compute_tables(data: PortfolioData, tail: TailData) -> dict[str, pd.DataFrame]:
    """Compute every Step 8 table (analysis units)."""
    book = s5.actual_portfolio(data.loans)
    alloc, _ = sector_allocation(tail, book, "six_sectors", ALPHA)
    alloc_robust, _ = sector_allocation(tail, book, "six_sectors", ROBUST_ALPHA)
    alloc_one, _ = sector_allocation(tail, book, "one_factor", ALPHA)
    contrib, draws = loan_contributions(tail, data, book)
    return {
        "concentration": pf.concentration_summary(data.loans),
        "sector_allocation": alloc,
        "sector_allocation_worst_0_5pct": alloc_robust,
        "sector_allocation_one_factor": alloc_one,
        "totals": totals_table(tail),
        "robustness": robustness_table(tail, book),
        "sector_drivers": sector_drivers(tail, data, book, alloc),
        "loan_contributions": contrib,
        "top_loans": contrib.head(10).reset_index(drop=True),
        "large_loans": large_loans_summary(contrib, draws, book),
        "sector_large_loan_split": sector_large_loan_split(contrib, draws, book),
        "grade_allocation": grade_allocation(contrib, draws, data),
        "sector_capital": sector_capital_table(alloc),
        "settings": settings_table(tail),
    }


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_sector_shares(alloc: pd.DataFrame) -> Figure:
    """Grouped bars: share of EAD, EL and EC by sector (base model), sorted by EC share / EAD share."""
    d = alloc[alloc["sector"] != "Portfolio"].iloc[::-1].reset_index(drop=True)  # largest ratio at the top
    fig, ax = plt.subplots(figsize=(10, 6.6))
    y = np.arange(len(d))
    h = 0.26
    colors = [plotting.sector_color(s) for s in d["sector"]]
    ax.barh(y + h, d["ead_share_pct"], height=h, color=plotting.EAD_REFERENCE_COLOR)
    ax.barh(y, d["el_share_pct"], height=h, color=colors, alpha=0.45)
    err = [d["ec_share_pct"] - d["ec_share_ci95_low_pct"], d["ec_share_ci95_high_pct"] - d["ec_share_pct"]]
    ax.barh(y - h, d["ec_share_pct"], height=h, color=colors, xerr=err,
            error_kw={"ecolor": plotting.TEXT_PRIMARY, "elinewidth": 1, "capsize": 2})
    for i, row in d.iterrows():
        ax.annotate(f"{row['ead_share_pct']:.1f}%", xy=(row["ead_share_pct"], i + h), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=plotting.TEXT_SECONDARY)
        ax.annotate(f"{row['el_share_pct']:.1f}%", xy=(row["el_share_pct"], i), xytext=(3, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=plotting.TEXT_SECONDARY)
        r = row["ec_share_to_ead_share_x"]
        ax.annotate(f"{row['ec_share_pct']:.1f}%  (x{r:.2f} its EAD share)", xy=(row["ec_share_ci95_high_pct"], i - h),
                    xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=plotting.TEXT_PRIMARY,
                    fontweight="bold" if r > 1 else "normal")
    ax.set_yticks(y, d["sector"])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter(0))
    ax.set_xlim(0, d[["ead_share_pct", "el_share_pct", "ec_share_ci95_high_pct"]].to_numpy().max() * 1.45)
    ax.legend(handles=[Patch(color=plotting.EAD_REFERENCE_COLOR, label="Share of EAD"),
                       Patch(color=plotting.NEUTRAL, alpha=0.45, label="Share of expected loss"),
                       Patch(color=plotting.NEUTRAL, label="Share of economic capital (95% CI)")],
              loc="lower right", fontsize=8.5, title="Bars in sector colour", title_fontsize=8)
    ax.set_xlabel("Share of the portfolio total")
    ax.set_title("Real Estate and Energy use more cushion than their size", loc="left")
    plotting.add_source_note(fig, "Share of EC = share of the loss in the worst 0.1% of years (Euler allocation); six-sector "
                                  "model, 1,000,000 simulated years; own calculations.")
    return fig


def fig_robustness(rob: pd.DataFrame) -> Figure:
    """Sector share of EC under three tails/models, with intervals, against the EAD share."""
    d = rob.set_index("sector").loc[list(config.SECTOR_ORDER)].iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 6))
    y = np.arange(len(d))
    ax.barh(y, d["ead_share_pct"], height=0.75, color=plotting.EAD_REFERENCE_COLOR, label="Share of EAD")
    specs = (("six_sectors_0_1pct", "Six sectors, worst 0.1% (base)", plotting.NEUTRAL, "o", 0.18),
             ("six_sectors_0_5pct", "Six sectors, worst 0.5%", "#7b5ea7", "s", 0.0),
             ("one_factor_0_1pct", "One factor (Step 5), worst 0.1%", "#7f7f7f", "D", -0.18))
    for tag, label, color, marker, dy in specs:
        v = d[f"{tag}_ec_share_pct"]
        err = [v - d[f"{tag}_ci95_low_pct"], d[f"{tag}_ci95_high_pct"] - v]
        ax.errorbar(v, y + dy, xerr=err, fmt=marker, color=color, markersize=6, capsize=2, elinewidth=1, label=label)
    ax.set_yticks(y, d.index)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plotting.percent_formatter(0))
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_xlabel("Share of economic capital (dots, 95% CI) and of EAD (bars)")
    ax.set_title("Robust to the tail size; one factor would spread the cushion more evenly", loc="left")
    plotting.add_source_note(fig, "Euler allocation, 1,000,000 simulated years per model; intervals: paired bootstrap, "
                                  "1,000 resamples; own calculations.")
    return fig


def fig_grade_shares(grades: pd.DataFrame) -> Figure:
    """Shares of EAD, EL, EC and regulatory capital by rating grade."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    x = np.arange(len(grades))
    w = 0.2
    series = (("ead_share_pct", "Share of EAD", plotting.EAD_REFERENCE_COLOR),
              ("regulatory_capital_share_pct", "Share of regulatory capital (Step 3)", "#b9aed6"),
              ("ec_share_pct", "Share of economic capital (95% CI)", plotting.NEUTRAL),
              ("el_share_pct", "Share of expected loss", "#7f7f7f"))
    for k, (col, label, color) in enumerate(series):
        kw = {}
        if col == "ec_share_pct":
            kw = {"yerr": [grades[col] - grades["ec_share_ci95_low_pct"], grades["ec_share_ci95_high_pct"] - grades[col]],
                  "error_kw": {"ecolor": plotting.TEXT_PRIMARY, "elinewidth": 1, "capsize": 2}}
        ax.bar(x + (k - 1.5) * w, grades[col], width=w, color=color, label=label, **kw)
    for i, row in grades.iterrows():
        ax.annotate(f"{row['ec_share_pct']:.1f}%", xy=(i + 0.5 * w, row["ec_share_ci95_high_pct"]), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=7.5, color=plotting.TEXT_PRIMARY)
    ax.set_xticks(x, [f"Grade {g}\nPD {p:.2g}%" for g, p in zip(grades["rating_grade"], grades["pd_pct"], strict=True)])
    ax.yaxis.set_major_formatter(plotting.percent_formatter(0))
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_ylabel("Share of the portfolio total")
    ax.set_title("Economic capital sits in the middle grades; expected loss in the worst ones", loc="left")
    plotting.add_source_note(fig, "Euler allocation (six-sector model, worst 0.1% of years); regulatory capital from Step 3; "
                                  "own calculations.")
    return fig


def fig_top_loans(top: pd.DataFrame) -> Figure:
    """The ten loans with the largest EC contribution: share of EC against share of EAD."""
    d = top.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    labels = [f"{r.loan_id} ({r.sector}, grade {r.rating_grade}, EUR {r.ead_eur / _M:.0f} M)" for r in d.itertuples()]
    plotting.paired_share_bars(ax, labels, d["ead_share_pct"].to_numpy(), d["ec_share_pct"].to_numpy(),
                               [plotting.sector_color(s) for s in d["sector"]], d["ec_share_to_ead_share_x"].to_numpy())
    ax.legend(handles=[Patch(color=plotting.EAD_REFERENCE_COLOR, label="Share of EAD"),
                       Patch(color=plotting.NEUTRAL, label="Share of economic capital (sector colour)")],
              loc="lower right", fontsize=8.5)
    ax.set_xlabel("Share of the portfolio total")
    ax.set_title("The ten loans that use the most cushion", loc="left")
    plotting.add_source_note(fig, "Euler allocation at loan level (six-sector model, worst 0.1% of years); own calculations.")
    return fig


def make_figures(tables: dict[str, pd.DataFrame]) -> dict[str, Figure]:
    """Build every Step 8 figure (with the project style applied)."""
    with plotting.project_style():
        return {
            "sector_shares": fig_sector_shares(tables["sector_allocation"]),
            "robustness": fig_robustness(tables["robustness"]),
            "grade_shares": fig_grade_shares(tables["grade_allocation"]),
            "top_loans": fig_top_loans(tables["top_loans"]),
        }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run(data: PortfolioData | None = None, save: bool = True, close_figures: bool = False,
        force_simulation: bool = False) -> Step08Results:
    """Run Step 8 end to end (arguments as in :func:`bc4.steps.step05_monte_carlo.run`)."""
    data = data if data is not None else load_data()
    tail = prepare(data, force=force_simulation, write_cache=save)
    tables = compute_tables(data, tail)
    figures = make_figures(tables)
    if save:
        for key, table in tables.items():
            save_table(table, f"{STEP}_{key}", eur_in_millions=key not in EUR_PRECISION_TABLES)
        for key, fig in figures.items():
            plotting.save_figure(fig, f"{STEP}_{key}")
    if close_figures:
        for fig in figures.values():
            plotting.close(fig)
    return Step08Results(data=data, tables=tables, figures=figures, tail=tail)
