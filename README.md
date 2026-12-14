# Banco Meridian: how much safety cushion does a bank need?

Portfolio credit risk and economic capital for a fictional mid-sized Spanish bank: 1,206 corporate
loans (EUR 1.03 bn) in six sectors. The project answers the CFO's two questions:

1. How much capital is needed to survive a 1-in-1,000-year crisis (99.9% one-year confidence)?
2. In which sectors does the bank earn enough for the risk it takes (RAROC vs a 15% hurdle)?

It follows the ten steps of *Business Case 4* (Management and Production Models, UAX), then an
extension (Step 11): a t-copula for tail dependence and importance sampling for precise tail
estimates; optionally, capital-constrained portfolio optimisation.

**The extension in one paragraph.** The Gaussian copula of Steps 5–10 has no tail dependence:
extreme defaults become independent in the limit. Step 11 replaces it with a Student-t copula
(same correlations and PDs, plus a common "panic" shock per year; ν = 8 as the central
assumption, grid ν = 4 to ∞) and adds importance sampling (a defensive mixture that shifts the
sector factors and tilts the panic shock), which cuts the variance of the tail estimates by a
factor of 14–87 for economic capital at the same 1,000,000 years. Economic capital rises from
EUR 35.4 M (Gaussian) to EUR 87.9 M at ν = 8; the EUR 40 M budget holds only for ν above about 89.
The sector analysis, RAROC and stress test of Steps 8–10 are re-run under the t copula.

| Step | Topic | Notebook | Status |
|---|---|---|---|
| 1 | First look at the data | `notebooks/01_portfolio.ipynb` | done |
| 2 | Expected loss | `notebooks/02_expected_loss.ipynb` | done |
| 3 | Regulatory capital (Basel IRB) | `notebooks/03_regulatory_capital.ipynb` | done |
| 4 | Where the formula comes from (Vasicek, analytic VaR) | `notebooks/04_vasicek.ipynb` | done |
| 5 | First Monte Carlo (one factor, granularity) | `notebooks/05_monte_carlo.ipynb` | done |
| 6 | Sectors do not suffer equally (six correlated sector factors) | `notebooks/06_sectors.ipynb` | done |
| 7 | How sensitive is the answer to correlation? | `notebooks/07_sensitivity.ipynb` | done |
| 8 | Concentration and who uses the cushion | `notebooks/08_allocation.ipynb` | done |
| 9 | Are we paid enough? (RAROC) | `notebooks/09_raroc.ipynb` | done |
| 10 | Stress test, real-world check (Santander Pillar 3) and memo | `notebooks/10_stress_benchmark.ipynb`, `report/memo_committee.md` (draft, updated in Step 11) | done |
| 11 | Extension: t-copula, importance sampling | `notebooks/11_extension_t_copula.ipynb` | done |

## Repository layout

```
data/raw/            input CSVs, never modified (not version-controlled, see below)
data/external/       public reference data with their source (Santander Pillar 3 extract, Step 10)
src/bc4/             the Python package: all logic lives here
    config.py        policy parameters, paths, seed, sector order
    data.py          loading and validation
    portfolio.py     descriptive analytics of the loan book (Step 1)
    expected_loss.py expected loss: loan level, by group, decomposition
    economics.py     spread income, operating cost, net income (reused in RAROC)
    basel.py         Basel IRB risk-weight function, regulatory capital, reconciliation
    vasicek.py       Vasicek one-factor model: conditional PD, default-rate law, ASRF VaR
    simulation.py    Monte Carlo engine: portfolio, factor models (one factor or correlated sectors,
                     Cholesky), copulas (Gaussian, Student-t), importance sampling with likelihood-ratio
                     weights, cache; many models on the same random numbers (simulate_many,
                     simulate_variants for PD stress, simulate_systems for several copulas); loan defaults
                     of chosen scenarios re-generated from the seed (replay_defaults)
    importance.py    importance-sampling design: design point, mean shift and mixing tilt, pilot tuning,
                     weight diagnostics (Step 11)
    risk_measures.py weighted EL / VaR / ES and their confidence intervals (order statistics, bootstrap, paired bootstrap,
                     asymptotic intervals valid for weighted samples); exceedance probabilities with exact
                     binomial intervals; effective sample size
    allocation.py    Euler allocation of the tail (ES) to sectors, grades or loans; bootstrap of the tail weights
                     (also for weighted samples)
    raroc.py         RAROC, hurdle spreads, the Step 9 action rule, exit-to-hurdle analysis
    utils.py         generic helpers (weighted averages, group tables, seeded RNG streams)
    plotting.py      shared figure style and sector colours
    reporting.py     unit conversion, table saving and reading back (read_table)
    steps/           one orchestration module per step (run())
notebooks/           one notebook per step: narrative only, calls src/bc4, writes no files
outputs/figures/     generated figures   (stepNN_*.png)
outputs/tables/      generated tables    (stepNN_*.csv, amounts in EUR M)
outputs/cache/       simulation results reused across runs (git-ignored; python pipeline.py --force-simulation rebuilds)
tests/               pytest suite
docs/decisions.md    log of modelling decisions and assumptions
report/              memo to the Risk Committee (Step 10, updated in Step 11; draft for review)
pipeline.py          runs every implemented step end to end
```

## Setup (Windows, Python 3.11+)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt      # pinned dependencies + the bc4 package (editable)
```

**Data.** The case files are not published in this repository. Copy `portfolio_data.csv` and
`sector_correlations.csv` into `data/raw/`. Their SHA-256 checksums are checked on every run
(`config.RAW_CHECKSUMS`), so the pipeline stops if a file differs from the one we received.

## Run

```powershell
python pipeline.py               # all implemented steps; the only writer of outputs/
python pipeline.py --steps 1     # a subset
pytest                           # test suite
jupyter lab notebooks/           # narrative notebooks
```

## Conventions

- Policy parameters (99.9%, 0.35% operating cost, 15% hurdle, EUR 40 M budget) are defined only in
  `src/bc4/config.py`.
- Amounts are in EUR internally and EUR M in displays. Column names carry their unit (`_eur`,
  `_eur_m`, `_pct`, `_bps`).
- Randomness (later steps) is seeded from `config.SEED`.
- Each sector has one fixed colour in every figure (`plotting.SECTOR_COLORS`).
