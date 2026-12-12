# Decisions and assumptions log

Every modelling or methodological choice that the case statement does not fix is recorded here,
by step, with its status. **Status:** `PROPOSED` = implemented as the most standard option,
awaiting confirmation; `CONFIRMED` = agreed with the advisor; `CHANGED` = replaced (see note).

---

## Step 1 — First look at the data

### Data and validation

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 1.1 | **Each loan is treated as a distinct borrower.** HHI "by borrower", the effective number of names and the top-10 list are computed per loan. | The data have no borrower/group identifier. If several loans belonged to the same group, true single-name concentration would be *higher* than reported. | PROPOSED |
| 1.2 | **Hard validation fails on unknown collateral types** (known: Real estate, Receivables, Unsecured), in addition to the rules in the brief. | LGD is a lookup by collateral type; an unseen type would silently break that logic. | PROPOSED |
| 1.3 | **Canonical sector order = the order of `sector_correlations.csv`** (Energy, Real Estate, Retail, Manufacturing, Transport, Technology), fixed in `config.SECTOR_ORDER`. The matrix is reordered to it on load, and `PortfolioData.sector_index` maps each loan to its factor. | One order for every table, figure and (later) the factor index of the simulation engine. | PROPOSED |
| 1.4 | **Raw files are protected by SHA-256 checksums** (`config.RAW_CHECKSUMS`); the pipeline stops if `data/raw` changes. | `data/raw` must never be modified. A deliberate data update means updating the checksum, which leaves a visible change in the diff. | PROPOSED |
| 1.5 | **`data/raw/*.csv` is git-ignored**, following the existing policy of not publishing the case files. A fresh clone therefore needs the two CSVs copied into `data/raw/` (see README). Integration tests are skipped if they are absent; unit tests use synthetic data. | Consistency with the repo's `.gitignore`. | PROPOSED |
| 1.6 | **Regulatory PD floor = 0.05%** (`config.REGULATORY_PD_FLOOR`): finalised Basel III (CRE32) and EU CRR3, for corporate exposures. This replaces the 0.03% in the case statement (Basel II / CRR2), which is kept as `config.STATEMENT_PD_FLOOR`. **Scope:** (i) the floor applies **only in regulatory calculations** (Basel IRB formula, Step 3), where the regulation requires it; (ii) expected loss and the Monte Carlo use the bank's **estimated, unfloored PDs** (grade 1 stays at 0.03%), because those are our best estimate of actual risk; (iii) Step 3 will also report regulatory capital under the statement's 0.03% floor as a **reconciliation line**. **Step 1 impact:** none on the numbers. The data-quality check still tests against 0.03% (0 loans below; all 70 grade-1 loans exactly at 0.03%) and notes that these 70 loans (EUR 50.4 M, 4.9% of EAD) are below the 0.05% regulatory floor. | Use the current regulation for regulatory capital, without distorting the bank's own risk estimates. The reconciliation line keeps the results comparable with the case statement. | CONFIRMED |

### Metrics and conventions

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 1.7 | **Headline average PD = EAD-weighted** (1.09%); the simple average (1.16%) is reported alongside. | The EAD-weighted PD is the default probability of the average euro, which drives losses. | PROPOSED |
| 1.8 | **"Grades 5–7" share** is the share of EAD (not of the number of loans). | The statement asks for the "share of EAD in grades 5–7". | PROPOSED |
| 1.9 | **Concentration curve sorted largest loan first** (cumulative % of EAD vs % of loans), not the ascending Lorenz curve. Gini coefficient added. | Reads directly as "the top x% of loans hold y% of EAD". It carries the same information as the Lorenz curve. | PROPOSED |
| 1.10 | **Single-name "loss if default" = EAD × LGD**, with the deterministic LGD from the data. It is compared with (i) total portfolio EL = Σ PD·LGD·EAD, (ii) annual spread income Σ spread·EAD (before EL, operating cost and capital) and (iii) the EUR 40 M capital budget. | Answers "would one default hurt?" against three natural yardsticks. Spread income is the gross margin over funding cost; the net income used in RAROC comes in Step 9. | PROPOSED |
| 1.11 | **Sector pricing is measured as a grade-adjusted premium**: EAD-weighted average of (loan spread − EAD-weighted average spread of its grade across the whole book). | Separates "this sector is priced higher" from "this sector has worse ratings". | PROPOSED |
| 1.12 | **Units in saved tables:** amounts in EUR M (3 decimals, column suffix `_eur_m`), percentages with suffix `_pct` (3 decimals), basis points `_bps` (1 decimal). Internally everything is in EUR and decimal fractions. | Explicit units in every column name. | PROPOSED |
| 1.13 | **Fixed sector colours** (`plotting.SECTOR_COLORS`), using the first six slots of a categorical palette checked for colour-vision deficiency, in its validated order. Charts with no sector dimension use neutral grey, so no colour suggests a sector. | Consistency across all future steps. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 1.E1 | The package is installed in editable mode from `pyproject.toml` (`src/bc4`), via the last line of `requirements.txt`. | Notebooks, tests and pipeline import `bc4` without `sys.path` hacks. |
| 1.E2 | Each step has an orchestration module `bc4/steps/stepNN_*.py` exposing `run()`, called by both `pipeline.py` and the notebook. | No logic duplicated between notebooks and modules. |
| 1.E3 | `requirements.txt` pins direct dependencies only (not a full `pip freeze`). | Readable and reproducible enough for this project; a lock file can be added if needed. |

### Observations to carry into later steps (no decision taken yet)

- **Maturity:** loans have 1–7-year maturities, with no 6-year loans; 114 loans (13.7% of EAD) are at 7 years. The Basel IRB maturity adjustment normally caps M at 5 years. The statement's formula gives no cap. **Decision needed in Step 3.**
- **LGD is deterministic and depends only on collateral** (35/40/45%). There is no recovery uncertainty in the data. This is a natural target for the Step 11 extension (stochastic LGD, possibly correlated with the systematic factor).
- **Wrong-way risk in Real Estate:** 82% of Real Estate sector EAD is secured by real estate. The collateral value is likely to fall exactly when this sector defaults, so the fixed 35% LGD probably understates crisis losses. This is a candidate for Step 11.
- **Spreads are a deterministic price grid:** spread = grade base price + fixed sector add-on (Energy −10, Technology −5, Real Estate 0, Manufacturing/Transport +5, Retail +10 bps). There is no loan-level pricing variation.
- **Large-ticket cluster:** six loans of EUR 20–38 M (16.5% of EAD), well above the next largest (EUR 13.8 M). Expect the simulated 99.9% loss (Step 5) to exceed the infinitely-granular analytic formula (Step 4c).
