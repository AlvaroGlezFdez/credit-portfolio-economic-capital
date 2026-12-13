# Decisions and assumptions log

Every modelling or methodological choice that the case statement does not fix is recorded here,
by step, with its status. **Status:** `PROPOSED` = implemented as the most standard option,
awaiting confirmation; `CONFIRMED` = agreed with the advisor; `CHANGED` = replaced (see note).

---

## Project scope and known model limitations

### Step 11 extension (scope as of Step 2)

| # | Item | Status |
|---|---|---|
| S1 | **Main extension: t-copula** in place of the Gaussian copula, to capture tail dependence (joint extreme defaults). | PLANNED |
| S2 | **Importance sampling** for precise tail estimates: VaR and ES at 99.9% with confidence intervals. | PLANNED |
| S3 | Optional, if time allows: capital-constrained **portfolio optimisation** (maximise RAROC subject to the EUR 40 M budget). | OPTIONAL |
| S4 | **Stochastic / downturn LGD is out of scope.** LGD stays fixed per collateral type throughout. | CONFIRMED |

**Design constraints for the simulation engine (Step 5), so that S1-S2 do not require rewriting later steps.**
Nothing is implemented yet.
- The dependence model (copula) is a swappable component. The engine takes the loan-to-factor mapping
  (`PortfolioData.sector_index`), the factor correlation matrix and the per-loan correlation, and
  turns them into default indicators. Gaussian and t are two implementations of the same interface.
- The engine can return **per-scenario weights** next to the scenario losses (all equal to 1/S for
  plain Monte Carlo). Every downstream statistic (EL, VaR, ES, Euler allocation, exceedance
  probabilities) is computed from (losses, weights), so importance sampling reuses them unchanged.
- Scenario losses are kept per sector (S x 6), not only in total, so Euler allocation (Step 8) works
  from the same output.
- Seeds come from `config.SEED` via independent streams, so results are reproducible block by block.

### Known model limitations

| # | Limitation | Consequence |
|---|---|---|
| L1 | **PD-LGD wrong-way risk is not modelled.** 82% of Real Estate sector EAD is secured by real estate collateral. In a property downturn, Real Estate defaults rise exactly when collateral values fall, so realised LGDs would exceed the fixed 35%. The model keeps LGD fixed and independent of the economy. Across loans, the data even show a slightly *negative* PD-LGD relation (Step 2, decomposition: covariance -1.0 bps), because the riskiest sector has the best collateral. | Crisis losses, and hence VaR/ES and economic capital, are likely **understated**, mostly for Real Estate. This should be stated in the Step 10 memo. |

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
- **LGD is deterministic and depends only on collateral** (35/40/45%). There is no recovery uncertainty in the data. LGD is kept fixed throughout the project (see L1 below).
- **Wrong-way risk in Real Estate:** 82% of Real Estate sector EAD is secured by real estate. The collateral value is likely to fall exactly when this sector defaults, so the fixed 35% LGD probably understates crisis losses. Recorded as known limitation L1 (not modelled).
- **Spreads are a deterministic price grid:** spread = grade base price + fixed sector add-on (Energy −10, Technology −5, Real Estate 0, Manufacturing/Transport +5, Retail +10 bps). There is no loan-level pricing variation.
- **Large-ticket cluster:** six loans of EUR 20–38 M (16.5% of EAD), well above the next largest (EUR 13.8 M). Expect the simulated 99.9% loss (Step 5) to exceed the infinitely-granular analytic formula (Step 4c).

---

## Step 2 — Expected loss

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 2.1 | **EL uses the bank's estimated, unfloored PDs** (grade 1 = 0.03%); LGD fixed per collateral type. | Decision 1.6: the 0.05% floor is for regulatory calculations only. | CONFIRMED |
| 2.2 | **"EL as % of total EAD"** is reported two ways for each sector: the **EL rate** `EL_s / EAD_s` (headline, answers "EL per euro lent") and the **contribution** `EL_s / EAD_total` (adds up to the portfolio's 0.436%). | The statement's wording allows both readings. | PROPOSED |
| 2.3 | **Net income** (`bc4.economics.net_income`) = `spread_bps / 10,000 x EAD - PD x LGD x EAD - 0.35% x EAD`, per loan, per year, before capital and taxes. Spread is the margin over the bank's funding cost, so funding is already netted. Step 9 reuses this function unchanged. | As defined in the statement (Step 9 / Idea 5). | PROPOSED |
| 2.4 | **"Large tickets" = loans with EAD of EUR 20 M or more** (`config.LARGE_EXPOSURE_THRESHOLD_EUR`): exactly the six loans of EUR 20-38 M found in Step 1. This is an analysis convention, not the regulatory large-exposure definition (10% of capital). | Matches the cluster in the data; the next largest loan is EUR 13.8 M. | PROPOSED |
| 2.5 | **Sector tables sorted by EL rate** (EL table) and by **EL as % of spread income** (economics table), portfolio row last. Grade tables in grade order. | Each table is sorted by the quantity its question asks about. | PROPOSED |
| 2.6 | **Decomposition** uses EAD weights: `EL/EAD = PD_bar x LGD_bar + Cov_w(PD, LGD)` (exact identity). The naive figure with simple averages is shown for reference. | Explains the difference between total EL and (average PD) x (average LGD) x EAD. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 2.E1 | **Module split.** `expected_loss.py` holds EL and its aggregations. `economics.py` holds spread income, operating cost and net income. `utils.py` holds generic helpers (weighted average, group-by with a total row). `portfolio.py` (Step 1) now imports these instead of defining its own `expected_loss`, so EL and spread income are each defined exactly once. | Small modules named for what Step 9 / Step 10 will import (`from bc4.economics import net_income`). Every function takes any loan DataFrame, so stressed copies (PD multipliers, Step 10) go through the same code. A test checks this. |
| 2.E2 | **The loan-level table `step02_loan_el.csv` is saved in EUR** (cents), not EUR M (`save_table(..., eur_in_millions=False)`). | In EUR M, the smallest loan-level ELs would round to zero. |
| 2.E3 | **Only `pipeline.py` writes `outputs/`; notebooks call `run(save=False)`.** | The inline (notebook) and Agg (pipeline) renderers produce slightly different PNGs, so outputs depended on which ran last. Step 1 figures in `outputs/figures/` are now the pipeline renders (one-time diff vs the Step 1 commit; same content). |

---

## Step 3 — The regulator's cushion (Basel IRB formula)

**Headline:** RWA EUR 794.3 M (density 77.0%), regulatory capital **EUR 63.55 M** (6.16% of EAD).
Under the case statement's assumptions it would be EUR 65.52 M.

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 3.1 | **PD floor 0.05%** in all regulatory calculations: `PD_reg = max(PD, 0.0005)` is used everywhere PD enters the formula (w, ρ, b, N⁻¹(PD) and the PD·LGD term). Expected loss elsewhere keeps the estimated PD. Affects the 70 grade-1 loans (EUR 50.4 M): +EUR 0.23 M of capital. | Finalised Basel III / CRR3 for corporates (decision 1.6). | CONFIRMED |
| 3.2 | **Effective maturity bounded to [1, 5] years**: `M_reg = min(max(M, 1), 5)`. Affects the 114 seven-year loans (EUR 141.7 M); no loan is below 1 year. −EUR 2.21 M of capital. | Basel IRB framework (CRE32). The statement's formula has no bounds. | CONFIRMED |
| 3.3 | **No 1.06 scaling factor.** | Removed in finalised Basel III; the statement's formula does not include it. | CONFIRMED |
| 3.4 | **No SME firm-size adjustment.** | No turnover data; the statement's formula does not include it. | CONFIRMED |
| 3.5 | **Confidence level** = `config.REGULATORY_CONFIDENCE_LEVEL` (99.9%), a constant separate from `POLICY.confidence_level` (also 99.9%). | The regulatory 99.9% is fixed by the regulation. If the bank later changed its own economic-capital confidence level, regulatory capital must not move. Same value today, so no numerical effect. | PROPOSED |
| 3.6 | **The data's `maturity` (contractual years to repayment) is used as the effective maturity M.** | No cash-flow schedule is available. Basel's effective maturity is the cash-flow-weighted average life, which is *shorter* than the contractual maturity for amortising loans. Our M (and capital) is therefore conservative if loans amortise. | PROPOSED |
| 3.7 | **All loans are treated as ordinary corporate exposures** under the corporate risk-weight function. This includes the Real Estate sector: no specialised-lending (income-producing real estate) slotting, no large-corporate correlation multiplier. LGDs are taken as given in the data. | The statement prescribes this formula for every loan, and the data have no information to classify exposures otherwise. Under CRR3, some Real Estate loans could fall under specialised lending, and large corporates under F-IRB with supervisory LGDs. | PROPOSED |
| 3.8 | **"Regulatory capital" = Pillar 1 minimum, 8% × RWA**, with no capital buffers (conservation, countercyclical, systemic) and no Pillar 2 add-on. This is the figure compared with the EUR 40 M Board budget. | As defined in the statement. The real requirement including buffers would be higher, so the budget shortfall (EUR 23.5 M) is a lower bound. | PROPOSED |
| 3.9 | **Reconciliation waterfall**: statement assumptions (a) → + PD floor effect (b − a) → + maturity effect (c − a) → + interaction (d − b − c + a) → headline (d). Each effect is measured one at a time from the statement baseline; the interaction closes the bridge exactly (−EUR 0.002 M, 3 loans hit by both). | An order-independent decomposition. | PROPOSED |
| 3.10 | **K anatomy** uses representative loans per grade (grade PD, LGD 45%, M = 2.5, EUR 1 M), plus the statement's example and two actual loans (P0001, and the largest loan P0093). | Makes the grades comparable; the actual loans tie the table to the book. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 3.E1 | `basel.py`: the formula primitives (`asset_correlation`, `maturity_adjustment`, `conditional_pd`, `stressed_pd`, `capital_k`, …) are vectorised and apply **no** floors or bounds. The regulatory treatment is an `IRBAssumptions` object (PD floor, maturity bounds, confidence level) with presets `HEADLINE`, `STATEMENT`, `FLOOR_ONLY`, `MATURITY_ONLY`. | One code path produces the headline, the reconciliation and (Step 10) stressed PDs. `conditional_pd(pd, rho, y)` is the general Vasicek conditional PD that Step 4 will reuse. |
| 3.E2 | Loan-level regulatory capital is kept in `step03_loan_capital.csv` (in EUR) and is available in code as `basel.irb_capital(loans)`, for Step 9 (RAROC on regulatory capital). | Requested reuse. |
| 3.E3 | Shared helpers: `plotting.paired_share_bars` (moved out of Step 2, used again here), `reporting.metric_table`. `plotting.percent_formatter` now drops trailing zeros instead of rounding to whole percent; it previously labelled a 2.5% tick as "2%". Step 1–2 outputs are byte-identical after these changes. | No duplicated chart code; correct axis labels. |
