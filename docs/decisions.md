# Decisions and assumptions log

Every modelling or methodological choice that the case statement does not fix is recorded here,
by step, with its status. **Status:** `PROPOSED` = implemented as the most standard option,
awaiting confirmation; `CONFIRMED` = agreed with the advisor; `CHANGED` = replaced (see note).

---

## Project scope and known model limitations

### Step 11 extension (scope as of Step 2)

| # | Item | Status |
|---|---|---|
| S1 | **Main extension: t-copula** in place of the Gaussian copula, to capture tail dependence (joint extreme defaults). | DONE (Step 11) |
| S2 | **Importance sampling** for precise tail estimates: VaR and ES at 99.9% with confidence intervals. | DONE (Step 11) |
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

## Step 4 — Where the formula comes from (Vasicek)

**Headline:** under our own economic model (ASRF, 99.9%), the analytic VaR is **EUR 47.24 M** (4.58% of EAD). Minus EL of EUR 4.50 M, that gives analytic economic capital of **EUR 42.74 M** (4.14% of EAD). This is 67% of the Step 3 regulatory capital and 107% of the Board budget.

(a) For the example loan (PD 1%, ρ 19.28%), the conditional PD is 0.48% in a normal economy (y = 0) and 5.35% in a recession (y = −2). In the 1-in-1,000 economy it is **14.03%**, identical to the Basel bracket of Step 3.

(b) For PD 1%, the 99.9% default rate is 4.7% at ρ = 5%, 9.0% at ρ = 12% and 17.6% at ρ = 24%.

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 4.1 | **4(c) (and Step 5) use our own economic model, not the regulatory one.** It uses the bank's estimated PDs with no 0.05% floor: the 70 grade-1 loans keep PD 0.03%. | Economic capital should measure the risk the bank believes it has. The floor is a regulatory prudence add-on, so it appears only in the reconciliation. | CONFIRMED |
| 4.2 | **Each loan's ρ is the Basel corporate correlation computed from its estimated PD** (`basel.asset_correlation(pd)`), so ρ ranges from 12% to 24%. EAD-weighted, ρ is 20.4%. | Prescribed. It ties the economic model to the regulatory one, so the two differ only by explicit, listed items. | CONFIRMED |
| 4.3 | **No maturity adjustment.** This is a one-year default-mode model: loss occurs only on default within the year, with no mark-to-market for downgrades. | Prescribed. This is the main source of the gap to regulatory capital (decision 4.9). | CONFIRMED |
| 4.4 | **Analytic EC = analytic VaR − EL**, with EL from Step 2 (estimated PDs). | Prescribed. EL is covered by pricing and provisions; capital covers the unexpected part. | CONFIRMED |
| 4.5 | **Confidence level.** The economic model uses `POLICY.confidence_level` (99.9%). The bridge to regulatory capital and the check in (a) use `REGULATORY_CONFIDENCE_LEVEL` (99.9%). | Same separation as decision 3.5. The values are equal today, so there is no numerical effect. | PROPOSED |
| 4.6 | **Example loan in (a).** ρ = 19.278% comes from the Basel function at PD 1% (the statement rounds it to 19.3%). The table shows both y = −3.09 as printed and the exact y* = N⁻¹(0.001) = −3.0902, which give 14.025% and 14.027%. The check against the Basel bracket uses the exact y*. | The Basel bracket uses N⁻¹(0.999) exactly. The rounded value reproduces the statement's "≈ 14%". | PROPOSED |
| 4.7 | **The analytic VaR rests on two assumptions, stated explicitly.** **Infinite granularity**: every loan is negligibly small, so idiosyncratic risk diversifies away. **A single systematic factor**: all borrowers depend on one economy, and sector structure is ignored. LGD is deterministic. | These are what make the 99.9% loss equal the conditional EL at y*. Step 5 relaxes granularity with the actual 1,206 loans: the top 10 loans hold 20% of EAD, so the actual VaR should be higher. Step 6 relaxes the single factor with the sector correlation matrix. | PROPOSED |
| 4.8 | **Monte Carlo check of (b).** The simulation uses PD 1%, ρ 12%, 10,000 loans and 50,000 years. Each loan's latent variable √ρ·Y + √(1−ρ)·ε is simulated directly; the conditional-PD formula is not used, so the check is independent of it. Simulated statistics come with distribution-free 95% intervals (order statistics). The Kolmogorov–Smirnov distance is computed with a continuity correction for the discrete rates. | 50,000 years give about 50 observations beyond the 99.9% quantile, enough for a ±0.5 pp interval. A finite book has slightly more dispersion than the infinitely granular limit: the theoretical standard deviation is 1.087% vs 1.082%, a binomial noise term. | PROPOSED |
| 4.9 | **Bridge from analytic EC to regulatory capital**, built sequentially so that it passes through both Step 3 figures:<br>• analytic EC 42.74<br>• + maturity adjustment with M as given: +22.78<br>• + 0.03% floor: 0, since no loan is below it<br>• = statement capital 65.52<br>• + 0.05% floor: +0.23<br>• + 5-year cap: −2.21, including the −0.002 interaction<br>• = headline 63.55 (EUR M) | The Basel maturity factor equals 1 at M = 1. Analytic EC is therefore *exactly* the Basel formula with the estimated PD and M = 1, a property that is unit-tested. The whole conceptual gap is the maturity adjustment (the downgrade risk of multi-year loans) plus the regulatory overlays. | PROPOSED |
| 4.10 | **Sector contributions to the analytic VaR** are sums of the loan terms EAD·LGD·PD_i(y*). | Under ASRF the VaR is additive in loans, and each loan's term is exactly its Euler contribution. Step 8 will compute Euler contributions from the simulation and can be compared with these. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 4.E1 | **`vasicek.py` is the single source** of the conditional PD (`conditional_pd`, `stressed_pd`). `basel.py` imports both, so `basel.conditional_pd is vasicek.conditional_pd` (unit-tested); this supersedes their location in 3.E1. `vasicek.py` does not import `basel` (no import cycle) and takes ρ as an argument, so Step 7 can pass a flat ρ. Contents: F(x), density, closed-form quantile, standard deviation (bivariate normal), mean (numerical integration), ASRF VaR and the loan-level simulator. | Requested: one formula, one place. Step 3 outputs are byte-identical after the move. |
| 4.E2 | **Random numbers.** `utils.rng_stream(*key)` returns `default_rng(SeedSequence(SEED, spawn_key=key))`. Step 4's Monte Carlo uses key (4, 0); later steps take their own keys. The simulation draws float32 numbers in blocks of 1,000 years to bound memory, and takes about 10 s in the pipeline. | Independent, reproducible streams: adding a simulation in one step never changes another step's random numbers. |
| 4.E3 | **Persisted for Step 5:** `step04_analytic_var.csv` in EUR, with columns `key` (`total_ead`, `analytic_var`, `expected_loss`, `analytic_ec`), `measure`, `amount_eur`, `share_of_ead_pct` and `confidence_level_pct`. It is read by `step04_vasicek.load_saved_analytic_var()`, which returns full precision in code via `analytic_var_summary(loans)`. Loan-level terms are saved in `step04_loan_analytic_var.csv` (EUR). | Step 5 compares its simulated VaR with this figure. |

### Observations to carry into later steps (no decision taken yet)

- **Analytic EC exceeds the Board budget.** EC is EUR 42.74 M against a EUR 40 M budget, 107%, even before Step 5 adds concentration risk. The regulatory figure (EUR 63.55 M) is 159% of the budget.
- **Sector profile of analytic EC.** Retail's EC share is 1.27× its EAD share and Real Estate's 1.15×. Energy (0.73×) and Technology (0.71×) use less EC than their size.
  - Energy's share falls compared with Step 3 (EC is 58% of its regulatory capital, the lowest ratio). The maturity add-on is gone, and it weighed most on Energy: a quarter of its EAD is 7-year loans, and its PDs are low, which makes the maturity slope b steep.

## Step 5 — First Monte Carlo (one economy for everybody)

**Headline:** 1,000,000 simulated years of the actual book, under the Step 4(c) assumptions.

| Measure | EUR M | 95% CI |
|---|---|---|
| EL | 4.50 | |
| VaR 99% | 28.96 | |
| **VaR 99.9%** | **52.37** | [51.66, 53.05] |
| ES 99.9% | 63.86 | [62.81, 64.89] |
| **EC** | **47.86** | [47.12, 48.55] (4.64% of EAD) |

The simulated VaR is **10.9% above** the analytic VaR of Step 4 (EUR 47.24 M), which lies outside the simulation's interval. The six large loans explain 87% of that gap.

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 5.1 | **S = 1,000,000 scenarios**, in blocks of 10,000 years × 1,206 loans, seeded from `config.SEED`. | Prescribed (the statement's minimum is 200,000). Only about 1,000 years lie beyond VaR 99.9%, so the tail needs many scenarios (see the convergence table). | CONFIRMED |
| 5.2 | **Same assumptions as Step 4(c):** estimated PDs (no floor), Basel ρ from the estimated PD, one-year default mode, fixed LGD, one factor. | Prescribed. Granularity is then the only difference from the analytic VaR. | CONFIRMED |
| 5.3 | **Precision of every estimate:**<br>• EL: mean ± 1.96 standard errors.<br>• VaR: distribution-free order-statistics interval, ranks ⌊Sα ∓ 1.96√(Sα(1−α))⌉.<br>• ES 99.9% and EC: percentile bootstrap over scenarios with **1,000 resamples**. | The methods are prescribed; the number of resamples is my choice. A shortcut gives exact results without sorting each resample, so 1,000 resamples take about 25 s. It is exact because VaR and ES only depend on the top scenarios; it matches the full bootstrap to 1e-12 (unit-tested). | PROPOSED (resample count) |
| 5.4 | **Definitions.**<br>• VaR_α = lower α-quantile of the (weighted) empirical distribution. With equal weights this is the order statistic L₍⌈Sα⌉₎, i.e. `numpy.quantile(..., method="inverted_cdf")`.<br>• ES_α follows Acerbi–Tasche: the average loss over the worst 1−α of probability, splitting the atom at VaR. With equal weights this is the mean of the worst S(1−α) years.<br>• EC = VaR 99.9% − simulated EL. | Standard, coherent definitions that also work with Step 11's importance-sampling weights. Using the simulated EL inside EC keeps VaR and EL from the same sample. | PROPOSED |
| 5.5 | **Granular book:** each of the six loans with EAD ≥ EUR 20 M is split into **100 equal loans** of EUR 0.20–0.38 M. The pieces keep the original PD, LGD, ρ and sector; total EAD and EL are preserved (unit-tested). | 100 pieces make every piece smaller than the book's median loan (EUR 0.44 M). The rest of the book is untouched. Its largest remaining loan is EUR 13.8 M, so the granular book is still not infinitely granular. | PROPOSED |
| 5.6 | **Granularity bridge** (EUR M):<br>• analytic VaR 47.24<br>• + 0.67 for the rest of the book (granular simulation − analytic)<br>• + 4.46 for the six large loans (actual − granular simulation)<br>• = simulated VaR 52.37 | The analytic VaR lies inside the granular simulation's interval [47.15, 48.54]: once the six large loans are split, the formula is right. The +0.67 is within Monte Carlo noise and the residual lumpiness of the other 1,200 loans. | PROPOSED |
| 5.7 | **Common random numbers.** Both books use the same spawn key, so they share the *same* one million economies Y. Each piece of the model (factors, mixing variable, idiosyncratic terms) has its own sub-stream. | The gap between the two simulations then comes from the large loans, not from different random economies. | PROPOSED |
| 5.8 | **"Tail years"** are the 1,000 scenarios with the largest total loss (worst 0.1%). | Matches the VaR 99.9% level. | PROPOSED |
| 5.9 | **Convergence** uses the first n scenarios of the same run (50k to 1M), each with its own order-statistics interval. The estimates are therefore nested, not independent. | Shows how the interval narrows with n without re-simulating. The interval half-width is 6.1% of VaR at 50k, 2.7% at the statement's 200k and 1.3% at 1M. It shrinks like 1/√n. | PROPOSED |
| 5.10 | **Grade default-rate check.** The interval is computed from each scenario's default rate within the grade, so it accounts for the correlation between loans. | Treating loan-level defaults as independent would make the interval too narrow. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 5.E1 | **`simulation.py` engine**, built from three swappable pieces:<br>• `SimulationPortfolio`<br>• `FactorModel`: loadings β (n × k) and factor correlation Σ. A_i = β_iᵀZ + √(1 − β_iᵀΣβ_i)·ε_i. `single_factor(ρ)` is Step 5; Step 6 passes six sector factors.<br>• a `DependenceModel` protocol: separate methods to draw factors, the mixing variable and the idiosyncratic terms, plus the default thresholds. `GaussianCopula` is Step 5; a Student-t copula will add the mixing variable.<br><br>Outputs per scenario: total loss, loss by sector, factor draws, weight (1/S here), default counts by grade, and default indicators of tracked loans (the six large ones). Every statistic in `risk_measures.py` accepts weights. | Designed for Steps 6–8, 10 and 11, as requested. Sector losses per scenario feed the Euler allocation in Step 8; the weights carry Step 11's importance sampling. |
| 5.E2 | **Precision and speed.** Latent variables are float32; the threshold error is about 1e-7 relative, so default probabilities are unaffected (all seven grade checks pass). Losses are float64, summed from the sparse default indicators with `bincount`. Runtime: actual book 27 s, granular book 37 s, bootstrap about 25 s. | Steps 6–11 reuse the engine. |
| 5.E3 | **Cache.** `outputs/cache/step05_{actual,granular}_book.npz`, about 110 MB each, git-ignored. A file is reused only if its key matches. The key is a SHA-256 over: the portfolio, the loadings, the copula, S, the block size, the seed, the spawn key, the groupings, the tracked loans and `ENGINE_VERSION`. `python pipeline.py --force-simulation` re-simulates. Notebooks read the cache but never write it. | Steps 6–8 can reuse the simulation. Outputs are byte-identical whether or not the cache was used. |
| 5.E4 | **`risk_measures.py`** is the single source of VaR, ES, mean, standard error and CIs. Step 4's Monte Carlo check now uses it too. As a result, Step 4's 99.9% interval moves from [8.76, 9.68]% to [8.70, 9.67]%, because the shared function uses the textbook 1-based ranks. The simulated quantiles themselves did not change. | No duplicated estimators; the same definitions everywhere. |

### Observations to carry into later steps (no decision taken yet)

- **Simulated EC (EUR 47.9 M) is 120% of the EUR 40 M Board budget** and 75% of the regulatory capital (EUR 63.5 M), even with a single factor.
- **Concentration matters in the tail.** The six large loans are 16.5% of EAD but 29.5% of the loss in the worst 0.1% of years. In 93% of those years at least one of them defaults; in an average year only 4.8% do.
- **Selection effect.** P0093 (EUR 38 M, PD 0.25%) defaults in 21.8% of the tail years. That is 87× its PD and 3.4× its conditional PD at y* (6.4%). The worst years are partly worst *because* a large loan defaulted, which is exactly what the formula cannot see.

## Step 6 — Sectors do not suffer equally (six correlated sector factors)

**Headline:** the same 1,000,000 years, the same book and the same assumptions as Step 5. Only the single economy Y is replaced by six correlated sector economies Z ~ N(0, C).

| Measure | EUR M | 95% CI | Step 5 → Step 6 |
|---|---|---|---|
| EL | 4.50 | | −0.01 (CI of difference [−0.02, 0.00]) |
| VaR 99% | 24.31 | | |
| **VaR 99.9%** | **39.92** | [39.44, 40.29] | −12.44 (−23.8%), CI [−13.14, −11.77] |
| ES 99.9% | 47.21 | [46.49, 47.90] | −16.65 (−26.1%), CI [−17.59, −15.69] |
| **EC** | **35.43** | [34.92, 35.79] (3.43% of EAD) | −12.44 (−26.0%), CI [−13.13, −11.76] |

EC is now **89% of the EUR 40 M budget** (Step 5: 120%). The change is far larger than the Monte Carlo noise: each model's estimate lies outside the other's interval, and the paired interval of the difference excludes zero.

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 6.1 | **Model:** A_i = √ρ_i · Z_s(i) + √(1−ρ_i) · ε_i, with Z = L·u, C = L·Lᵀ from `sector_correlations.csv` and ρ_i the Basel correlation of Step 5. Each loan loads only on its own sector. | Prescribed. Each loan's systematic variance is still ρ_i (unit-tested). Only the correlation between loans of *different* sectors changes, from √(ρ_iρ_j) to √(ρ_iρ_j)·C_st. | CONFIRMED |
| 6.2 | **Same settings as Step 5:** S = 1,000,000, blocks of 10,000, estimated PDs (no floor), fixed LGD, one-year default mode, actual book. | Prescribed. The factor model is then the only difference. | CONFIRMED |
| 6.3 | **C is used as given.** Its eigenvalues are 3.82, 0.68, 0.46, 0.38, 0.35, 0.32. All are positive, the condition number is 12.0, and the first eigenvalue explains 64% of the variance. L is the standard Cholesky factor with the sectors in `config.SECTOR_ORDER`, so Energy comes first. The code refuses a matrix that is not positive definite and reports its smallest eigenvalue; there is no silent repair. | C is well conditioned, so no repair is needed. The sector order matters only for which sector shares its factor with Step 5 (see 6.4); the law of Z does not depend on it. | PROPOSED |
| 6.4 | **Common random numbers with Step 5.** Same seed and spawn key (5, 0).<br>• **Shared:** every idiosyncratic ε_i, and the first independent normal u_1, which is Step 5's Y. Because L[0,0] = 1, Z_Energy = Y exactly.<br>• **Not shared:** u_2 … u_6, each drawn from its own stream, hence the other five sector factors.<br>With C = all ones the engine reproduces Step 5's losses exactly (unit-tested). | The difference between the two runs then comes from the sector structure, not from fresh noise. With the paired bootstrap the EC difference has an interval of width EUR 1.37 M, against about 1.69 M if the two runs were independent. | PROPOSED |
| 6.5 | **Intervals.**<br>• Step 6's own intervals use the same methods as Step 5: order statistics for VaR, mean ± 1.96 SE for EL, bootstrap for ES and EC.<br>• The bootstrap is **paired**: 1,000 resamples (stream (6, 1)), each applying one set of scenario indices to both loss series. It gives Step 6's ES and EC intervals and the interval of each Step 5 → Step 6 difference.<br>• Step 5's intervals are those published in Step 5, read from its table, which is checked to belong to the same simulation.<br>"Outside the CI" means Step 6's estimate lies outside Step 5's interval, and vice versa. | The brief asks whether the change lies outside the intervals. The paired interval answers the sharper question: is the difference itself real? | PROPOSED |
| 6.6 | **Implied correlation** for sectors s, t is the average of √(ρ_iρ_j)·C_st over pairs of *distinct* loans i in s and j in t. The summary rows average over all such pairs; they are not EAD-weighted. | A plain, readable statistic. Within a sector it equals the one-factor value (20.0%). Across sectors it falls from 20.2% to 11.6%, a ratio of 0.57. | PROPOSED |
| 6.7 | **Tail years** are the 1,000 worst years of *each* simulation (worst 0.1%). These are different years in the two models. | Same definition as Step 5 (5.8). Each model is described by its own worst years. | PROPOSED |
| 6.8 | **Stand-alone sector EC** = VaR 99.9% − EL of that sector's own loss column, taken from the same simulation with no re-simulation. **Diversification ratio** = portfolio EC / sum of the stand-alone ECs. Both ratios divide by the same sum, the one from the Step 6 run (EUR 72.43 M; the Step 5 run gives 72.51 M). | A sector's losses depend only on its own factor and its own loans, so its column *is* a stand-alone simulation. Its law is the same in both models: Energy's stand-alone EC is identical in the two runs because of common random numbers, and the other sectors agree within noise. | PROPOSED |
| 6.9 | **Comparison table bases.**<br>• Analytic = Step 4(c) ASRF EC: one factor, estimated PDs, VaR − EL = EUR 42.74 M.<br>• Regulatory = Step 3 headline Basel capital: floored PDs and maturity adjustment, EUR 63.55 M.<br>• Budget = EUR 40 M.<br>The regulatory figure is computed on a different basis and is shown as context. | As listed in the brief. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 6.E1 | **`simulation.cholesky_factor`.** By default it requires a strictly positive-definite matrix and raises `ValueError("correlation matrix is not positive definite: smallest eigenvalue …")`. With `allow_semidefinite=True`, which `FactorModel` uses internally, it also factorises singular PSD matrices; columns with a zero pivot are set to zero. For example, C = all ones gives L[:,0] = 1 and every other column 0. | This lets the one-factor model be written as a six-factor model with C = all ones, which the tests use to check the engine. Step 6 itself calls the strict version on the data's C. |
| 6.E2 | **One random stream per independent factor.** `DependenceModel.draw_factors` now takes a list of generators. Factor 1 uses Step 5's factor stream; factors 2…k use the sub-streams (…, 0, j). `ENGINE_VERSION` is unchanged. | Drawing a (k × n) block from one stream would desynchronise u_1 from Step 5's Y after the first block. Single-factor output is bit-identical to before: Step 5's cache is still valid and its tables and figures are unchanged. |
| 6.E3 | **Cache.** The six-sector run is cached in `outputs/cache/step06_sector_book.npz` (git-ignored). The one-factor run reuses Step 5's cache. `--force-simulation` re-simulates both. Runtime: simulation 23 s; the paired bootstrap of the two series takes about 38 s; the whole of Step 6 takes about 48 s when the cache is reused. | Same pattern as Step 5 (5.E3). |
| 6.E4 | **`risk_measures.bootstrap_tail_statistics_paired`.** It uses the same exact top-M shortcut as Step 5's bootstrap and matches the full computation resample by resample to 1e-12 (unit-tested). | Needed for the interval of the difference (6.5). |

### Observations to carry into later steps (no decision taken yet)

- **The factor model moves EC by EUR 12.4 M, more than the EUR 4.6 M gap between Step 5's EC and the budget.** The answer to "is 40 M enough?" depends on the dependence model chosen.
- **Real Estate drives the tail.** In the worst years its factor averages −2.66, the worst of the six; its share of the tail loss rises from 31.4% to 36.7%. Technology, the least correlated sector, contributes 2.9%. In Step 5 the single economy averaged −3.17 in the tail years: no sector needs to be as bad as that, because the bad years are now partly sector crises.
- **Concentration matters relatively more.** The six large loans' share of the tail loss rises from 29.5% to 38.5%. Their defaults now stand out more, because the rest of the book is better diversified across sectors. Years with 3 or more large-loan defaults are rarer in the tail (8.1% vs 15.2%), since the large loans sit in different sectors.
- **Diversification.** The sum of stand-alone sector ECs is EUR 72.4 M. The portfolio needs 66% of that with one factor and 49% with six sectors.

## Step 7 — How sensitive is the answer to correlation?

**Headline:** the same simulation as Step 5 (1,000,000 years, the same random numbers), but every loan gets the *same* asset correlation ρ. EC in EUR M, with 95% CIs:

| Common ρ | One factor (statement) | Six sectors (extension) |
|---|---|---|
| 8% | 27.95 [27.63, 28.24] | 24.36 [24.11, 24.64] |
| 12% | 34.80 [34.49, 35.22] | 28.30 [28.00, 28.65] |
| 16% | 42.83 [42.38, 43.34] | 32.89 [32.54, 33.18] |
| 18% | 46.90 [46.44, 47.44] | 35.32 [34.84, 35.80] |
| 24% | 60.43 [59.71, 61.25] | 43.27 [42.62, 43.84] |

**When ρ doubles, EC grows 1.53× (8% → 16%) and 1.74× (12% → 24%)** in the one-factor model. The break-even ρ at which EC reaches the EUR 40 M budget is **14.6% with one factor and 21.7% with six sectors**.

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 7.1 | **Statement setting.** Step 5's one-factor simulation with ρ_i = ρ for every loan, ρ ∈ {8%, 12%, 18%, 24%}. Everything else as in Step 5: S = 1,000,000, blocks of 10,000, estimated PDs, fixed LGD, the same interval methods. | Prescribed. | CONFIRMED |
| 7.2 | **Common random numbers.** Every run uses Step 5's spawn key (5, 0), so all of them share the same economies Y and the same idiosyncratic draws ε_i as Steps 5 and 6. | Requested. The curves then differ only through ρ, so they are smooth and the ratios between points are precise (paired intervals). | CONFIRMED |
| 7.3 | **Extension: the same grid in Step 6's six-sector model**, with C unchanged and the common ρ as each loan's loading on its own sector factor. It is labelled "our extension" wherever it appears. | Requested. | CONFIRMED |
| 7.4 | **Grid: 0% to 30% in steps of 2%** (16 points per model, 32 runs). It contains the statement's four values and 16% (for "ρ doubles": 8% → 16%). The 2% steps are used for the break-even and to draw the curve. Break-even and the "equivalent common ρ" are linear interpolations between adjacent grid points. | 16% is on the grid, so neither doubling ratio needs interpolation. A 2% step leaves an interpolation error well below the Monte Carlo interval of the break-even (±0.2–0.4 pp). | PROPOSED |
| 7.5 | **Intervals.**<br>• For each run: the methods of Step 5.<br>• **One paired bootstrap** over all 32 runs plus the Basel-ρ runs of Steps 5 and 6: 1,000 resamples, stream (7, 1).<br>• It gives the ES and EC intervals, the intervals of the doubling ratios, the break-even ρ (interpolated in each resample) and the equivalent common ρ. | All runs are on the same scenarios, so one set of resample indices serves all of them, and ratios and crossings get correct intervals. | PROPOSED |
| 7.6 | **Basel-ρ reference points.** Step 5 (EUR 47.86 M) and Step 6 (EUR 35.43 M) are plotted at the EAD-weighted mean Basel ρ of the book, **20.4%** (simple mean 20.3%). We also report the common ρ that gives the same EC: **18.4%** for Step 5 and **18.1%** for Step 6. | The EAD-weighted mean is the plain summary of "the ρ the book has". The equivalent ρ is lower, because Basel gives the high-PD loans (most of EL) the lowest ρ; the EL-weighted mean ρ is 16.1%. | PROPOSED |
| 7.7 | **References on the chart:** the Board budget (EUR 40 M) and the Step 3 regulatory capital (EUR 63.5 M), which uses floored PDs and a maturity adjustment, i.e. a different basis. Also shown: the analytic ASRF EC for each common ρ (one factor, infinitely granular). | As requested. The analytic curve shows how much of the Monte Carlo EC is name concentration (see observations). | PROPOSED |
| 7.8 | **Extra: which input matters most (analytic).** The analytic ASRF EC of the actual book with one input halved or doubled and the others unchanged. Basel ρ is held at its base value when PD changes. Results: PD × 2 → EC × 1.51; LGD × 2 → × 2.00; ρ × 2 → × 2.21. | Not in the brief. It supports the "most dangerous number" answer with a like-for-like comparison, and costs no simulation. | PROPOSED (keep or drop) |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 7.E1 | **`simulation.simulate_many`.** It runs several factor models on the same random numbers in one pass. The idiosyncratic draws (most of the cost) are made once per block; each model draws its factors from copies of the same streams. Only the total loss is kept. **Each row is bit-identical to a separate `simulate` call** (unit-tested). `ENGINE_VERSION` is unchanged. | 32 runs × 1 M years in 373 s, against about 750 s for separate runs. Using threads did not help: the work is memory-bound. |
| 7.E2 | **Cache** `outputs/cache/step07_common_rho.npz`: total losses only, 32 × 1 M float64, about 256 MB, git-ignored and keyed as in 5.E3. The Basel-ρ runs come from the Step 5 and Step 6 caches. `--force-simulation` re-simulates the grid only, not those runs, because Steps 5 and 6 already re-simulate them in a full run. | Step 7 takes about 2.5 min when the cache is reused (the paired bootstrap over 34 series, about 2 min, is memory-bound) and about 8.5 min cold. |
| 7.E3 | **Paired bootstrap:** the resample counts are converted to float64 once per resample, so each series' EL is a BLAS dot product. The results are bit-identical; Step 6's outputs are unchanged. | About 4× faster per series. |

### Observations to carry into later steps (no decision taken yet)

- **The budget holds only at low correlations.** With one factor, EC stays within EUR 40 M only if the common ρ is below 14.6% [14.4%, 14.8%], well below the book's Basel ρ (EAD-weighted 20.4%; equivalent common ρ 18.4%). With six sectors the limit is 21.7% [21.2%, 21.9%], about 3.6 pp above the equivalent common ρ of Step 6 (18.1%).
- **Name concentration damps the doubling ratio.** At ρ = 0 the simulated EC is still EUR 18.6 M, which is pure name concentration (the six large loans); it does not grow with ρ. The analytic, infinitely granular EC has no such floor, so its doubling ratios are higher: 1.89× and 1.99×, against 1.53× and 1.74× simulated. As ρ grows, correlation dominates: the gap between the simulated and analytic EC narrows from EUR 6.5 M at ρ = 12% to EUR 3.4 M at 30%.
- **EL does not move:** EUR 4.494–4.507 M across all 32 runs, every one within its 95% interval of the analytic EUR 4.498 M (largest deviation 1.2 standard errors).

## Step 8 — Concentration and who uses the cushion

**Headline:** Real Estate and Energy use more of the cushion than their size suggests. Base model: the six-sector simulation of Step 6 (1,000,000 years). Tail: the 1,000 years above VaR 99.9%. Shares in %, EC in EUR M, 95% bootstrap intervals in brackets.

| Sector | EAD share | EL share | EC share | EC (VaR − EL) | EC share / EAD share |
|---|---|---|---|---|---|
| Real Estate | 27.1 | 38.5 | 36.7 [35.5, 37.8] | 12.99 [12.56, 13.40] | 1.35 |
| Energy | 20.1 | 9.6 | 23.0 [21.9, 24.2] | 8.15 [7.72, 8.58] | 1.14 |
| Retail | 13.6 | 18.1 | 14.6 [13.9, 15.3] | 5.17 [4.90, 5.44] | 1.07 |
| Manufacturing | 18.1 | 17.1 | 15.1 [14.5, 15.8] | 5.36 [5.11, 5.61] | 0.84 |
| Transport | 11.5 | 11.3 | 7.7 [7.3, 8.0] | 2.73 [2.60, 2.85] | 0.67 |
| Technology | 9.6 | 5.5 | 2.9 [2.8, 3.1] | 1.04 [0.97, 1.11] | 0.31 |
| **Portfolio** | 100 | 100 | 100 | **35.43** | 1 |

Concentration (Step 1 functions): borrower HHI 0.0063, effective number 159 (out of 1,206 loans); sector HHI 0.1875, effective number 5.3 (out of 6).

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 8.1 | **Base model: Step 6 (six correlated sector factors)**, using the cached 1,000,000 scenarios. There is no new simulation. | Requested. It is the model whose EC (EUR 35.4 M) the bank reports. | CONFIRMED |
| 8.2 | **Tail = the years with total loss ≥ VaR 99.9%**, 1,000 years. When several years have a loss equal to VaR (an atom), they get the weight that makes the tail exactly 0.1% (Acerbi–Tasche), so the allocation reproduces Step 6's ES exactly. | Statement (b). The atom split makes the shares add up to ES exactly, not approximately. | CONFIRMED |
| 8.3 | **A sector's share of the cushion = its share of the average tail loss:** share_s = E[L_s \| L ≥ VaR] / E[L \| L ≥ VaR]. This is the Euler allocation of ES. | Statement (b). | CONFIRMED |
| 8.4 | **Three sector capitals, reported side by side:**<br>• **Statement version:** share_s × (ES − EL), which sums to EUR 42.71 M.<br>• **Headline version:** share_s × (VaR − EL), which sums to **EUR 35.43 M, the EC of Step 6**. **Step 9 uses this one**; it is saved in `step08_sector_capital.csv`.<br>• **Euler ES contribution:** E[L_s \| L ≥ VaR] − EL_s, which also sums to ES − EL.<br>The first two use the same shares and differ only in the total. The third subtracts each sector's own EL rather than a share of the total EL, so it moves capital towards sectors whose tail loss is high relative to their EL (Energy 10.43 vs 9.83). | Requested. The headline version keeps Step 9's RAROC consistent with the EC the bank reports. | CONFIRMED (headline for Step 9) |
| 8.5 | **Sector and loan EL are simulated** (average loss in the 1,000,000 years), not analytic. They sum to the simulated EL (EUR 4.497 M), which is the EL in VaR − EL and ES − EL. | All the allocations then add up exactly. The difference from the analytic EL is 0.001 M. | PROPOSED |
| 8.6 | **Intervals: one paired bootstrap**, with 1,000 resamples and stream (8, 1). The same resample indices are used for both models, both tail sizes, and every sector, grade, loan and group. It gives intervals for the shares and for the headline EC. | All the numbers come from the same scenarios. Pairing keeps the intervals of differences (e.g. 0.1% vs 0.5%) and of sums (e.g. the six large loans) consistent. | PROPOSED |
| 8.7 | **Robustness: the worst 0.5% (5,000 years).** Shares move by at most 1.2 pp. Real Estate, Retail and Energy stay above ×1, and the other three stay below. Retail (×1.11) moves just above Energy (×1.08). The intervals at 0.1% are about ±1 pp, so 300,000 years were not needed. | Requested. The statement allows either 300k years or the worst 0.5% if the numbers look noisy. | PROPOSED |
| 8.8 | **Comparison: the one-factor model of Step 5** (EC EUR 47.86 M), with the same allocation. It is labelled as a comparison, not the base. | Requested. It shows what the sector correlations change. | PROPOSED |
| 8.9 | **Loan-level allocation.** The loan losses in each tail year are not stored (1,206 × 1 M), so they are re-generated from the seed for the 5,105 years that any bootstrap resample can need. The replayed total losses must equal the cached ones exactly, or the step fails. | It allows the extra analyses (large loans, top loans, grades) on the base model, exactly and at low cost (22 s, then cached). | PROPOSED |
| 8.10 | **Grade comparison with Step 3.** The regulatory capital shares come from Step 3, with floored PDs and the maturity adjustment. That basis differs from the EC's, so only the shares are compared, not EUR amounts. | It connects to Step 3's observation that grades 5–7 hold 77% of EL. | PROPOSED |
| 8.11 | **Drivers, by sector:**<br>• EAD-weighted PD, LGD and Basel ρ;<br>• the share of the sector's EAD in large loans (EAD ≥ EUR 20 M) and in grades 5–7;<br>• the mean correlation with the other five sectors;<br>• the mean sector factor in the 1,000 tail years;<br>• the split of each sector's EC into its large loans and the rest. | Requested ("why the over-users over-use"). The split shows which over-use comes from single names and which from the sector itself. | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 8.E1 | **`allocation.py` (new).** `tail_weights` returns the weights q of the tail (they sum to 1 and give ES = q·L). The allocation is then q·L_c for any components: sectors, grades or loans. It handles scenario weights and repeated scenarios. `bootstrap_tail_weights` returns the resample weights on the top-M scenarios, using the same shortcut as Step 5's bootstrap. | One definition of the tail for every level of the allocation; unit-tested against `risk_measures` (VaR, ES and the bootstrap). |
| 8.E2 | **`simulation._default_blocks` and `replay_defaults`.** The block loop of `simulate` was moved, unchanged, into a generator. `replay_defaults` uses it to return the loan default indicators of chosen scenarios. **`simulate` is bit-identical** (checked on the Step 5 and Step 6 caches), and `ENGINE_VERSION` is unchanged. | The replay goes through the same code as the simulation, so it cannot drift from it. |
| 8.E3 | **Cache `outputs/cache/step08_tail_defaults.npz`** (bit-packed, 0.8 MB, git-ignored). Its key is a hash of the simulation key and the scenario list, so a new simulation invalidates it. | The step takes about 50 s when the cache is reused. |

### Observations to carry into later steps (no decision taken yet)

- **Only Real Estate over-uses because of what it is.**
  - Real Estate has the highest PD (1.69%, EAD-weighted), 44% of its EAD in grades 5–7, the highest correlation with the other sectors (0.60) and the worst sector factor in tail years (−2.66 on average).
  - Even without its two large loans, it uses ×1.07 its EAD share.
- **Energy and Retail over-use because of single names.**
  - Energy's two large loans (P0093 and P1138, 6.6% of EAD) take 16.0% of the EC. The rest of Energy uses ×0.52 its size.
  - Retail without P1045 uses ×0.83.
- **The six large loans** are 16.5% of EAD and 12.0% of EL, but take **38.5% of the EC** [37.4%, 39.6%], i.e. EUR 13.6 M. That is the same share as in Step 6.
  - P0678 alone (Real Estate, grade 5, EUR 34 M) takes 10.2% of the EC.
- **With one factor the cushion is spread more evenly.** Real Estate falls to 31.4% and Technology rises to 5.8%. Retail becomes the top over-user (×1.22) and Energy drops below ×1 (×0.97). The sector correlations are what concentrate the cushion in Real Estate and Energy.
- **Grades:** grades 5–7 hold 76.6% of EL but 51.3% of EC (and 44.5% of the Step 3 regulatory capital). EC is concentrated in grades 4–5 (58.9%). EL is a cost to price; EC is a cushion against rare joint losses, and it sits where exposure and correlation meet.

## Step 9 — Are we paid enough? (RAROC)

**Headline:** RAROC = net income / capital, by sector, against the 15% hurdle. EUR M; RAROC in %; spreads in bps; 95% intervals from the economic capital's interval (Step 8).

| Sector | EAD | Avg spread | Net income | EC (VaR − EL) | Reg. capital | RAROC econ [95% CI] | RAROC econ (ES − EL) | RAROC reg | Spread for 15%, reg (change) | Spread for 15%, econ (change) | Action |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Technology | 98.8 | 132.8 | 0.72 | 1.04 | 4.54 | 69.2 [65.0, 74.1] | 57.4 | **15.9** | 128.7 (−4.1) | 75.6 (−57.2) | **Grow** |
| Transport | 118.8 | 166.2 | 1.05 | 2.73 | 7.16 | 38.5 [36.7, 40.4] | 31.9 | 14.6 | 168.4 (+2.2) | 112.4 (−53.8) | Hold |
| Real Estate | 279.3 | 190.8 | 2.62 | 12.99 | 18.81 | 20.2 [19.6, 20.9] | 16.7 | 13.9 | 198.0 (+7.2) | 166.7 (−24.1) | Hold |
| Manufacturing | 186.6 | 162.5 | 1.61 | 5.36 | 11.84 | 30.1 [28.7, 31.5] | 25.0 | 13.6 | 171.3 (+8.8) | 119.2 (−43.3) | Hold |
| Retail | 140.2 | 189.8 | 1.35 | 5.17 | 10.32 | 26.2 [24.9, 27.6] | 21.7 | 13.1 | 203.7 (+13.9) | 148.5 (−41.3) | Hold |
| Energy | 207.8 | 124.1 | 1.42 | 8.15 | 10.86 | 17.4 [16.6, 18.4] | **14.5** | 13.1 | 134.1 (+10.0) | 114.5 (−9.6) | Hold |
| **Portfolio** | 1,031.5 | 163.7 | **8.78** | **35.43** | **63.55** | **24.8** [24.5, 25.1] | 20.5 | **13.8** | 171.0 (+7.3) | 130.1 (−33.6) | (Hold) |

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 9.1 | **Net income** = spread × EAD − EL − 0.35% × EAD per loan, before capital and taxes: Step 2's `economics.net_income`, unchanged. EL uses the bank's estimated PDs (analytic, EUR 4.498 M). | Statement and brief. | CONFIRMED |
| 9.2 | **Economic capital = the headline Step 8 allocation**, share × (VaR 99.9% − EL), which sums to the EUR 35.4 M of Step 6. It is read from `step08_sector_capital.csv`. The statement's ES − EL allocation (EUR 42.7 M) is a secondary column. | Brief. RAROC is then measured on the capital the bank reports. | CONFIRMED |
| 9.3 | **Regulatory capital = the Step 3 headline**: IRB with a PD floor of 0.05% and maturity bounded to [1, 5] years; EUR 63.5 M in total. | Brief. | CONFIRMED |
| 9.4 | **Action rule, applied in this order:**<br>(1) RAROC on EC < 15% → **Reprice and reduce limits**;<br>(2) RAROC on regulatory capital ≥ 15% → **Grow**;<br>(3) repricing to the regulatory hurdle ≤ 15 bps → **Hold**;<br>(4) otherwise → **Reprice**, to the regulatory-hurdle spread.<br>Regulatory capital is binding, so it drives the action; economic capital qualifies it. Both thresholds are inclusive: exactly 15% meets the hurdle, and exactly 15 bps is a Hold. | The brief's rule. Its list leaves one case open: regulatory RAROC ≥ 15% but economic RAROC < 15%. We check the economic test first, because a line that destroys value on the bank's own risk measure should not be grown. **No sector, grade or large loan falls in that case**, so no result depends on the order. | TO CONFIRM (order of rules 1 and 2) |
| 9.5 | **Hurdle spread** spread*_s = (EL_s + 0.35% EAD_s + 15% Capital_s) / EAD_s, on each capital. **Current spread** = the EAD-weighted average spread. The change in bps = spread* − current = (15% Capital − NI) / EAD. Adding that change to every loan of the sector gives exactly 15% (tested). | Brief. The EAD-weighted average is the one consistent with spread income = spread × EAD. | CONFIRMED |
| 9.6 | **Robustness of the actions.** Each action is recomputed with the EC at both ends of its 95% interval (Step 8's paired bootstrap for sectors; Step 6 for the portfolio). **All six actions are unchanged.** With the statement's ES − EL allocation, **Energy's RAROC on EC falls to 14.5%**, and the rule would give *Reprice and reduce limits*. This is shown as a separate column (`action_with_es_minus_el_ec`). | Brief. EC enters the rule only through "RAROC on EC < 15%", so checking both ends of the interval is enough. | PROPOSED |
| 9.7 | **Grades:** the same table and rule, with EC by grade from Step 8 (headline, no interval). Grades are not business lines, so their actions are a pricing signal, not limits. | Brief (additional analysis 1). Step 8 saved share intervals by grade, but not EUR intervals. | PROPOSED |
| 9.8 | **Large loans:** each loan's EC is its Step 8 Euler contribution to VaR − EL (saved to EUR 1,000). The "rest of the book" gets the Step 6 total minus the six large loans. The rule is applied to each loan for information. | Brief (additional analysis 2). | PROPOSED |
| 9.9 | **Pricing gap against exits.**<br>• **Repricing:** the income gap of each sector below 15% on regulatory capital, max(15% Reg − NI, 0).<br>• **Exit:** drop loans, lowest regulatory RAROC first, until the sector's remaining book reaches 15%.<br>• **Economic profit** = NI − 15% × Reg, the value added over the hurdle.<br>• Only regulatory capital is used here: it is additive across loans, so the totals after an exit are exact. EC after an exit is not recomputed; it would need a new allocation.<br>• A proportional cut of a sector would not change its RAROC: income and capital fall together. | Brief (additional analysis 3: "reducing exposure instead"). | PROPOSED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 9.E1 | **`raroc.py` (new):** `raroc`, `required_spread_bps`, `repricing_bps`, `income_gap`, `action` / `actions` (rule 9.4), `target_spread_bps`, `exit_to_hurdle` and `raroc_frame`. All unit-tested. | One definition of the RAROC tools, reusable in Step 10 (stress). |
| 9.E2 | **`reporting.read_table`** reads a saved table back in EUR (`*_eur_m` → `*_eur`). `step08_allocation.load_sector_capital` now uses it; the result is unchanged. | One reader for every table a later step consumes. |
| 9.E3 | **Step 9 reads the Step 6 and Step 8 tables in `outputs/tables`.** It runs no simulation and takes about 3 s. It **fails loudly** if a table is missing, or if the saved capitals do not add up: sectors and grades vs the Step 6 EC within EUR 5,000, loans within EUR 0.1 M (rounding of 1,206 values), ES − EL vs the Step 8 total. | `pipeline.py` runs Step 8 before Step 9, so the tables are always current in a full run. |

### Observations to carry into later steps (no decision taken yet)

- **The two measures send opposite messages.**
  - On regulatory capital, the book earns 13.8%. Five sectors are 2–14 bps short of 15%; only Technology clears it.
  - On economic capital, the book earns 24.8%, and every sector would still meet 15% with spreads 10–57 bps lower.
  - The reason is that EC is 56% of regulatory capital overall, from 23% (Technology) to 75% (Energy). The cushion the bank's own model says it needs is much smaller than the one the regulator requires, and the ratio between them varies by sector.
- **Energy and Real Estate are the weak sectors on economic capital** (17.4% and 20.2%). This is the Step 8 over-use, priced. Energy also has the lowest spread in the book (124 bps). With the ES − EL allocation, Energy falls below 15%.
- **The large loans destroy value on both measures.**
  - Together they earn 11.9% on regulatory and 11.3% on economic capital.
  - For four of the six, EC is above regulatory capital (×1.03–1.31): name concentration, which Basel ignores.
  - P1138 (9.2% / 8.7%) and P0093 (11.6% / 8.8%) need about +57 bps and +48 bps to reach 15% on EC.
  - Without them, the rest of the book earns 14.3% on regulatory capital and 33.2% on EC.
- **Grades 5–7 are underpriced on regulatory capital** (+22, +70 and +141 bps). **Grades 6–7 are underpriced even on EC** (14.5% and 7.0%). Grades 1–3 clear 15% on both measures.
- **Closing the regulatory gap:**
  - Repricing the five sectors below 15% needs **EUR 0.80 M** more net income a year (+8.5 bps on EUR 933 M).
  - The exit alternative drops 87 loans (EUR 90.5 M, 9.7% of those sectors' EAD), 75 of them in grades 6–7, plus P1138. It forgoes EUR 0.67 M of net income and frees EUR 10.1 M of regulatory capital.
  - Both bring economic profit to about zero; the exit leaves slightly more (+EUR 0.05 M), but on a smaller book.

## Step 10 — Stress test, real-world check and memo

**Headline (a):** the Step 6 model with every PD multiplied by k, on the same random numbers. EUR M, 95% intervals in brackets. P = probability that the annual loss exceeds the EUR 40 M budget plus the baseline EL (EUR 44.5 M in total).

| k | EL | VaR 99.9% | ES 99.9% | EC | EC / budget | P(L > 40 M + EL) | Regulatory capital |
|---|---|---|---|---|---|---|---|
| 1 | 4.50 | 39.92 [39.44, 40.29] | 47.21 | **35.43** [34.94, 35.78] | 89% | 0.050% [0.046, 0.055] | 63.5 |
| 1.5 | 6.75 | 50.58 [50.13, 51.22] | 59.37 | **43.83** [43.39, 44.52] | 110% | 0.205% [0.196, 0.214] | 73.2 |
| 2 | 8.99 | 60.17 [59.59, 60.83] | 70.16 | **51.18** [50.59, 51.83] | 128% | **0.519%** [0.505, 0.534] | 80.4 |
| 3 | 13.49 | 76.52 [75.78, 77.16] | 87.96 | **63.03** [62.28, 63.67] | 158% | 1.851% [1.825, 1.878] | 91.2 |

**Reverse stress test:**
- EC reaches EUR 40 M at **k* = 1.26** [1.23, 1.29], i.e. PDs 26% higher.
- P reaches the 0.1% target at **k* = 1.21** [1.18, 1.23], i.e. PDs 21% higher.

**Headline (b):** Banco Santander, *Q2 2026 Pillar 3 Disclosures Report* (data at 30 June 2026), **page 53**, table **"CR6 - FIRB approach - Credit risk exposures by exposure class and PD range"**, rows **"Corporates - Other"**.

| | Meridian (Step 3 regulatory basis) | Santander, non-defaulted | Santander, as reported |
|---|---|---|---|
| Average PD | 1.09% | 1.52% | 3.46% |
| Average LGD | 40.96% | 35.34% | 35.38% |
| Average maturity | 3.56 years | 2 years | 2 years |
| RWA density | **77.0%** | **49.0%** | 48.0% |

Meridian's density recomputed with Santander's inputs:
- with Santander's LGD: 66.9% (−10.1 pp);
- with Santander's maturity: 61.7% (−15.3 pp);
- with both: **53.7%** (−23.3 pp, **83% of the gap**).

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 10.1 | **Stress model = Step 6** (six sectors, Gaussian copula), 1,000,000 years. It uses Step 6's random stream (5, 0) with **common random numbers**: the same economies and idiosyncratic draws for every k; only the default thresholds Φ⁻¹(PD) move. The run with k = 1 is checked to equal Step 6's simulation bit for bit, or the step fails. | Brief. All differences between k are due to the stress alone, and in every simulated year a stressed book loses at least as much as the baseline (tested). | CONFIRMED |
| 10.2 | **Stressed PD = min(k × PD, 99.9%)**, with k ∈ {1, 1.5, 2, 3}. No loan reaches the cap: the highest PD is 10%, i.e. 30% at k = 3. | Statement. | CONFIRMED |
| 10.3 | **Each loan keeps its baseline ρ**, computed from the unstressed PD. As a sensitivity, ρ recomputed from the stressed PD would lower EC by 4.4% (k = 1.5), 7.6% (k = 2) and 11.9% (k = 3), because the Basel formula gives higher PDs a lower ρ. | Brief. Lower correlation in a downturn would be economically perverse; the sensitivity shows that the choice is the prudent one. | CONFIRMED |
| 10.4 | **Exceedance probability** P(L > EUR 40 M + baseline EL), with the baseline simulated EL of EUR 4.497 M; it is the budget the Board approved on top of today's EL. P(L > EUR 40 M + stressed EL) is a second column. The interval is the **exact binomial (Clopper–Pearson)** interval. | Brief. Clopper–Pearson never under-covers, also for probabilities near zero. At 1,000,000 years it is practically the normal interval. | PROPOSED |
| 10.5 | **Intervals:**<br>• EL: ± 1.96 standard errors;<br>• VaR: order statistics, as in Step 5;<br>• ES, EC and the reverse-stress k*: **one paired bootstrap** over all 16 runs, 1,000 resamples, stream (10, 1). | Same methods as Steps 5–7. Pairing gives consistent intervals for the curve and its crossings. | PROPOSED |
| 10.6 | **Reverse stress test** on the grid k = 1.0 to 2.0 in steps of 0.1, plus 2.5 and 3.0, by linear interpolation.<br>• Target (i): EC = EUR 40 M.<br>• Target (ii): P = 0.1%. It is computed as VaR = EUR 40 M + baseline EL, which is exactly equivalent for the empirical distribution (tested). Interpolating the probability curve directly gives the same 1.21.<br>• Target (i) is the same as P(L > EUR 40 M + *stressed* EL) = 0.1%. | Brief. 100% of the bootstrap resamples cross the target inside the grid. | PROPOSED |
| 10.7 | **Regulatory capital under stress:** the Step 3 headline formula (PD floor 0.05%, maturity in [1, 5] years) with the stressed PDs. It is shown for context only. | Brief. It rises less than EC (×1.27 at k = 2, against ×1.44), because the Basel formula lowers ρ as PD rises. | PROPOSED |
| 10.8 | **Santander source and figures.**<br>• I checked the brief's first reading in the PDF: EAD EUR 159,894 M, PD 3.46%, LGD 35.38%, RWA density 47.99%, as reported.<br>• Two corrections: the maturity is printed as a whole number ("2", not "2.00"), and the table title has no "EU" prefix.<br>• The table has **no non-defaulted subtotal**, so it is computed from the seven PD bands below 100%: EAD EUR 156,744 M, **PD 1.52%**, LGD 35.34%. The RWA of defaulted exposures is shown as "—", so all EUR 76,730 M of RWA is in the non-defaulted bands: **density 48.95%**.<br>• The rows are stored in `data/external/` with their provenance (README) and checked when loaded: the bands add up to the subtotal and the RW column equals RWA / EAD, within the report's rounding. | Brief. Our book has no defaulted loans, and including defaults would triple the average PD. | CONFIRMED (source); PROPOSED (non-defaulted computation) |
| 10.9 | **Meridian comparison basis: Step 3 headline**, i.e. PD floored at 0.05% and maturity bounded to [1, 5] years. This is the basis on which a regulator would see the book. The raw inputs are shown alongside: PD 1.088%, maturity 3.83 years. | Like for like with Santander's regulatory figures. | PROPOSED |
| 10.10 | **Counterfactual densities:** every Meridian loan gets Santander's average LGD (35.34%) and/or maturity (2 years), and the Step 3 formula is recomputed. Because Santander's maturity is printed as a whole number, maturities of 1.5 and 2.5 years are also shown: with both inputs the density is then 49.5% and 57.9%. | Brief. Setting the inputs equal, not scaling them, is the literal "with Santander's average". | PROPOSED |
| 10.11 | **Extra: formula check on Santander's bands.** Our IRB formula applied to each band's average PD, LGD and maturity gives a 52.8% density, against 49.0% reported (+3.8 pp). The gap is in the high-PD bands. | It shows how much of the remaining gap (4.7 pp after LGD and maturity) is not about Meridian's inputs at all. | PROPOSED (keep or drop) |
| 10.12 | **Memo** `report/memo_committee.md`: one page, plain English, for the CFO / Risk Committee. **It is a draft**; Step 11 (fat tails) may change the headline. No PDF: the toolchain has no Markdown-to-PDF converter (no pandoc), and adding one was out of scope. | Brief. | UPDATED in Step 11 (11.17) |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 10.E1 | **`simulation._total_losses`**, a shared core: each (factor model, PD vector) variant gets the same random numbers. The idiosyncratic draws are made once per block, the latent variables once per factor model, and each variant only moves the threshold.<br>• `simulate_many` (Step 7) now calls it, with an unchanged key, bit-identical rows and the Step 7 cache reused.<br>• New `simulate_variants` and `simulate_variants_cached`: each row equals a separate `simulate` call bit for bit (tested). | 16 stress runs × 1 M years in about 130 s, against about 7 minutes for separate runs. |
| 10.E2 | **`risk_measures.binomial_interval`** (Clopper–Pearson) and **`exceedance_probability`**. | Reusable in Step 11. |
| 10.E3 | **Cache** `outputs/cache/step10_stress.npz`: total losses only, 16 × 1 M float64, about 128 MB, git-ignored. | A warm Step 10 takes about 70 s, mostly the paired bootstrap. |
| 10.E4 | **`data/external/`** holds public, version-controlled reference data (unlike `data/raw/`), with a README giving the source, page, table, rows and access date. | Reproducible and citable. |

### Observations to carry into Step 11 (no decision taken yet)

- **The EUR 40 M budget holds today, but with a thin margin.**
  - EC is EUR 35.4 M, 89% of the budget, and P(L > EUR 44.5 M) is 0.05%, about 1 year in 2,000.
  - Default rates 21–26% above our estimates use up the margin. That is a much milder deterioration than the statement's scenarios of PD × 2 and × 3.
- **If defaults double, the bank is not safe on the Board's own terms.**
  - EC rises to EUR 51.2 M, 28% above the budget.
  - The budget is then beaten about 1 year in 190, five times the 1-in-1,000 target.
  - The regulatory capital (EUR 80.4 M) would still cover the 1-in-1,000 loss (VaR − EL = EUR 51.2 M).
- **Meridian's RWA density (77%) is well above Santander's (49%)** on a lower average PD. Most of the gap (83%) comes from Meridian's longer maturities (3.6 vs 2 years) and higher LGDs (41% vs 35%). The rest is consistent with features we do not model:
  - the reduced correlation Basel allows for small and medium-sized companies;
  - the spread of PDs within each band.
- **Limits of the comparison:**
  - Santander's book is 150 times larger and spread across many countries;
  - F-IRB LGDs are set by the regulator (40–45% before collateral), not estimated;
  - Meridian's book is synthetic.

---

## Step 11 — Extension: Student-t copula and importance sampling

**Headline:** t copula with ν = 8 on the Step 6 model, importance sampling, 1,000,000 years. EUR M, 95% intervals in brackets. P = P(L > EUR 40 M + baseline EL = EUR 44.5 M).

| Model | EL | VaR 99.9% | ES 99.9% | EC | P | EC / budget |
|---|---|---|---|---|---|---|
| **t ν = 8, six sectors (IS)** | 4.50 | 92.41 [92.25, 92.58] | 117.52 [117.38, 117.67] | **87.91** [87.75, 88.08] | **0.911%** [0.904, 0.918] | 220% |
| t ν = 8, six sectors (plain, check) | 4.51 | 91.68 [90.43, 93.40] | 116.34 | 87.18 [85.93, 88.90] | 0.907% | 218% |
| Gaussian, six sectors (Step 6) | 4.50 | 39.92 [39.44, 40.29] | 47.21 | 35.43 [34.94, 35.79] | 0.050% | 89% |
| t ν = 8, one factor (IS) | 4.51 | 107.31 | 138.43 | 102.80 [102.60, 102.99] | 1.114% | 257% |
| Gaussian, one factor (Step 5) | 4.50 | 52.37 | 63.86 | 47.86 | 0.209% | 120% |

**ν sensitivity** (plain, same random numbers): EC = 127.8 (ν = 4), 102.6 (6), 87.2 (8), 71.4 (12), 56.7 (20), 43.7 (50), 39.5 (100), 37.4 (200), 35.4 (∞). **Break-even ν = 88.8 [81.1, 101.7]** for EC = EUR 40 M; the same for P = 0.1%.

| # | Decision / assumption | Rationale | Status |
|---|---|---|---|
| 11.1 | **ν = 8 is the central value. It is an assumption, not an estimate.** The answer is shown on the grid ν ∈ {4, 6, 8, 12, 20, 50, ∞}. | Brief. Estimating ν needs long series of joint defaults, which the case does not provide. Values between 4 and 12 are common in the literature on equity and credit-spread dependence. | CONFIRMED |
| 11.2 | **The grid is extended with ν = 100 and 200** (flagged `in_statement_grid = False`). | The break-even ν (89) lies above 50, the largest value in the brief. Without the extension it could only be extrapolated. | CONFIRMED |
| 11.3 | **Model:** the Step 6 model with A_i = √W X_i, W = ν / V, V ~ χ²_ν, one V per year shared by all loans; default iff A_i < t_ν⁻¹(PD_i). Same C, ρ_i, PDs and LGD. | Brief. Keeps each PD exactly, and ν = ∞ is Step 6. Tests: default rate = PD on a test book; ν = 10⁶ gives the Gaussian losses; V/ν has the χ²_ν/ν law (KS test). On the real book: default rate per grade and per loan = PD (`step11_pd_check`). | CONFIRMED |
| 11.4 | **Common random numbers across ν:** Step 6's stream (5, 0) for u and ε (unused mixing sub-stream for V). V = F⁻¹_{χ²_ν}(U), with one uniform U per year shared by every ν, so V is comonotone across ν. | Brief ("if practical"). Inversion makes it exact. The Gaussian path is unchanged: Steps 5–10 outputs are byte-identical (hash check). | CONFIRMED |
| 11.5 | **One-factor t (ν = 8)** on the Step 5 model, with its own IS design, for comparison with Step 5. | Brief. | CONFIRMED |
| 11.6 | **IS proposal: defensive mixture.** In each block, a fixed share π = 80% of the years (evenly spread rows) is drawn from the proposal: u ~ N(μ, I) and V scaled by s. The other 20% are drawn from the true model. Weight LR = 1 / ((1 − π) + π r), with r = exp(μᵀu − ½μᵀμ) · s^(−ν/2) exp(−V(1 − s)/(2s)), bounded by 1/(1 − π) = 5. No IS on ε. | A pure shift (the brief's formula, π = 1) gave an effective sample size of 33 out of 50,000 on the Gaussian six-factor model, and for the t copula it requires s > 0.5, which cannot reach panic years. The mixture (Hesterberg 1995; Owen and Zhou 2000) bounds the weights. With π = 1 and s = 1 the weight is the brief's exp(−μᵀu + ½μᵀμ) (tested). | CONFIRMED |
| 11.7 | **IS design (principled μ and s).**<br>• Target x = VaR 99.9% from a plain pilot of 100,000 years, stream (11, 0).<br>• Design point: minimise ½\|u\|² + V/2 − (ν/2 − 1) log V (minus the log-density) subject to E[L \| u, V] ≥ x, with the exact conditional expected loss (SLSQP).<br>• s = V* / (ν − 2): the mode of the tilted χ² is the design point.<br>• μ = c u*, with c ∈ {0.6, …, 1.2} chosen on a second pilot (25,000 years, stream (11, 1)) by the minimum relative variance of P(L > x).<br>• Values rounded to 4 decimals and cached in `step11_designs.json`. | The standard large-deviations choice for portfolio credit risk (Glasserman and Li 2005; Kang and Shahabuddin 2005 for the t copula). The pilot only picks c, so the sampler does not depend on the main run. Chosen: t six-sector c = 1.1, \|μ\| = 1.64, s = 0.184; Gaussian c = 0.8, \|μ\| = 2.81; t one-factor c = 1.2, s = 0.214. | CONFIRMED |
| 11.8 | **Self-normalised estimators**: w_k = LR_k / Σ LR_j. EL, VaR, ES, P and Euler contributions use the weighted formulas of Steps 5–8 unchanged. | Brief ("normalised as required"). The weights sum to one exactly, so a VaR is a quantile of a proper distribution. The mean LR is reported as a check (1.0001, 1.0009, 0.9999). | CONFIRMED |
| 11.9 | **Intervals: asymptotic, valid for weights**, for all Step 11 runs (plain and IS):<br>• EL: ± 1.96 SE (delta method for the ratio estimator);<br>• VaR: inversion of the weighted CDF, F̂(VaR) ± 1.96 √(Σ w² (1{L ≤ VaR} − α)²);<br>• ES: influence function ψ = VaR + (L − VaR)⁺/(1 − α) − ES (Hong and Liu 2009);<br>• EC: VaR interval, with the EL error added in quadrature;<br>• P: Clopper–Pearson (plain), delta method (IS). | A weighted bootstrap of 1,000 resamples over IS tails of 450,000–780,000 years would take hours. Checked against the bootstrap: t IS VaR [92.27, 92.56] bootstrap vs [92.25, 92.58]; for Step 6 the asymptotic VaR interval [39.44, 40.29] equals the published one. | CONFIRMED |
| 11.10 | **Bootstraps where intervals are needed for derived quantities:**<br>• ν grid and break-even ν: paired plain bootstrap over the 9 runs, 1,000 resamples;<br>• sector and large-loan Euler shares under t: one-pass weighted bootstrap, **500 resamples**, stream (11, 3). | Same method as Step 7 for the crossing. 500 weighted resamples keep the run at about a minute; the share intervals are already narrow (±0.05 pp). | CONFIRMED |
| 11.11 | **Variance reduction:** 20 independent replications of 50,000 years, plain and IS, stream (11, 2). VRF = ratio of sample variances, 95% interval from F(19, 19); equivalent plain size = VRF × 1,000,000. Second measure: (plain / IS asymptotic interval width)² at 1,000,000 years. **We quote the smaller of the two.** | Brief (repeated runs). At 50,000 years plain Monte Carlo has only 50 tail years, so the replication VRF can overstate the gain at 1 M; the width ratio is independent of that. EC: t ×81–87, Gaussian ×14–36. | CONFIRMED |
| 11.12 | **Validation rule:** IS agrees with plain if \|z\| < 1.96 for EL, VaR, ES, EC and P (both copulas). Result: 9 of 10 agree; the Gaussian P has z = 2.11 (IS 0.0549% vs plain 0.0501%). The replications show no bias (z = −0.66). | With 10 comparisons, one \|z\| > 2 has a probability of about 40% even when unbiased. Reported, not hidden. | CONFIRMED |
| 11.13 | **Exceedance threshold = Step 10's**: EUR 40 M + Step 6 baseline EL = EUR 44.497 M, for every model. | Comparable with Step 10; EL is the same under every copula (11.3). | CONFIRMED |
| 11.14 | **Business re-run under t** uses the headline IS run, weighted:<br>• Euler by sector: Step 8's headline version (ES contributions scaled to EC = VaR − EL);<br>• RAROC on EC and the actions: Step 9's rules and net income, unchanged;<br>• stress: PD × 2 with baseline ρ (Step 10 method), with the same IS sampler (designed for k = 1). | Brief. Keeping the k = 1 sampler for k = 2 is conservative for precision only (the estimate stays unbiased); the EC interval is ±0.2%. | CONFIRMED |
| 11.15 | **Tail picture:** "tail years" = the 1,000 worst years of the plain runs; "economy" = EAD-weighted average sector factor. | Plain runs give an unweighted picture of what a tail year looks like. | PROPOSED |
| 11.16 | **Reporting the answer as a range**, EUR 35–88 M (Gaussian to t ν = 8), with the break-even ν ≈ 89, rather than replacing the Step 6 headline with the t figure. | ν is an assumption that drives the answer (11.1); a single number would hide that. | CONFIRMED |
| 11.17 | **Memo updated** with the new headline, a one-line rationale for the range and a visible "CHANGED in Step 11" marker on the changed lines. | Brief. | CONFIRMED |

### Engineering

| # | Decision | Rationale |
|---|---|---|
| 11.E1 | **`StudentTCopula(nu)`** implements the existing copula interface (factors and ε delegated to the Gaussian; mixing by χ² inversion on the mixing sub-stream; t thresholds). **`ImportanceSampling(base, factor_shift, mixing_scale, share)`** wraps any copula and returns the log likelihood ratio; the identity sampler returns none, so plain runs are unchanged. | The Step 5 design constraint (swappable copula, per-scenario weights) is used as planned. Tested: identity sampler = plain MC exactly; LR = explicit densities. |
| 11.E2 | **`SimulationResult.mixing`** stores W per year (zeros for Gaussian; old cache files load). | Needed for the tail-years picture. |
| 11.E3 | **`_total_losses` generalised to "systems"**: several (factor model, copula) pairs, each with its own factor and mixing streams, share the idiosyncratic draws; each system has PD variants. New **`simulate_systems`** / **`simulate_systems_cached`** and the **`SystemLosses`** container. `simulate_many` (Step 7) and `simulate_variants` (Step 10) call it with unchanged keys. | 12 systems, 14 variants × 1 M years in one pass (about 220 s). The pass rows are checked to equal the separate full runs bit for bit, or the step fails. Step 7 and 10 caches are reused and their outputs are byte-identical. |
| 11.E4 | **`bc4.importance`**: conditional EL, design point, sampler construction, tuning and weight diagnostics. **`risk_measures`**: `tail_intervals`, `weighted_exceedance_probability`, `effective_sample_size`, weighted paired bootstrap. **`allocation`**: `bootstrap_weighted_tails` (one pass, no S × B matrix). | Reusable; tested on toys with known tail probabilities. |
| 11.E5 | **Cache** (git-ignored): `step11_t8_six_sectors_is.npz`, `step11_t8_six_sectors_plain.npz` (158 MB each), `step11_systems.npz` (208 MB), `step11_replications.npz`, `step11_designs.json`; about 500 MB in total. | Cold Step 11 about 7 minutes; warm about 105 s (mostly the bootstraps). |

### Observations (no decision taken)

- **The budget is model-dependent.** EC is EUR 35.4 M without tail dependence and EUR 87.9 M with ν = 8; the budget holds only for ν above about 89.
- **Tail years differ between the models.** Under t a mild recession (average factor −1.5 against −2.4) plus a large common shock W (median 6.7 in tail years) is enough; only 60 of the 1,000 worst years are shared.
- **Robust:** Real Estate and Energy use the most cushion; Technology has the best and Energy the worst RAROC on EC; EL is unchanged.
- **Changes:** the budget verdict; whether regulatory capital covers the 1-in-1,000 loss (today and at PD × 2); all six sectors fall below the 15% hurdle on EC (portfolio 10.0%); the six large loans' share falls from 38.5% to 22.4% (but their EC rises from EUR 13.6 M to 19.7 M).
- **Stress under t:** PD × 2 gives EC EUR 109.7 M and P = 2.5% (1 year in 40), against EUR 51.2 M and 1 year in 193 in Step 10.
