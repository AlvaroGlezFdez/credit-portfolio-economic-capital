"""Integration tests on the real case data (skipped if data/raw is absent).

The raw CSVs are not version-controlled; these tests run wherever the data
have been placed in ``data/raw`` (see README).
"""

from __future__ import annotations

import pytest

from bc4 import config
from bc4.data import load_data

pytestmark = pytest.mark.skipif(
    not (config.PORTFOLIO_CSV.is_file() and config.CORRELATIONS_CSV.is_file()),
    reason="raw case data not present in data/raw",
)


def test_real_data_loads_and_matches_statement() -> None:
    data = load_data()  # includes checksum verification
    assert data.n_loans == 1206  # statement: 1,206 loans
    assert data.loans["ead"].sum() == pytest.approx(1_031_533_000.0)  # "about EUR 1.03 billion"
    assert list(data.correlations.index) == list(config.SECTOR_ORDER)


def test_step01_runs_without_saving() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from bc4.steps import step01_portfolio

    res = step01_portfolio.run(save=False, close_figures=True)
    assert res.tables["consistency_checks"]["passed"].all()
    headline = res.tables["headline"].set_index("metric")["value"]
    assert headline["Number of loans"] == 1206
    assert headline["Largest sector by EAD"] == "Real Estate"


def test_total_el_reconciles_with_step01() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import pandas as pd

    from bc4.expected_loss import expected_loss
    from bc4.portfolio import portfolio_headline
    from bc4.steps import step02_expected_loss

    data = load_data()
    res = step02_expected_loss.run(data=data, save=False, close_figures=True)
    step2_total_eur = res.tables["el_by_sector"].loc["Portfolio", "el_eur"]
    step1_total_m = portfolio_headline(data.loans).set_index("metric").loc["Total expected loss (sum PD x LGD x EAD)", "value"]
    assert step2_total_eur / config.EUR_PER_MILLION == pytest.approx(step1_total_m, rel=1e-12)
    # independent computation straight from the raw CSV
    raw = pd.read_csv(config.PORTFOLIO_CSV)
    assert step2_total_eur == pytest.approx((raw["pd"] * raw["lgd"] * raw["ead"]).sum(), rel=1e-12)
    assert expected_loss(data.loans).sum() == pytest.approx(step2_total_eur, rel=1e-12)
    headline = res.tables["headline"].set_index("metric")["value"]
    assert headline["Reconciliation difference (Step 2 - Step 1)"] == pytest.approx(0.0, abs=1e-12)


def test_step03_regulatory_capital() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from bc4 import basel as bs
    from bc4.steps import step03_regulatory_capital

    data = load_data()
    res = step03_regulatory_capital.run(data=data, save=False, close_figures=True)
    by_sector = res.tables["capital_by_sector"]
    total = bs.total_capital(data.loans)
    assert by_sector.drop(index="Portfolio")["capital_eur"].sum() == pytest.approx(total)
    assert res.tables["loan_capital"]["capital_eur"].sum() == pytest.approx(total)
    wf = res.tables["reconciliation_waterfall"]["amount_eur"].to_numpy()
    assert wf[:4].sum() == pytest.approx(wf[4])
    # 70 grade-1 loans below the 0.05% floor, 114 loans at 7 years; 3 loans are both (70 + 114 - 3 = 181)
    sc = res.tables["reconciliation_scenarios"]
    assert sc["loans_affected"].tolist() == [0, 70, 114, 181]


def test_step04_vasicek() -> None:
    import matplotlib

    matplotlib.use("Agg")
    from bc4 import basel as bs
    from bc4.steps import step04_vasicek

    data = load_data()
    res = step04_vasicek.run(data=data, save=False, close_figures=True)
    t = res.tables
    s = t["analytic_var"].set_index("key")["amount_eur"]
    by_sector = t["analytic_var_by_sector"]
    assert by_sector.drop(index="Portfolio")["analytic_var_eur"].sum() == pytest.approx(s["analytic_var"])
    assert s["analytic_ec"] == pytest.approx(s["analytic_var"] - s["expected_loss"])
    # EL is Step 2's figure
    assert s["expected_loss"] == pytest.approx(4_498_274.715, abs=0.01)
    # Bridge ends at the Step 3 statement and headline capital
    wf = t["reconciliation_waterfall"]["amount_eur"].to_numpy()
    assert wf[0] == pytest.approx(s["analytic_ec"])
    assert wf[3] == pytest.approx(bs.total_capital(data.loans, bs.STATEMENT))
    assert wf[6] == pytest.approx(bs.total_capital(data.loans, bs.HEADLINE))
    assert t["basel_bracket_check"]["matches"].all()
    # Monte Carlo check: every analytic statistic inside the simulated 95% interval
    mc = t["mc_check"]
    assert mc["analytic_within_ci95"].dropna().all()


def test_step05_monte_carlo_small_run() -> None:
    """Step 5 logic on the real book with 20,000 scenarios (no cache written)."""
    import numpy as np

    from bc4 import risk_measures as rm
    from bc4.steps import step05_monte_carlo as s5

    data = load_data()
    sims, cached = s5.run_simulations(data.loans, write_cache=False, n_scenarios=20_000)
    assert cached == {"actual": False, "granular": False}
    actual, gran = sims["actual"], sims["granular"]
    # the two books share the simulated economies (common random numbers)
    np.testing.assert_array_equal(actual.factors, gran.factors)
    analytic = s5.analytic_reference(data.loans)
    checks = s5.sanity_checks_table(actual, data.loans, analytic["expected_loss"])
    assert checks.loc[0, "analytic_inside_ci95"]  # EL
    tail = s5.tail_large_loans_table(actual, data.loans)
    assert len(tail) == 7 and tail["loan_id"].iloc[-1] == "Six large loans together"
    assert tail["ead_eur"].iloc[-1] == pytest.approx(170e6)
    boot = rm.bootstrap_tail_statistics(actual.total_loss, 0.999, 20, np.random.default_rng(0))
    measures = s5.risk_measures_table(actual, float(data.loans["ead"].sum()), boot)
    assert (measures["ci95_low_eur"] <= measures["estimate_eur"]).all()
    assert (measures["estimate_eur"] <= measures["ci95_high_eur"]).all()


def test_step06_sectors_small_run() -> None:
    """Step 6 logic on the real book with 20,000 scenarios (no cache written)."""
    import numpy as np

    from bc4 import risk_measures as rm
    from bc4.steps import step06_sectors as s6

    data = load_data()
    sims, cached = s6.run_simulations(data, write_cache=False, n_scenarios=20_000)
    assert cached == {"one_factor": False, "six_sectors": False}
    one, six = sims["one_factor"], sims["six_sectors"]
    # common random numbers: Z_Energy = Y (first factor) and the same idiosyncratic draws
    np.testing.assert_array_equal(six.factors[:, 0], one.factors[:, 0])
    np.testing.assert_allclose(six.sector_loss[:, 0], one.sector_loss[:, 0])
    paired = rm.bootstrap_tail_statistics_paired([one.total_loss, six.total_loss], 0.999, 20,
                                                 np.random.default_rng(0))
    t = s6.compute_tables(data, sims, paired)
    checks = t["correlation_checks"].set_index("metric")["value"]
    assert bool(checks["All eigenvalues > 0 (positive definite)"])
    assert float(checks["max |L L' - C|"]) < 1e-12
    # Step 5 reference recomputed for this run (the published 1M-scenario table does not match it)
    ec = t["ec_comparison"].set_index("measure")
    assert ec.loc["Monte Carlo, one factor (Step 5)", "capital_eur"] == pytest.approx(
        rm.tail_statistics(one.total_loss, 0.999)[3])
    sa = t["standalone_sector_ec"]
    assert sa.loc["Sum of sectors", "step6_standalone_ec_eur"] == pytest.approx(
        sa.drop("Sum of sectors")["step6_standalone_ec_eur"].sum())
    assert t["implied_correlation_summary"].set_index("pairs").loc["Same sector", "six_over_one_factor_ratio"] \
        == pytest.approx(1.0)


def test_step07_sensitivity_small_run() -> None:
    """Step 7 logic on the real book: 20,000 scenarios and a reduced rho grid (no cache written)."""
    import numpy as np

    from bc4 import risk_measures as rm
    from bc4.steps import step07_sensitivity as s7

    data = load_data()
    rhos = (0.0, 0.08, 0.12, 0.16, 0.24)
    runs, cached = s7.run_simulations(data, write_cache=False, n_scenarios=20_000, rhos=rhos)
    assert not cached["common_rho_grid"]
    assert runs.grid.total_loss.shape == (2 * len(rhos), 20_000)
    # rho = 0: no systematic factor, so both models give the same losses
    np.testing.assert_array_equal(runs.losses("one_factor", 0.0), runs.losses("six_sectors", 0.0))
    series = [*runs.grid.total_loss, runs.basel["one_factor"], runs.basel["six_sectors"]]
    paired = rm.bootstrap_tail_statistics_paired(series, 0.999, 20, np.random.default_rng(0))
    t = s7.compute_tables(data, runs, paired)
    res = t["results_by_rho"]
    for m in s7.MODELS:
        ec = res.loc[res["model"] == m, "ec_eur"].to_numpy()
        assert ec[-1] > ec[1]  # 24% vs 8%
    assert t["el_invariance"]["analytic_inside_ci95"].all()
    d = t["doubling_ratios"]
    assert set(zip(d["rho_from_pct"], d["rho_to_pct"])) == {(8.0, 16.0), (12.0, 24.0)}
    assert (t["input_doubling_analytic"].set_index("scenario").loc["LGD x 2", "ec_ratio_to_base_x"]
            == pytest.approx(2.0))


def test_step08_allocation_small_run() -> None:
    """Step 8 logic on the real book: 20,000 scenarios, 20 resamples (no cache written)."""
    import numpy as np

    from bc4.steps import step08_allocation as s8

    data = load_data()
    tail = s8.prepare(data, write_cache=False, n_scenarios=20_000, n_resamples=20)
    assert not tail.from_cache["tail_defaults"]
    t = s8.compute_tables(data, tail)
    tot = t["totals"]
    tot = tot[tot["tail"] == "worst 0.1%"].set_index("model")
    for name, model in (("sector_allocation", "six_sectors"), ("sector_allocation_one_factor", "one_factor")):
        a = t[name]
        sec = a[a["sector"] != "Portfolio"]
        row = tot.loc[model]
        assert sec["ec_share_pct"].sum() == pytest.approx(100.0)
        assert sec["headline_ec_eur"].sum() == pytest.approx(row["var_minus_el_eur"])
        assert sec["statement_ec_eur"].sum() == pytest.approx(row["es_minus_el_eur"])
        assert sec["euler_es_ec_eur"].sum() == pytest.approx(row["es_minus_el_eur"])
        assert (sec["ec_share_ci95_low_pct"] <= sec["ec_share_pct"] + 1e-9).all()
    # loans add up to the sectors and to 100%
    loans = t["loan_contributions"]
    assert loans["ec_share_pct"].sum() == pytest.approx(100.0)
    by_sector = loans.groupby("sector")["ec_share_pct"].sum()
    a = t["sector_allocation"].set_index("sector")
    for s, v in by_sector.items():
        assert v == pytest.approx(a.loc[s, "ec_share_pct"], abs=1e-9)
    g = t["grade_allocation"]
    for col in ("ead_share_pct", "el_share_pct", "ec_share_pct", "regulatory_capital_share_pct"):
        assert g[col].sum() == pytest.approx(100.0)
    big = t["large_loans"]
    assert big["ec_share_pct"].sum() == pytest.approx(100.0)
    assert int(big["n_loans"].iloc[0]) == 6
    split = t["sector_large_loan_split"].groupby("sector")["ec_share_pct"].sum()
    for s, v in split.items():
        assert v == pytest.approx(a.loc[s, "ec_share_pct"], abs=1e-9)
    cap = t["sector_capital"]
    assert list(cap["sector"]) == list(np.array(data.correlations.index))


def test_step09_raroc_on_saved_capital() -> None:
    """Step 9 on the real book, reading the Step 6 / 8 tables in outputs/tables (skipped if absent)."""
    import numpy as np

    from bc4 import basel as bs
    from bc4 import economics as eco
    from bc4 import raroc as rr
    from bc4.steps import step09_raroc as s9

    if not (config.TABLES_DIR / f"{s8_table()}.csv").is_file():
        pytest.skip("Step 8 outputs not present; run pipeline.py first")
    data = load_data()
    t = s9.compute_tables(data)
    sec = t["sector_raroc"].set_index("sector")
    body, total = sec.drop(index=s9.TOTAL), sec.loc[s9.TOTAL]
    # net income adds up to Step 2's total, capitals to Steps 3 and 6
    ni_step2 = float(eco.net_income(data.loans).sum())
    assert body["net_income_eur"].sum() == pytest.approx(ni_step2)
    assert total["net_income_eur"] == pytest.approx(ni_step2)
    assert body["regulatory_capital_eur"].sum() == pytest.approx(bs.total_capital(data.loans))
    assert body["ec_eur"].sum() == pytest.approx(total["ec_eur"], abs=s9.SUM_TOLERANCE_EUR)
    # charging the hurdle spread on every loan of a sector brings it exactly to 15% on that capital
    for s, row in body.iterrows():
        for cap, name in (("regulatory_capital_eur", "reg"), ("ec_eur", "econ")):
            m = data.loans["sector"] == s
            shift = row[f"required_spread_{name}_bps"] - row["spread_bps"]
            repriced = data.loans[m].assign(spread_bps=data.loans.loc[m, "spread_bps"] + shift)
            assert eco.net_income(repriced).sum() / row[cap] == pytest.approx(0.15, rel=1e-10)
    assert set(sec["action"]) <= set(rr.ACTIONS)
    assert (sec["raroc_econ_ci95_low_pct"] <= sec["raroc_econ_pct"]).all()
    assert (sec["raroc_econ_pct"] <= sec["raroc_econ_ci95_high_pct"]).all()
    g = t["grade_raroc"].set_index("rating_grade")
    assert g.drop(index=s9.TOTAL)["net_income_eur"].sum() == pytest.approx(ni_step2)
    big = t["large_loans_raroc"].set_index("loan_id")
    assert int(big.loc["Six large loans", "n_loans"]) == 6
    assert big.loc["Six large loans", "ec_eur"] + big.loc["Rest of the book", "ec_eur"] == pytest.approx(total["ec_eur"])
    gap = t["pricing_gap"].set_index("sector")
    after = gap.drop(index=["Sectors below the hurdle (sum)"])["raroc_reg_after_exit_pct"]
    assert (after >= 15.0 - 1e-9).all()
    assert np.isclose(gap.loc[s9.TOTAL, "income_gap_reg_eur"],
                      max(0.15 * total["regulatory_capital_eur"] - total["net_income_eur"], 0.0))


def s8_table() -> str:
    from bc4.steps import step08_allocation as s8

    return s8.SECTOR_CAPITAL_TABLE


def test_step10_stress_small_run() -> None:
    """Step 10 on the real book: 20,000 scenarios, 30 resamples (no cache written)."""
    import numpy as np

    from bc4 import basel as bs
    from bc4 import simulation as sim
    from bc4.steps import step05_monte_carlo as s5
    from bc4.steps import step06_sectors as s6
    from bc4.steps import step10_stress_benchmark as s10

    data = load_data()
    runs = s10.run_simulations(data, write_cache=False, n_scenarios=20_000)
    assert not runs.from_cache
    # k = 1 is Step 6's simulation on the same random numbers
    book = s5.actual_portfolio(data.loans)
    step6 = sim.simulate(book, s6.sector_factor_model(book, data.correlations), sim.GaussianCopula(), 20_000, s6.SIM_KEY,
                         s6.BLOCK_SIZE)
    np.testing.assert_array_equal(runs.main(1.0), step6.total_loss)
    draws = s10.bootstrap(runs, 30)
    t = s10.compute_tables(data, runs, draws)
    g = t["stress_grid"]
    assert list(g["pd_multiplier_x"]) == list(s10.STRESS_GRID)
    assert (np.diff(g["el_eur"]) > 0).all() and (np.diff(g["var_eur"]) >= 0).all()
    np.testing.assert_allclose(g["el_analytic_eur"], g.loc[0, "el_analytic_eur"] * g["pd_multiplier_x"], rtol=1e-12)
    assert (np.diff(g["prob_loss_above_budget_plus_baseline_el_pct"]) >= 0).all()
    assert (g["regulatory_capital_eur"].diff().dropna() > 0).all()
    assert set(t["stress_reported"]["pd_multiplier_x"]) == set(s10.REPORTED_MULTIPLIERS)
    bridge = t["density_bridge"].set_index("case")
    step3_density = 100 * bs.irb_capital(data.loans)["rwa_eur"].sum() / data.loans["ead"].sum()
    assert bridge.iloc[0]["rwa_density_pct"] == pytest.approx(step3_density)
    assert t["rho_sensitivity"]["ec_difference_eur"].lt(0).all()  # recomputing rho lowers capital under stress


def test_step11_t_copula_small_run() -> None:
    """Step 11 on the real book: 20,000 scenarios, small pilots and resamples (no cache, nothing written)."""
    import numpy as np

    from bc4.steps import step09_raroc as s9
    from bc4.steps import step11_t_copula as s11

    res = s11.run(save=False, close_figures=True, n_scenarios=20_000, n_pilot=20_000, n_tune=10_000, n_replications=4,
                  replication_size=10_000, n_resamples=50, n_weighted=30)
    assert res.runs is not None and not any(res.runs.from_cache.values())
    t = res.tables
    head = t["headline"].set_index("key")
    # the t copula keeps every PD, so EL matches the Gaussian; the tail is fatter
    assert head.loc["t_is", "el_eur"] == pytest.approx(head.loc["gauss", "el_eur"], rel=0.05)
    assert head.loc["t_is", "ec_eur"] > 1.5 * head.loc["gauss", "ec_eur"]
    assert head.loc["t_one_is", "ec_eur"] > head.loc["gauss_one", "ec_eur"]
    nu = t["nu_sensitivity"]
    assert nu["nu"].iloc[-1] == np.inf and (np.diff(nu["ec_eur"]) < 0).all()  # less tail dependence, less capital
    assert (np.diff(nu["tail_dependence_within_sector_pct"].iloc[:-1]) < 0).all()
    assert nu["tail_dependence_within_sector_pct"].iloc[-1] == 0
    for name in ("t8_is", "gauss_is", "t8_one_is"):
        _, w = res.runs.systems.variant(name)
        assert w.sum() == pytest.approx(1.0) and (w > 0).all()
    diag = t["is_diagnostics"]
    assert diag["likelihood_ratio_mean"].sub(1).abs().lt(0.05).all()
    assert diag["max_likelihood_ratio"].le(1 / (1 - s11.IS_SHARE) + 1e-9).all()
    sectors = t["sector_business"]
    body = sectors[sectors["sector"] != s9.TOTAL]
    assert body["ec_share_t_pct"].sum() == pytest.approx(100.0, abs=1e-6)
    assert body["ec_t_eur"].sum() == pytest.approx(head.loc["t_is", "ec_eur"], rel=1e-6)
    assert set(res.figures) == {"ec_comparison", "ec_vs_nu", "loss_tails", "tail_mixing", "ci_widths", "sector_shares"}
