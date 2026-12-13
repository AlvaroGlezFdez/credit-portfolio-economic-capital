"""Tests for the Monte Carlo engine (bc4.simulation) and Step 5's portfolio transformations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bc4 import basel as bs
from bc4 import config
from bc4 import simulation as sim
from bc4.steps import step05_monte_carlo as s5


def _portfolio(pd_: list[float], rho: float | list[float], ead: list[float] | None = None,
               sector: list[int] | None = None) -> sim.SimulationPortfolio:
    n = len(pd_)
    return sim.SimulationPortfolio(
        loan_id=np.array([f"L{i}" for i in range(n)]),
        ead=np.asarray(ead if ead is not None else [1_000_000.0] * n),
        lgd=np.full(n, 0.45),
        pd=np.asarray(pd_, dtype=float),
        rho=np.broadcast_to(np.asarray(rho, dtype=float), (n,)).copy(),
        sector=np.asarray(sector if sector is not None else [i % 6 for i in range(n)], dtype=np.int64),
        rating_grade=np.arange(1, n + 1) % 7 + 1,
    )


def _run(p: sim.SimulationPortfolio, n: int, key: tuple[int, ...] = (99, 0), **kw: object) -> sim.SimulationResult:
    return sim.simulate(p, sim.FactorModel.single_factor(p.rho), sim.GaussianCopula(), n, key, block_size=5_000, **kw)


def test_zero_correlation_default_rate_matches_pd() -> None:
    pds = [0.005, 0.02, 0.05, 0.1, 0.2]
    s = 200_000
    res = _run(_portfolio(pds, 0.0), s)
    rate = res.loan_default_counts / s
    se = np.sqrt(np.array(pds) * (1 - np.array(pds)) / s)
    assert np.all(np.abs(rate - pds) < 4 * se)


def test_single_loan_loses_ead_lgd_with_probability_pd() -> None:
    p = _portfolio([0.03], 0.2, ead=[2_000_000.0], sector=[1])
    s = 200_000
    res = _run(p, s)
    assert set(np.unique(res.total_loss)) <= {0.0, 900_000.0}
    freq = (res.total_loss > 0).mean()
    assert freq == pytest.approx(0.03, abs=4 * np.sqrt(0.03 * 0.97 / s))


def test_sector_losses_sum_to_total_and_counts_are_consistent() -> None:
    p = _portfolio([0.01, 0.02, 0.05, 0.1, 0.03, 0.04, 0.2, 0.15], 0.15)
    res = _run(p, 20_000, group_codes={"grade": p.rating_grade - 1}, track=np.array([0, 6]))
    np.testing.assert_allclose(res.sector_loss.sum(axis=1), res.total_loss, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(res.group_default_counts["grade"].sum(axis=1), res.n_defaults)
    assert res.loan_default_counts.sum() == res.n_defaults.sum()
    np.testing.assert_array_equal(res.tracked_defaults.sum(axis=0), res.loan_default_counts[[0, 6]])
    assert res.weights.sum() == pytest.approx(1.0) and np.all(res.weights == res.weights[0])
    assert res.factors.shape == (20_000, 1)


def test_mean_loss_matches_analytic_el_with_correlation() -> None:
    p = _portfolio([0.01, 0.02, 0.05, 0.1] * 10, 0.2)
    res = _run(p, 100_000)
    se = res.total_loss.std() / np.sqrt(res.n_scenarios)
    assert res.total_loss.mean() == pytest.approx(p.expected_loss, abs=4 * se)


def test_simulation_is_deterministic_given_the_seed() -> None:
    p = _portfolio([0.02, 0.05, 0.1], 0.2)
    a, b, c = _run(p, 3_000), _run(p, 3_000), _run(p, 3_000, key=(99, 1))
    np.testing.assert_array_equal(a.total_loss, b.total_loss)
    np.testing.assert_array_equal(a.factors, b.factors)
    assert not np.array_equal(a.factors, c.factors)
    assert a.meta["key"] == b.meta["key"] != c.meta["key"]


def test_common_random_numbers_across_portfolios() -> None:
    small = _portfolio([0.02, 0.05], 0.2)
    big = _portfolio([0.02, 0.05, 0.1, 0.01, 0.03], 0.2)
    np.testing.assert_array_equal(_run(small, 2_000).factors, _run(big, 2_000).factors)


def test_factor_model_single_and_correlated() -> None:
    rho = np.array([0.12, 0.2, 0.24])
    fm = sim.FactorModel.single_factor(rho)
    np.testing.assert_allclose(fm.systematic_variance, rho)
    np.testing.assert_allclose(fm.idiosyncratic_weight, np.sqrt(1 - rho))
    # two correlated factors (the structure Step 6 will use)
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    fm2 = sim.FactorModel(loadings=np.array([[0.4, 0.0], [0.0, 0.4]]), factor_correlation=corr,
                          factor_names=("A", "B"), name="two sectors")
    z = sim.GaussianCopula().draw_factors([np.random.default_rng(0), np.random.default_rng(1)], 200_000, fm2)
    assert np.corrcoef(z.T)[0, 1] == pytest.approx(0.5, abs=0.01)
    with pytest.raises(ValueError):
        sim.FactorModel(loadings=np.array([[1.0]]), factor_correlation=np.ones((1, 1)), factor_names=("x",), name="bad")


def test_save_load_and_cache(tmp_path: Path) -> None:
    p = _portfolio([0.02, 0.05, 0.1], 0.2)
    fm, cop = sim.FactorModel.single_factor(p.rho), sim.GaussianCopula()
    path = tmp_path / "cache" / "x.npz"
    first, hit1 = sim.simulate_cached(path, p, fm, cop, 2_000, (99, 0), block_size=500, group_codes={"g": p.sector},
                                      track=np.array([1]))
    second, hit2 = sim.simulate_cached(path, p, fm, cop, 2_000, (99, 0), block_size=500, group_codes={"g": p.sector},
                                       track=np.array([1]))
    assert (hit1, hit2) == (False, True)
    np.testing.assert_array_equal(first.total_loss, second.total_loss)
    np.testing.assert_array_equal(first.group_default_counts["g"], second.group_default_counts["g"])
    np.testing.assert_array_equal(first.tracked_defaults, second.tracked_defaults)
    # a different input invalidates the cache; force re-simulates
    _, hit3 = sim.simulate_cached(path, p, fm, cop, 2_001, (99, 0), block_size=500, group_codes={"g": p.sector},
                                  track=np.array([1]))
    _, hit4 = sim.simulate_cached(path, p, fm, cop, 2_001, (99, 0), block_size=500, group_codes={"g": p.sector},
                                  track=np.array([1]), force=True)
    assert (hit3, hit4) == (False, False)


def test_head_renormalises_weights() -> None:
    res = _run(_portfolio([0.05, 0.1], 0.2), 1_000)
    sub = res.head(300)
    assert sub.n_scenarios == 300 and sub.weights.sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(sub.total_loss, res.total_loss[:300])


# ---------------------------------------------------------------------------
# Granular split
# ---------------------------------------------------------------------------


def test_split_preserves_ead_el_and_inputs() -> None:
    p = _portfolio([0.01, 0.02, 0.05], [0.2, 0.18, 0.15], ead=[30e6, 1e6, 25e6], sector=[0, 3, 5])
    mask = p.ead >= 20e6
    g = p.split_loans(mask, 100)
    assert g.n_loans == 1 + 2 * 100
    assert g.ead.sum() == pytest.approx(p.ead.sum())
    assert g.expected_loss == pytest.approx(p.expected_loss)
    pieces = np.char.startswith(g.loan_id.astype(str), "L0#")
    assert pieces.sum() == 100
    np.testing.assert_allclose(g.ead[pieces], 0.3e6)
    assert g.ead.max() == pytest.approx(1e6)  # the unsplit loan
    assert np.all(g.pd[pieces] == 0.01) and np.all(g.rho[pieces] == 0.2) and np.all(g.sector[pieces] == 0)


def test_step05_granular_book_on_synthetic_loans(loans: pd.DataFrame) -> None:
    book = s5.actual_portfolio(loans)
    np.testing.assert_allclose(book.rho, bs.asset_correlation(loans["pd"].to_numpy()))
    np.testing.assert_array_equal(book.pd, loans["pd"].to_numpy())  # estimated PD, no floor
    big = loans.copy()
    big.loc[big.index[:3], "ead"] = 25e6
    gran = s5.granular_portfolio(s5.actual_portfolio(big))
    assert gran.n_loans == len(big) + 3 * (s5.N_PIECES - 1)
    assert gran.ead.sum() == pytest.approx(big["ead"].sum())
    assert gran.expected_loss == pytest.approx(float((big["pd"] * big["lgd"] * big["ead"]).sum()))
    assert gran.ead.max() < config.LARGE_EXPOSURE_THRESHOLD_EUR
