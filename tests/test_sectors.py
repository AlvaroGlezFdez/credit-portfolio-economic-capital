"""Tests for the six-sector factor model (Step 6): Cholesky, engine limits, paired bootstrap, analysis helpers."""

from __future__ import annotations

import numpy as np
import pytest

from bc4 import risk_measures as rm
from bc4 import simulation as sim
from bc4.steps import step06_sectors as s6

SECTORS = ("S0", "S1", "S2", "S3", "S4", "S5")

# A positive-definite 6x6 correlation matrix with the shape of the case's (one strong common direction)
_C = np.array([
    [1.00, 0.55, 0.45, 0.65, 0.60, 0.40],
    [0.55, 1.00, 0.50, 0.50, 0.50, 0.45],
    [0.45, 0.50, 1.00, 0.45, 0.45, 0.45],
    [0.65, 0.50, 0.45, 1.00, 0.55, 0.40],
    [0.60, 0.50, 0.45, 0.55, 1.00, 0.40],
    [0.40, 0.45, 0.45, 0.40, 0.40, 1.00],
])


def _portfolio(n: int = 60, seed: int = 0) -> sim.SimulationPortfolio:
    r = np.random.default_rng(seed)
    pd_ = r.uniform(0.002, 0.08, n)
    return sim.SimulationPortfolio(
        loan_id=np.array([f"L{i}" for i in range(n)]),
        ead=r.uniform(0.5e6, 5e6, n),
        lgd=np.full(n, 0.45),
        pd=pd_,
        rho=r.uniform(0.12, 0.24, n),
        sector=np.arange(n, dtype=np.int64) % 6,
        rating_grade=np.arange(n) % 7 + 1,
        sector_names=SECTORS,
    )


def _simulate(p: sim.SimulationPortfolio, fm: sim.FactorModel, n: int = 12_000,
              key: tuple[int, ...] = (98, 0)) -> sim.SimulationResult:
    return sim.simulate(p, fm, sim.GaussianCopula(), n, key, block_size=5_000)  # several blocks


def _sector_model(p: sim.SimulationPortfolio, c: np.ndarray) -> sim.FactorModel:
    return sim.FactorModel.sector_factors(p.rho, p.sector, c, SECTORS)


# ---------------------------------------------------------------------------
# Cholesky factor
# ---------------------------------------------------------------------------


def test_cholesky_is_lower_triangular_and_reproduces_c() -> None:
    low = sim.cholesky_factor(_C)
    np.testing.assert_array_equal(np.triu(low, 1), 0.0)
    assert np.all(np.diag(low) > 0)
    np.testing.assert_allclose(low @ low.T, _C, atol=1e-14)
    np.testing.assert_allclose(low[:, 0], _C[:, 0])  # first column = correlations with factor 1, so L[0,0] = 1


@pytest.mark.parametrize("bad", [
    np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]]),  # indefinite: eigenvalue < 0
    np.array([[1.0, 1.2], [1.2, 1.0]]),                              # |correlation| > 1
])
def test_cholesky_rejects_non_positive_definite(bad: np.ndarray) -> None:
    with pytest.raises(ValueError, match="not positive definite: smallest eigenvalue"):
        sim.cholesky_factor(bad)
    with pytest.raises(ValueError, match="not positive semi-definite"):
        sim.cholesky_factor(bad, allow_semidefinite=True)
    with pytest.raises(ValueError):
        sim.FactorModel(loadings=np.full((2, bad.shape[0]), 0.1), factor_correlation=bad,
                        factor_names=tuple("abc"[: bad.shape[0]]), name="bad")


def test_cholesky_rejects_non_symmetric() -> None:
    with pytest.raises(ValueError, match="square and symmetric"):
        sim.cholesky_factor(np.array([[1.0, 0.3], [0.2, 1.0]]))


def test_cholesky_semidefinite_all_ones_is_one_factor() -> None:
    ones = np.ones((6, 6))
    with pytest.raises(ValueError, match="not positive definite"):
        sim.cholesky_factor(ones)  # singular: rejected unless explicitly allowed
    low = sim.cholesky_factor(ones, allow_semidefinite=True)
    expected = np.zeros((6, 6))
    expected[:, 0] = 1.0
    np.testing.assert_array_equal(low, expected)


# ---------------------------------------------------------------------------
# Engine limits: C = ones (one factor) and C = identity (independent sectors)
# ---------------------------------------------------------------------------


def test_sector_model_loads_own_sector_and_keeps_rho() -> None:
    p = _portfolio()
    fm = _sector_model(p, _C)
    assert fm.n_factors == 6 and fm.factor_names == SECTORS
    nonzero = fm.loadings != 0
    assert np.all(nonzero.sum(axis=1) == 1)
    np.testing.assert_array_equal(np.argmax(nonzero, axis=1), p.sector)
    np.testing.assert_allclose(fm.systematic_variance, p.rho)  # same systematic variance as Basel


def test_all_ones_correlation_reproduces_one_factor_model_exactly() -> None:
    p = _portfolio()
    one = _simulate(p, sim.FactorModel.single_factor(p.rho))
    six = _simulate(p, _sector_model(p, np.ones((6, 6))))
    for j in range(6):
        np.testing.assert_array_equal(six.factors[:, j], one.factors[:, 0])
    np.testing.assert_array_equal(six.total_loss, one.total_loss)
    np.testing.assert_array_equal(six.sector_loss, one.sector_loss)
    np.testing.assert_array_equal(six.loan_default_counts, one.loan_default_counts)


def test_identity_correlation_gives_independent_sectors() -> None:
    p = _portfolio()
    s = 60_000
    res = _simulate(p, _sector_model(p, np.eye(6)), n=s)
    emp = np.corrcoef(res.factors.T)
    np.testing.assert_allclose(emp, np.eye(6), atol=5 / np.sqrt(s))
    # independent factors -> sector losses uncorrelated
    loss_corr = np.corrcoef(res.sector_loss.T)[~np.eye(6, dtype=bool)]
    assert np.abs(loss_corr).max() < 5 / np.sqrt(s)


def test_simulated_factors_have_correlation_c_and_share_the_first_factor() -> None:
    p = _portfolio()
    s = 60_000
    one = _simulate(p, sim.FactorModel.single_factor(p.rho), n=s)
    six = _simulate(p, _sector_model(p, _C), n=s)
    np.testing.assert_allclose(np.corrcoef(six.factors.T), _C, atol=5 * (1 - 0.4**2) / np.sqrt(s))
    # common random numbers: Z_1 = L[0,0] u_1 = the one-factor economy Y
    np.testing.assert_array_equal(six.factors[:, 0], one.factors[:, 0])


def test_sector_losses_sum_to_total_and_run_is_deterministic() -> None:
    p = _portfolio()
    fm = _sector_model(p, _C)
    a, b = _simulate(p, fm), _simulate(p, fm)
    np.testing.assert_allclose(a.sector_loss.sum(axis=1), a.total_loss, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(a.total_loss, b.total_loss)
    np.testing.assert_array_equal(a.factors, b.factors)
    assert not np.array_equal(a.total_loss, _simulate(p, fm, key=(98, 1)).total_loss)


def test_sector_model_mean_loss_matches_el() -> None:
    p = _portfolio()
    s = 60_000
    res = _simulate(p, _sector_model(p, _C), n=s)
    assert rm.weighted_mean(res.total_loss) == pytest.approx(p.expected_loss, abs=4 * res.total_loss.std() / np.sqrt(s))


def test_sector_model_changes_the_cache_key() -> None:
    p = _portfolio()
    k1 = sim.simulation_key(p, sim.FactorModel.single_factor(p.rho), sim.GaussianCopula(), 1000, 500, (1, 0))
    k2 = sim.simulation_key(p, _sector_model(p, _C), sim.GaussianCopula(), 1000, 500, (1, 0))
    assert k1 != k2


# ---------------------------------------------------------------------------
# Paired bootstrap
# ---------------------------------------------------------------------------


def test_paired_bootstrap_equals_full_computation() -> None:
    r = np.random.default_rng(3)
    common = r.lognormal(size=20_000)
    x, y = common + r.lognormal(size=20_000), 0.7 * common + r.lognormal(size=20_000)
    paired = rm.bootstrap_tail_statistics_paired([x, y], 0.99, 20, np.random.default_rng(11))
    assert paired.shape == (20, 2, 4)
    g = np.random.default_rng(11)
    for b in range(20):
        idx = g.integers(0, x.size, x.size)
        np.testing.assert_allclose(paired[b, 0], rm.tail_statistics(x[idx], 0.99), rtol=1e-12)
        np.testing.assert_allclose(paired[b, 1], rm.tail_statistics(y[idx], 0.99), rtol=1e-12)
    with pytest.raises(ValueError):
        rm.bootstrap_tail_statistics_paired([x, y[:-1]], 0.99, 2, np.random.default_rng(0))


def test_paired_interval_of_difference_is_narrower_for_correlated_series() -> None:
    r = np.random.default_rng(4)
    common = r.lognormal(size=20_000)
    x, y = common, common * 1.05 + 0.01 * r.normal(size=20_000)
    paired = rm.bootstrap_tail_statistics_paired([x, y], 0.99, 200, np.random.default_rng(1))
    lo, hi = rm.percentile_interval(paired[:, 1, :] - paired[:, 0, :])
    lo_x, hi_x = rm.percentile_interval(paired[:, 0, :])
    assert (hi[1] - lo[1]) < 0.25 * (hi_x[1] - lo_x[1])  # VaR difference far tighter than VaR itself


# ---------------------------------------------------------------------------
# Analysis helpers
# ---------------------------------------------------------------------------


def _brute_force_implied(p: sim.SimulationPortfolio, c: np.ndarray) -> np.ndarray:
    a = np.sqrt(p.rho)
    full = np.outer(a, a) * c[np.ix_(p.sector, p.sector)]
    np.fill_diagonal(full, np.nan)  # distinct loans only
    out = np.empty((6, 6))
    for s in range(6):
        for t in range(6):
            out[s, t] = np.nanmean(full[np.ix_(p.sector == s, p.sector == t)])
    return 100.0 * out


def test_implied_correlation_matches_brute_force() -> None:
    p = _portfolio(n=42, seed=7)
    for c in (_C, np.ones((6, 6))):
        np.testing.assert_allclose(s6.implied_correlation(p, c).to_numpy(), _brute_force_implied(p, c), rtol=1e-12)


def test_implied_correlation_constant_rho() -> None:
    p = _portfolio()
    p = sim.SimulationPortfolio(loan_id=p.loan_id, ead=p.ead, lgd=p.lgd, pd=p.pd, rho=np.full(p.n_loans, 0.2),
                                sector=p.sector, rating_grade=p.rating_grade, sector_names=SECTORS)
    one = s6.implied_correlation(p, np.ones((6, 6)))
    six = s6.implied_correlation(p, _C)
    np.testing.assert_allclose(one.to_numpy(), 20.0)
    np.testing.assert_allclose(six.to_numpy(), 20.0 * _C)
    summary = s6.implied_correlation_summary(p, six, one).set_index("pairs")
    assert summary.loc["Same sector", "six_over_one_factor_ratio"] == pytest.approx(1.0)
    assert summary.loc["Different sectors", "six_over_one_factor_ratio"] < 1.0
