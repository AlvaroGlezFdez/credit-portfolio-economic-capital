"""Tests for Step 11: the Student-t copula, importance sampling and the weighted statistics."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import binom, chi2, kstest, norm
from scipy.stats import t as student_t

from bc4 import allocation as al
from bc4 import importance as imp
from bc4 import risk_measures as rm
from bc4 import simulation as sim
from bc4.steps import step11_t_copula as s11


def _portfolio(pd_: list[float] | np.ndarray, rho: float, n_sectors: int = 6) -> sim.SimulationPortfolio:
    p = np.asarray(pd_, dtype=float)
    n = p.size
    return sim.SimulationPortfolio(
        loan_id=np.array([f"L{i}" for i in range(n)]), ead=np.full(n, 1_000_000.0), lgd=np.full(n, 0.45), pd=p,
        rho=np.full(n, rho), sector=np.arange(n, dtype=np.int64) % n_sectors, rating_grade=np.arange(n) % 7 + 1,
    )


def _sector_model(p: sim.SimulationPortfolio, c: float = 0.5) -> sim.FactorModel:
    k = len(p.sector_names)
    corr = np.full((k, k), c)
    np.fill_diagonal(corr, 1.0)
    return sim.FactorModel.sector_factors(p.rho, p.sector, corr, p.sector_names)


# --- Student-t copula ----------------------------------------------------------


def test_t_copula_keeps_every_pd() -> None:
    pds = np.linspace(0.003, 0.10, 20)
    p = _portfolio(pds, 0.15)
    s = 200_000
    res = sim.simulate(p, sim.FactorModel.single_factor(p.rho), sim.StudentTCopula(5.0), s, (99, 1), block_size=20_000)
    freq = res.loan_default_counts / s
    se = np.sqrt(pds * (1 - pds) / s)  # each loan's indicators are i.i.d. across years
    assert np.all(np.abs(freq - pds) < 4.5 * se)
    assert abs(freq.mean() - pds.mean()) < 3 * se.mean()


def test_t_thresholds_are_student_t_quantiles() -> None:
    pds = np.array([0.001, 0.01, 0.2])
    np.testing.assert_allclose(sim.StudentTCopula(8.0).thresholds(pds), student_t.ppf(pds, 8.0))
    with pytest.raises(ValueError):
        sim.StudentTCopula(np.inf)


def test_mixing_variable_is_chi_square_and_shared_across_nu() -> None:
    m6 = sim.StudentTCopula(6.0).draw_mixing(np.random.default_rng(1), 200_000)
    assert kstest(6.0 * m6, chi2(6.0).cdf).pvalue > 1e-3
    # same uniforms for every nu: the draws are comonotone (common random numbers across nu)
    m20 = sim.StudentTCopula(20.0).draw_mixing(np.random.default_rng(1), 200_000)
    np.testing.assert_array_equal(np.argsort(m6), np.argsort(m20))


def test_large_nu_reproduces_the_gaussian() -> None:
    p = _portfolio(np.full(120, 0.02), 0.2)
    fm = _sector_model(p)
    g = sim.simulate(p, fm, sim.GaussianCopula(), 100_000, (99, 2))
    t = sim.simulate(p, fm, sim.StudentTCopula(1e6), 100_000, (99, 2))  # same factors and idiosyncratic draws
    for a in (0.99, 0.999):
        assert rm.weighted_var(t.total_loss, a) == pytest.approx(rm.weighted_var(g.total_loss, a), rel=0.01)
    assert t.total_loss.mean() == pytest.approx(g.total_loss.mean(), rel=0.005)
    np.testing.assert_array_equal(t.factors, g.factors)


def test_t_copula_fattens_the_tail_but_not_the_mean() -> None:
    p = _portfolio(np.full(120, 0.01), 0.2)
    fm = _sector_model(p)
    g = sim.simulate(p, fm, sim.GaussianCopula(), 100_000, (99, 3))
    t = sim.simulate(p, fm, sim.StudentTCopula(4.0), 100_000, (99, 3))
    assert t.total_loss.mean() == pytest.approx(p.expected_loss, rel=0.03)
    assert rm.weighted_var(t.total_loss, 0.999) > 1.5 * rm.weighted_var(g.total_loss, 0.999)
    assert t.mixing.shape == (100_000,) and g.mixing.size == 0


def test_tail_dependence_coefficient() -> None:
    assert s11.tail_dependence(4.0, 0.5) == pytest.approx(0.25, abs=0.01)  # the classical table value
    assert s11.tail_dependence(np.inf, 0.5) == 0.0
    lam = [s11.tail_dependence(nu, 0.2) for nu in (4, 8, 20, 50)]
    assert all(a > b for a, b in zip(lam, lam[1:], strict=False))


# --- Importance sampling -------------------------------------------------------


def test_identity_sampler_reproduces_plain_monte_carlo_exactly() -> None:
    p = _portfolio(np.full(40, 0.02), 0.2)
    fm = _sector_model(p)
    for base in (sim.GaussianCopula(), sim.StudentTCopula(6.0)):
        plain = sim.simulate(p, fm, base, 30_000, (99, 4))
        same = sim.simulate(p, fm, sim.ImportanceSampling(base, (0.0,) * 6, 1.0, 0.8), 30_000, (99, 4))
        np.testing.assert_array_equal(same.total_loss, plain.total_loss)
        np.testing.assert_array_equal(same.weights, plain.weights)


def test_mixture_likelihood_ratio_matches_explicit_densities() -> None:
    nu, mu, s, share = 6.0, -1.3, 0.3, 0.8
    smp = sim.ImportanceSampling(sim.StudentTCopula(nu), (mu,), s, share)
    fm = sim.FactorModel.single_factor(np.array([0.2]))
    rng = np.random.default_rng(5)
    u = rng.normal(size=500) * 2
    v = chi2.rvs(nu, size=500, random_state=rng) * 0.6
    lr = np.exp(smp.log_likelihood_ratio(u[:, None], v / nu, fm))
    f = norm.pdf(u) * chi2.pdf(v, nu)
    q = (1 - share) * f + share * norm.pdf(u - mu) * chi2.pdf(v / s, nu) / s
    np.testing.assert_allclose(lr, f / q, rtol=1e-10)
    assert lr.max() <= 1 / (1 - share) + 1e-12


def test_pure_gaussian_shift_gives_the_textbook_weight() -> None:
    """share = 1, no mixing: the weight is exp(-mu'u + mu'mu / 2), u the shifted draw."""
    mu = np.array([-1.2, 0.4])
    smp = sim.ImportanceSampling(sim.GaussianCopula(), tuple(mu), 1.0, 1.0)
    c = np.array([[1.0, 0.5], [0.5, 1.0]])
    fm = sim.FactorModel.sector_factors([0.2, 0.3], np.array([0, 1]), c, ["A", "B"])
    u = np.random.default_rng(6).normal(size=(400, 2)) + mu  # draws from N(mu, I)
    z = u @ np.linalg.cholesky(c).T  # the correlated factors the engine passes on
    lr = np.exp(smp.log_likelihood_ratio(z, np.ones(400), fm))
    np.testing.assert_allclose(lr, np.exp(-u @ mu + 0.5 * mu @ mu), rtol=1e-10)


def test_likelihood_ratio_has_mean_one() -> None:
    p = _portfolio(np.full(30, 0.01), 0.2)
    fm = sim.FactorModel.single_factor(p.rho)
    res = sim.simulate(p, fm, sim.ImportanceSampling(sim.StudentTCopula(6.0), (-1.5,), 0.3, 0.8), 200_000, (99, 6))
    assert res.meta["likelihood_ratio_mean"] == pytest.approx(1.0, abs=0.01)
    assert res.weights.sum() == pytest.approx(1.0)


def test_sampler_validation() -> None:
    with pytest.raises(ValueError):
        sim.ImportanceSampling(sim.StudentTCopula(6.0), (-1.0,), 0.4, 1.0)  # pure shift needs s > 1/2
    with pytest.raises(ValueError):
        sim.ImportanceSampling(sim.GaussianCopula(), (-1.0,), 0.8, 0.8)  # no chi-square to scale
    with pytest.raises(ValueError):
        sim.ImportanceSampling(sim.GaussianCopula(), (-1.0,), 1.0, 0.0)
    p = _portfolio(np.full(12, 0.02), 0.2)
    with pytest.raises(ValueError):  # one shift per factor
        sim.simulate(p, _sector_model(p), sim.ImportanceSampling(sim.GaussianCopula(), (-1.0,), 1.0, 0.8), 100, (99, 7))


def _exact_tails(n: int, pd_: float, rho: float, nu: float | None) -> np.ndarray:
    """``P(more than k defaults)`` for k = 0..n-1 in a homogeneous one-factor portfolio, by numerical integration.

    Gaussian: ``int P(Bin(n, p(y)) > k) phi(y) dy``. Student-t: also over the
    chi-square ``V`` (in ``log V``), with ``p(y, V) = N((tau sqrt(V / nu) -
    sqrt(rho) y) / sqrt(1 - rho))``. Trapezoid rules on fine grids; the
    conditional default distribution is computed once for every ``k``.
    """
    y = np.linspace(-10.0, 10.0, 2001)
    ks = np.arange(n)
    if nu is None:
        p = norm.cdf((norm.ppf(pd_) - np.sqrt(rho) * y) / np.sqrt(1 - rho))
        return integrate.trapezoid(binom.sf(ks[:, None], n, p[None, :]) * norm.pdf(y), y, axis=1)
    tau = student_t.ppf(pd_, nu)
    s = np.linspace(np.log(1e-6), np.log(chi2.ppf(1 - 1e-13, nu)), 801)
    v = np.exp(s)
    p = norm.cdf((tau * np.sqrt(v / nu)[:, None] - np.sqrt(rho) * y[None, :]) / np.sqrt(1 - rho))
    # mixing density over the (V, y) grid, integrated against P(D > k | V, y) for each k
    dens = (chi2.pdf(v, nu) * v)[:, None] * norm.pdf(y)[None, :]
    out = np.empty(n)
    for k in ks:
        inner = integrate.trapezoid(binom.sf(k, n, p) * dens, y, axis=1)
        out[k] = integrate.trapezoid(inner, s)
        if out[k] < 1e-4:
            out[k + 1:] = 0.0
            break
    return out


@pytest.mark.parametrize("nu", [None, 5.0])
def test_importance_sampling_is_unbiased_and_reduces_variance(nu: float | None) -> None:
    n, pd_, rho, s = 50, 0.01, 0.2, 100_000
    p = _portfolio(np.full(n, pd_), rho)
    fm = sim.FactorModel.single_factor(p.rho)
    base = sim.GaussianCopula() if nu is None else sim.StudentTCopula(nu)
    tails = _exact_tails(n, pd_, rho, nu)
    k = int(np.argmax(tails < 1.5e-3))
    exact = float(tails[k])
    unit = p.exposure[0]
    design = imp.design_point(p, fm, base, (k + 0.5) * unit)
    smp = imp.sampler_from_design(base, design)
    res = sim.simulate(p, fm, smp, s, (99, 8))
    est, _, _, se = rm.weighted_exceedance_probability(res.total_loss, (k + 0.5) * unit, res.weights)
    assert abs(est - exact) < 4 * se
    plain_se = np.sqrt(exact * (1 - exact) / s)
    assert se < plain_se / 2  # variance at least four times smaller at the same number of years


def test_design_point_one_factor_closed_form() -> None:
    p = _portfolio(np.full(50, 0.01), 0.2)
    fm = sim.FactorModel.single_factor(p.rho)
    x = 8 * p.exposure[0]
    d = imp.design_point(p, fm, sim.GaussianCopula(), x)
    q = x / p.exposure.sum()  # conditional PD needed
    z = (norm.ppf(0.01) - np.sqrt(0.8) * norm.ppf(q)) / np.sqrt(0.2)
    assert d.u[0] == pytest.approx(z, abs=1e-4)
    assert d.conditional_loss == pytest.approx(x, rel=1e-6)


def test_simulate_systems_rows_equal_separate_runs() -> None:
    p = _portfolio(np.full(36, 0.02), 0.2)
    six, one = _sector_model(p), sim.FactorModel.single_factor(p.rho)
    t_is = sim.ImportanceSampling(sim.StudentTCopula(6.0), (-1.0, -0.5, -0.3, -0.3, -0.2, -0.1), 0.3, 0.8)
    g_is = sim.ImportanceSampling(sim.GaussianCopula(), (-1.5,), 1.0, 0.8)
    systems = [(six, sim.GaussianCopula()), (six, sim.StudentTCopula(6.0)), (six, t_is), (one, g_is)]
    stressed = np.minimum(2 * p.pd, 0.999)
    variants = [(0, p.pd), (1, p.pd), (2, p.pd), (3, p.pd), (2, stressed)]
    res = sim.simulate_systems(p, systems, 25_000, (99, 9), variants, block_size=10_000)
    for v, (m, pd_) in enumerate(variants):
        fm, cop = systems[m]
        book = p if pd_ is p.pd else sim.SimulationPortfolio(p.loan_id, p.ead, p.lgd, pd_, p.rho, p.sector)
        ref = sim.simulate(book, fm, cop, 25_000, (99, 9), block_size=10_000)
        np.testing.assert_array_equal(res.total_loss[v], ref.total_loss)
        np.testing.assert_array_equal(res.weights[m], ref.weights)


def test_weighted_euler_contributions_add_up() -> None:
    p = _portfolio(np.full(60, 0.02), 0.2)
    fm = _sector_model(p)
    smp = sim.ImportanceSampling(sim.StudentTCopula(6.0), (-1.0, -0.6, -0.4, -0.3, -0.2, -0.1), 0.3, 0.8)
    res = sim.simulate(p, fm, smp, 50_000, (99, 10))
    table, totals = al.allocation_table(res.total_loss, res.sector_loss, p.sector_names, 0.999, res.weights)
    assert table["es_contribution_eur"].sum() == pytest.approx(rm.weighted_es(res.total_loss, 0.999, res.weights), rel=1e-12)
    var, el = rm.weighted_var(res.total_loss, 0.999, res.weights), rm.weighted_mean(res.total_loss, res.weights)
    assert table["headline_ec_eur"].sum() == pytest.approx(var - el, rel=1e-12)
    assert table["euler_es_ec_eur"].sum() == pytest.approx(totals["es_minus_el"], rel=1e-12)


def test_weighted_bootstrap_equals_plain_bootstrap_for_equal_weights() -> None:
    rng = np.random.default_rng(3)
    x = [rng.gamma(0.5, 1.0, 20_000), rng.gamma(0.7, 1.0, 20_000)]
    plain = rm.bootstrap_tail_statistics_paired(x, 0.99, 40, np.random.default_rng(11))
    weighted = rm.bootstrap_tail_statistics_paired(x, 0.99, 40, np.random.default_rng(11),
                                                   weights=[np.full(20_000, 1 / 20_000)] * 2)
    np.testing.assert_allclose(weighted, plain, rtol=1e-9)


def test_weighted_tail_weight_bootstrap_matches_its_statistics() -> None:
    p = _portfolio(np.full(60, 0.02), 0.2)
    smp = sim.ImportanceSampling(sim.StudentTCopula(6.0), (-1.0, -0.6, -0.4, -0.3, -0.2, -0.1), 0.3, 0.8)
    res = sim.simulate(p, _sector_model(p), smp, 30_000, (99, 12))
    tb = al.bootstrap_tail_weights([res.total_loss], (0.999,), 30, np.random.default_rng(2), weights=[res.weights])[(0, 0.999)]
    stats = rm.bootstrap_tail_statistics_paired([res.total_loss], 0.999, 30, np.random.default_rng(2), weights=[res.weights])
    np.testing.assert_allclose(tb.var, stats[:, 0, 1])
    np.testing.assert_allclose(tb.es, stats[:, 0, 2], rtol=1e-10)
    np.testing.assert_allclose(tb.el, stats[:, 0, 0], rtol=1e-10)
    np.testing.assert_allclose(tb.q.sum(axis=1), 1.0)


def test_weighted_exceedance_probability_and_ess() -> None:
    x = np.arange(1000.0)
    p, lo, hi, se = rm.weighted_exceedance_probability(x, 989.5)
    assert p == pytest.approx(0.01) and se == pytest.approx(np.sqrt(0.01 * 0.99 / 1000))
    assert lo < p < hi
    assert rm.effective_sample_size(np.ones(50)) == pytest.approx(50)
    assert rm.effective_sample_size(np.r_[np.ones(10), 0.0]) == pytest.approx(10)
