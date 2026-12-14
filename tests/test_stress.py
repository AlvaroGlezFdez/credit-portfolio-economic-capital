"""Tests for Step 10: stressed PDs, the variants engine, exceedance intervals and the density counterfactuals."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bc4 import basel as bs
from bc4 import risk_measures as rm
from bc4 import simulation as sim
from bc4.steps import step10_stress_benchmark as s10

SECTORS = ("S0", "S1", "S2")
_C = np.array([[1.0, 0.5, 0.4], [0.5, 1.0, 0.45], [0.4, 0.45, 1.0]])


def _portfolio(n: int = 45, seed: int = 1) -> sim.SimulationPortfolio:
    r = np.random.default_rng(seed)
    return sim.SimulationPortfolio(
        loan_id=np.array([f"L{i}" for i in range(n)]), ead=r.uniform(0.5e6, 5e6, n), lgd=r.uniform(0.3, 0.5, n),
        pd=r.uniform(0.002, 0.2, n), rho=r.uniform(0.12, 0.24, n), sector=np.arange(n, dtype=np.int64) % 3,
        sector_names=SECTORS)


def _six(p: sim.SimulationPortfolio) -> sim.FactorModel:
    return sim.FactorModel.sector_factors(p.rho, p.sector, _C, SECTORS)


# ---------------------------------------------------------------------------
# Stressed PDs
# ---------------------------------------------------------------------------


def test_stressed_pd_is_capped() -> None:
    np.testing.assert_allclose(s10.stressed_pd([0.1, 0.5, 0.6, 0.9995], 2.0), [0.2, 0.999, 0.999, 0.999])
    np.testing.assert_allclose(s10.stressed_pd([0.01, 0.4], 3.0), [0.03, 0.999])
    assert s10.stressed_pd([0.02], 1.0)[0] == 0.02
    with pytest.raises(ValueError):
        s10.stressed_pd([0.1], 0.0)
    with pytest.raises(ValueError):
        s10.stressed_pd([0.1], 2.0, cap=1.0)


def test_el_scales_linearly_before_the_cap() -> None:
    p = _portfolio()
    assert p.pd.max() * 3 < s10.PD_CAP  # no loan hits the cap
    base = p.expected_loss
    for k in (1.5, 2.0, 3.0):
        assert replace(p, pd=s10.stressed_pd(p.pd, k)).expected_loss == pytest.approx(k * base, rel=1e-12)
    # with the cap binding, EL grows less than linearly
    high = replace(p, pd=np.full(p.n_loans, 0.6))
    assert replace(high, pd=s10.stressed_pd(high.pd, 3.0)).expected_loss < 3 * high.expected_loss


# ---------------------------------------------------------------------------
# simulate_variants: common random numbers
# ---------------------------------------------------------------------------


def test_simulate_variants_rows_equal_separate_simulations() -> None:
    p = _portfolio()
    base = _six(p)
    stressed_rho = _six(replace(p, rho=np.clip(p.rho * 0.8, 0.0, 0.99)))
    variants = [(0, p.pd), (0, s10.stressed_pd(p.pd, 2.0)), (1, s10.stressed_pd(p.pd, 2.0)), (0, s10.stressed_pd(p.pd, 3.0))]
    res = sim.simulate_variants(p, [base, stressed_rho], variants, sim.GaussianCopula(), 12_000, (98, 0), block_size=5_000)
    assert res.total_loss.shape == (4, 12_000)
    for row, (m, pd_) in enumerate(variants):
        single = sim.simulate(replace(p, pd=np.asarray(pd_)), [base, stressed_rho][m], sim.GaussianCopula(), 12_000, (98, 0),
                              block_size=5_000)
        np.testing.assert_array_equal(res.total_loss[row], single.total_loss)
    # higher PDs on the same draws: every loan that defaulted still defaults, so no year loses less
    assert np.all(res.total_loss[3] >= res.total_loss[1]) and np.all(res.total_loss[1] >= res.total_loss[0])


def test_simulate_variants_validation_and_cache(tmp_path: Path) -> None:
    p = _portfolio()
    fm = _six(p)
    with pytest.raises(ValueError):
        sim.simulate_variants(p, [fm], [(1, p.pd)], sim.GaussianCopula(), 100, (98, 1))
    with pytest.raises(ValueError):
        sim.simulate_variants(p, [fm], [(0, np.full(p.n_loans, 1.0))], sim.GaussianCopula(), 100, (98, 1))
    with pytest.raises(ValueError):
        sim.simulate_variants(p, [fm], [(0, p.pd[:-1])], sim.GaussianCopula(), 100, (98, 1))
    path = tmp_path / "v.npz"
    a, hit_a = sim.simulate_variants_cached(path, p, [fm], [(0, p.pd)], sim.GaussianCopula(), 2_000, (98, 1))
    b, hit_b = sim.simulate_variants_cached(path, p, [fm], [(0, p.pd)], sim.GaussianCopula(), 2_000, (98, 1))
    c, hit_c = sim.simulate_variants_cached(path, p, [fm], [(0, 2 * p.pd)], sim.GaussianCopula(), 2_000, (98, 1))
    assert (hit_a, hit_b, hit_c) == (False, True, False)
    np.testing.assert_array_equal(a.total_loss, b.total_loss)
    assert not np.array_equal(a.total_loss, c.total_loss)


# ---------------------------------------------------------------------------
# Exceedance probability
# ---------------------------------------------------------------------------


def test_binomial_interval_known_values() -> None:
    # Clopper-Pearson reference values
    assert rm.binomial_interval(0, 10) == pytest.approx((0.0, 0.308497), abs=1e-6)
    assert rm.binomial_interval(5, 10) == pytest.approx((0.187086, 0.812914), abs=1e-6)
    assert rm.binomial_interval(10, 10) == pytest.approx((0.691503, 1.0), abs=1e-6)
    lo, hi = rm.binomial_interval(1_000, 1_000_000)
    assert lo < 0.001 < hi and hi - lo == pytest.approx(2 * 1.96 * np.sqrt(0.001 * 0.999 / 1e6), rel=0.02)
    with pytest.raises(ValueError):
        rm.binomial_interval(3, 2)


def test_exceedance_probability_toy() -> None:
    losses = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0, 7.0, 8.0, 9.0])
    p, lo, hi = rm.exceedance_probability(losses, 5.0)  # strictly above 5: four of ten
    assert p == pytest.approx(0.4)
    assert (lo, hi) == pytest.approx(rm.binomial_interval(4, 10))
    assert rm.exceedance_probability(losses, 9.0)[0] == 0.0
    with pytest.raises(ValueError):
        rm.exceedance_probability(np.array([]), 1.0)


def test_exceedance_and_var_agree_at_the_target() -> None:
    # P(L > c) <= 0.1% exactly when VaR 99.9% <= c (the basis of the reverse stress test)
    x = np.random.default_rng(3).lognormal(0.0, 1.0, 20_000)
    var = rm.weighted_var(x, 0.999)
    assert rm.exceedance_probability(x, var)[0] <= 0.001
    below = np.max(x[x < var])
    assert rm.exceedance_probability(x, below)[0] > 0.001


# ---------------------------------------------------------------------------
# Density counterfactuals and the Santander extract
# ---------------------------------------------------------------------------


def _loans() -> pd.DataFrame:
    r = np.random.default_rng(4)
    n = 30
    return pd.DataFrame({"loan_id": [f"L{i}" for i in range(n)], "ead": r.uniform(1e5, 5e6, n), "pd": r.uniform(0.0003, 0.1, n),
                         "lgd": r.uniform(0.3, 0.5, n), "maturity": r.integers(1, 8, n).astype(float)})


def test_counterfactual_with_own_inputs_reproduces_step3_density() -> None:
    loans = _loans()
    irb = bs.irb_capital(loans)
    step3 = 100.0 * irb["rwa_eur"].sum() / loans["ead"].sum()
    r = s10.meridian_regulatory(loans)
    assert r["rwa_density_pct"] == pytest.approx(step3, rel=1e-12)
    same = s10.meridian_regulatory(loans.assign(lgd=loans["lgd"], maturity=loans["maturity"]))
    assert same["rwa_density_pct"] == pytest.approx(step3, rel=1e-12)
    # density is linear in LGD
    half = s10.meridian_regulatory(loans.assign(lgd=loans["lgd"] / 2))
    assert half["rwa_density_pct"] == pytest.approx(step3 / 2, rel=1e-12)


def test_santander_extract_is_consistent() -> None:
    t = s10.load_santander()
    s = s10.santander_summary(t).set_index("population")
    reported, nd = s.iloc[0], s.iloc[2]
    assert reported["ead_eur"] == pytest.approx(159_894e6)
    assert reported["pd_pct"] == 3.46 and reported["lgd_pct"] == 35.38 and reported["rwa_density_pct"] == 47.99
    assert nd["ead_eur"] == pytest.approx((159_894 - 3_149) * 1e6, abs=5e6)
    assert nd["pd_pct"] == pytest.approx(1.52, abs=0.01)


def test_santander_extract_fails_loudly_on_bad_rows(tmp_path: Path) -> None:
    t = pd.read_csv(s10.SANTANDER_CSV)
    t.loc[t["pd_range"] == "0.15 < 0.25", "ead_eur_m"] += 1_000
    bad = tmp_path / "bad.csv"
    t.to_csv(bad, index=False)
    with pytest.raises(ValueError):
        s10.load_santander(bad)
