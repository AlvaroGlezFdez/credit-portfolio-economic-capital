"""Tests for Step 7: the multi-model engine (simulate_many) and the correlation-sensitivity helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bc4 import risk_measures as rm
from bc4 import simulation as sim
from bc4.steps import step07_sensitivity as s7

SECTORS = ("S0", "S1", "S2", "S3", "S4", "S5")
_C = np.array([
    [1.00, 0.55, 0.45, 0.65, 0.60, 0.40],
    [0.55, 1.00, 0.50, 0.50, 0.50, 0.45],
    [0.45, 0.50, 1.00, 0.45, 0.45, 0.45],
    [0.65, 0.50, 0.45, 1.00, 0.55, 0.40],
    [0.60, 0.50, 0.45, 0.55, 1.00, 0.40],
    [0.40, 0.45, 0.45, 0.40, 0.40, 1.00],
])


def _portfolio(n: int = 60, seed: int = 0, pd_: float | None = None, ead: float | None = None) -> sim.SimulationPortfolio:
    r = np.random.default_rng(seed)
    return sim.SimulationPortfolio(
        loan_id=np.array([f"L{i}" for i in range(n)]),
        ead=np.full(n, ead) if ead is not None else r.uniform(0.5e6, 5e6, n),
        lgd=np.full(n, 0.45),
        pd=np.full(n, pd_) if pd_ is not None else r.uniform(0.002, 0.08, n),
        rho=np.full(n, 0.15),
        sector=np.arange(n, dtype=np.int64) % 6,
        sector_names=SECTORS,
    )


def _one(p: sim.SimulationPortfolio, rho: float) -> sim.FactorModel:
    return sim.FactorModel.single_factor(np.full(p.n_loans, rho))


def _six(p: sim.SimulationPortfolio, rho: float) -> sim.FactorModel:
    return sim.FactorModel.sector_factors(np.full(p.n_loans, rho), p.sector, _C, SECTORS)


# ---------------------------------------------------------------------------
# simulate_many: same numbers as separate runs
# ---------------------------------------------------------------------------


def test_simulate_many_rows_equal_separate_simulations() -> None:
    p = _portfolio()
    models = [_one(p, 0.0), _six(p, 0.12), _one(p, 0.12), sim.FactorModel.single_factor(np.linspace(0.12, 0.24, p.n_loans)),
              _six(p, 0.24)]
    many = sim.simulate_many(p, models, sim.GaussianCopula(), 12_000, (97, 0), block_size=5_000)  # several blocks
    assert many.total_loss.shape == (5, 12_000) and many.n_scenarios == 12_000
    for k, fm in enumerate(models):
        single = sim.simulate(p, fm, sim.GaussianCopula(), 12_000, (97, 0), block_size=5_000)
        np.testing.assert_array_equal(many.total_loss[k], single.total_loss)


def test_rho_zero_is_the_same_in_both_models() -> None:
    p = _portfolio()
    many = sim.simulate_many(p, [_one(p, 0.0), _six(p, 0.0)], sim.GaussianCopula(), 8_000, (97, 1), block_size=3_000)
    np.testing.assert_array_equal(many.total_loss[0], many.total_loss[1])


def test_simulate_many_validates_inputs() -> None:
    p = _portfolio()
    with pytest.raises(ValueError):
        sim.simulate_many(p, [], sim.GaussianCopula(), 100, (1, 0))
    with pytest.raises(ValueError):
        sim.simulate_many(p, [_one(_portfolio(n=10), 0.1)], sim.GaussianCopula(), 100, (1, 0))
    with pytest.raises(ValueError):
        sim.simulate_many(p, [_one(p, 0.1)], sim.GaussianCopula(), 100, (1, 0), model_names=["a", "b"])


def test_simulate_many_cache(tmp_path: Path) -> None:
    p = _portfolio()
    models = [_one(p, 0.08), _six(p, 0.08)]
    path = tmp_path / "grid.npz"
    a, hit_a = sim.simulate_many_cached(path, p, models, sim.GaussianCopula(), 3_000, (97, 2), 1_000, model_names=["x", "y"])
    b, hit_b = sim.simulate_many_cached(path, p, models, sim.GaussianCopula(), 3_000, (97, 2), 1_000, model_names=["x", "y"])
    assert (hit_a, hit_b) == (False, True)
    np.testing.assert_array_equal(a.total_loss, b.total_loss)
    assert b.model_names == ("x", "y") and b.meta["key"] == a.meta["key"]
    _, hit_c = sim.simulate_many_cached(path, p, [_one(p, 0.10), _six(p, 0.08)], sim.GaussianCopula(), 3_000, (97, 2), 1_000)
    assert not hit_c  # a different rho is a different key


# ---------------------------------------------------------------------------
# What the statement's experiment must show
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def homogeneous_grid() -> tuple[sim.SimulationPortfolio, tuple[float, ...], sim.MultiModelLosses]:
    p = _portfolio(n=400, pd_=0.01, ead=1e6)
    rhos = (0.0, 0.08, 0.16, 0.24)
    grid = sim.simulate_many(p, [_one(p, r) for r in rhos], sim.GaussianCopula(), 60_000, (97, 3))
    return p, rhos, grid


def test_ec_increases_with_rho(homogeneous_grid: tuple) -> None:
    _, _, grid = homogeneous_grid
    ec = np.array([rm.tail_statistics(x, 0.999)[3] for x in grid.total_loss])
    assert np.all(np.diff(ec) > 0)
    assert ec[-1] > 2 * ec[1]  # 24% vs 8%: a large, not a marginal, effect


def test_el_does_not_depend_on_rho(homogeneous_grid: tuple) -> None:
    p, _, grid = homogeneous_grid
    for x in grid.total_loss:
        assert rm.weighted_mean(x) == pytest.approx(p.expected_loss, abs=4 * rm.mean_standard_error(x))


def test_rho_zero_variance_equals_independent_defaults(homogeneous_grid: tuple) -> None:
    p, _, grid = homogeneous_grid
    x = grid.total_loss[0]
    theory = s7.independent_loss_variance(p.ead, p.lgd, p.pd)
    sample = x.var()
    se = np.sqrt((np.mean((x - x.mean()) ** 4) - sample**2) / x.size)  # standard error of the sample variance
    assert sample == pytest.approx(theory, abs=4 * se)
    assert grid.total_loss[1].var() > 2 * theory  # with correlation the variance is far larger


def test_independent_loss_variance_hand_example() -> None:
    # two loans: (EAD LGD)^2 PD (1 - PD) = 100^2 * 0.1 * 0.9 + 50^2 * 0.5 * 0.5
    assert s7.independent_loss_variance(np.array([200.0, 100.0]), np.array([0.5, 0.5]), np.array([0.1, 0.5])) \
        == pytest.approx(900.0 + 625.0)


# ---------------------------------------------------------------------------
# Break-even interpolation
# ---------------------------------------------------------------------------


def test_crossing_interpolates_linearly() -> None:
    x = np.array([0.0, 2.0, 4.0, 6.0])
    y = np.array([10.0, 20.0, 40.0, 50.0])
    assert s7.crossing(x, y, 30.0) == pytest.approx(3.0)
    assert s7.crossing(x, y, 40.0) == pytest.approx(4.0)
    assert np.isnan(s7.crossing(x, y, 60.0))  # never reached on the grid
    assert np.isnan(s7.crossing(x, y, 5.0))   # already above at the first grid point
    # first crossing from below when the curve is noisy
    assert s7.crossing(x, np.array([10.0, 31.0, 29.0, 50.0]), 30.0) == pytest.approx(40 / 21)


def test_common_rho_model_shapes() -> None:
    p = _portfolio()
    one, six = s7.common_rho_model("one_factor", 0.18, p, _C), s7.common_rho_model("six_sectors", 0.18, p, _C)
    np.testing.assert_allclose(one.systematic_variance, 0.18)
    np.testing.assert_allclose(six.systematic_variance, 0.18)
    assert (one.n_factors, six.n_factors) == (1, 6)
    with pytest.raises(ValueError):
        s7.common_rho_model("t_copula", 0.18, p, _C)


def test_grid_contains_the_statement_points() -> None:
    assert set(s7.STATEMENT_RHOS) <= set(s7.RHO_GRID)
    for a, b in s7.DOUBLING_PAIRS:
        assert b == pytest.approx(2 * a) and {a, b} <= set(s7.RHO_GRID)
