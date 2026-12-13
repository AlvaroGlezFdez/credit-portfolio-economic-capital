"""Tests for the Euler (expected-shortfall) allocation (bc4.allocation) and the tail replay (Step 8)."""

from __future__ import annotations

import numpy as np
import pytest

from bc4 import allocation as al
from bc4 import risk_measures as rm
from bc4 import simulation as sim


def _toy(n: int = 4_000, k: int = 4, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    common = r.lognormal(size=n)
    comp = np.column_stack([r.lognormal(size=n) * (j + 1) + common * (k - j) for j in range(k)])
    return comp.sum(axis=1), comp


# ---------------------------------------------------------------------------
# Tail weights
# ---------------------------------------------------------------------------


def test_tail_weights_hand_example() -> None:
    x = np.arange(1.0, 11.0)
    q, var = al.tail_weights(x, 0.8)
    assert var == 8.0
    np.testing.assert_allclose(q, [0] * 8 + [0.5, 0.5])
    assert q @ x == pytest.approx(rm.weighted_es(x, 0.8)) == pytest.approx(9.5)


def test_tail_weights_split_the_atom_at_var() -> None:
    x = np.array([1.0, 2.0, 3.0, 3.0, 3.0])
    q, var = al.tail_weights(x, 0.5)
    assert var == 3.0
    np.testing.assert_allclose(q, [0, 0, 1 / 3, 1 / 3, 1 / 3])
    # an atom that only partly belongs to the tail
    y = np.array([1.0, 2.0, 3.0, 3.0, 5.0])
    qy, _ = al.tail_weights(y, 0.7)  # F(3) = 0.8, so 0.1 of the 0.4 atom is in the tail, plus 0.2 at 5
    np.testing.assert_allclose(qy, [0, 0, 1 / 6, 1 / 6, 2 / 3])
    assert qy @ y == pytest.approx(rm.weighted_es(y, 0.7))


@pytest.mark.parametrize("alpha", [0.9, 0.99, 0.999])
def test_tail_weights_reproduce_es_equal_and_unequal_weights(alpha: float) -> None:
    total, _ = _toy()
    w = np.random.default_rng(1).uniform(0.2, 3.0, total.size)
    for weights in (None, w):
        q, var = al.tail_weights(total, alpha, weights)
        assert q.sum() == pytest.approx(1.0)
        assert np.all(q >= 0)
        assert q @ total == pytest.approx(rm.weighted_es(total, alpha, weights), rel=1e-12)
        assert var == rm.weighted_var(total, alpha, weights)


# ---------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weighted", [False, True])
def test_allocation_adds_up(weighted: bool) -> None:
    total, comp = _toy()
    w = np.random.default_rng(2).uniform(0.2, 3.0, total.size) if weighted else None
    table, t = al.allocation_table(total, comp, ["a", "b", "c", "d"], 0.99, w)
    assert table["tail_share_pct"].sum() == pytest.approx(100.0)
    assert table["es_contribution_eur"].sum() == pytest.approx(t["es"])
    assert table["euler_es_ec_eur"].sum() == pytest.approx(t["es_minus_el"])
    assert table["statement_ec_eur"].sum() == pytest.approx(t["es_minus_el"])
    assert table["headline_ec_eur"].sum() == pytest.approx(t["var_minus_el"])
    assert table["el_eur"].sum() == pytest.approx(t["el"])
    assert t["es"] == pytest.approx(rm.weighted_es(total, 0.99, w))
    assert t["var"] == rm.weighted_var(total, 0.99, w)


def test_weights_equal_repeated_scenarios() -> None:
    total, comp = _toy(n=500)
    reps = np.random.default_rng(3).integers(1, 4, total.size)
    a, _ = al.allocation_table(total, comp, list("abcd"), 0.95, reps.astype(float))
    b, _ = al.allocation_table(np.repeat(total, reps), np.repeat(comp, reps, axis=0), list("abcd"), 0.95)
    np.testing.assert_allclose(a.drop(columns="component").to_numpy(), b.drop(columns="component").to_numpy(), rtol=1e-10)


def test_euler_contribution_of_a_scaled_component() -> None:
    total, comp = _toy()
    es_c = al.euler_contributions(total, comp, 0.99)
    # the contribution of the whole portfolio is ES itself, and contributions are linear
    assert al.euler_contributions(total, total[:, None], 0.99)[0] == pytest.approx(rm.weighted_es(total, 0.99))
    np.testing.assert_allclose(al.euler_contributions(total, 2 * comp, 0.99), 2 * es_c)
    with pytest.raises(ValueError):
        al.euler_contributions(total, comp[:-1], 0.99)


# ---------------------------------------------------------------------------
# Bootstrap of the tail weights
# ---------------------------------------------------------------------------


def test_bootstrap_tail_weights_match_paired_tail_statistics() -> None:
    total, comp = _toy(n=20_000)
    other = total * 0.7 + np.random.default_rng(4).lognormal(size=total.size)
    out = al.bootstrap_tail_weights([total, other], (0.99, 0.995), 15, np.random.default_rng(9))
    for a in (0.99, 0.995):
        ref = rm.bootstrap_tail_statistics_paired([total, other], a, 15, np.random.default_rng(9))
        for i in (0, 1):
            tb = out[(i, a)]
            np.testing.assert_allclose(tb.el, ref[:, i, 0], rtol=1e-12)
            np.testing.assert_allclose(tb.var, ref[:, i, 1], rtol=1e-12)
            np.testing.assert_allclose(tb.es, ref[:, i, 2], rtol=1e-12)
            np.testing.assert_allclose(tb.q.sum(axis=1), 1.0)
    tb = out[(0, 0.99)]
    shares = tb.shares(comp[tb.top_idx])
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    # resample by resample, the contributions equal a full allocation of the resampled data
    g = np.random.default_rng(9)
    for b in range(3):
        idx = g.integers(0, total.size, total.size)
        full = al.euler_contributions(total[idx], comp[idx], 0.99)
        np.testing.assert_allclose(tb.contributions(comp[tb.top_idx])[b], full, rtol=1e-10)


# ---------------------------------------------------------------------------
# Replay of the default indicators
# ---------------------------------------------------------------------------


def test_replay_defaults_reproduces_the_simulation() -> None:
    r = np.random.default_rng(5)
    n = 40
    p = sim.SimulationPortfolio(loan_id=np.array([f"L{i}" for i in range(n)]), ead=r.uniform(0.5e6, 3e6, n),
                                lgd=np.full(n, 0.45), pd=r.uniform(0.005, 0.1, n), rho=np.full(n, 0.2),
                                sector=np.arange(n, dtype=np.int64) % 6)
    fm = sim.FactorModel.single_factor(p.rho)
    full = sim.simulate(p, fm, sim.GaussianCopula(), 9_000, (96, 0), block_size=2_000, track=np.arange(n))
    scen = np.array([8_999, 0, 4_321, 2_000, 1_999, 4_321])  # any order, block edges, repeats
    defaults, total = sim.replay_defaults(p, fm, sim.GaussianCopula(), 9_000, (96, 0), scen, block_size=2_000)
    np.testing.assert_array_equal(defaults, full.tracked_defaults[scen])
    np.testing.assert_array_equal(total, full.total_loss[scen])
    with pytest.raises(ValueError):
        sim.replay_defaults(p, fm, sim.GaussianCopula(), 9_000, (96, 0), np.array([9_000]))
