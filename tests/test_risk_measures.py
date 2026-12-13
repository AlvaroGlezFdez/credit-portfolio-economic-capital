"""Tests for weighted risk measures and their confidence intervals (bc4.risk_measures)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from bc4 import risk_measures as rm

# ---------------------------------------------------------------------------
# Hand-computed examples
# ---------------------------------------------------------------------------


def test_equal_weights_hand_example() -> None:
    x = [4.0, 1.0, 3.0, 2.0]
    assert rm.weighted_var(x, 0.5) == 2.0  # F(2) = 0.5
    assert rm.weighted_var(x, 0.75) == 3.0
    assert rm.weighted_var(x, 0.76) == 4.0
    assert rm.weighted_es(x, 0.75) == pytest.approx(4.0)  # mean of the worst 25%: {4}
    assert rm.weighted_es(x, 0.5) == pytest.approx(3.5)  # mean of {3, 4}
    assert rm.weighted_mean(x) == pytest.approx(2.5)


def test_non_uniform_weights_hand_example() -> None:
    x, w = [10.0, 20.0, 30.0], [0.5, 0.3, 0.2]  # F(10) = 0.5, F(20) = 0.8, F(30) = 1
    assert rm.weighted_var(x, 0.5, w) == 10.0
    assert rm.weighted_var(x, 0.7, w) == 20.0
    assert rm.weighted_var(x, 0.9, w) == 30.0
    # ES_0.7 = [0.2 x 30 + 20 x (0.8 - 0.7)] / 0.3: the atom at VaR is split
    assert rm.weighted_es(x, 0.7, w) == pytest.approx(8.0 / 0.3)
    assert rm.weighted_es(x, 0.5, w) == pytest.approx(12.0 / 0.5)
    assert rm.weighted_es(x, 0.9, w) == pytest.approx(30.0)
    assert rm.weighted_mean(x, w) == pytest.approx(17.0)


def test_weights_equal_to_repeated_observations() -> None:
    # Weights 0.5 / 0.3 / 0.2 are the same distribution as 5, 3 and 2 copies.
    x, w = np.array([10.0, 20.0, 30.0]), np.array([0.5, 0.3, 0.2])
    rep = np.repeat(x, [5, 3, 2])
    for a in (0.3, 0.5, 0.7, 0.85, 0.95):
        assert rm.weighted_var(x, a, w) == rm.weighted_var(rep, a)
        assert rm.weighted_es(x, a, w) == pytest.approx(rm.weighted_es(rep, a))


def test_weights_are_scale_invariant_and_order_free() -> None:
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=500), rng.uniform(0.1, 2.0, size=500)
    perm = rng.permutation(500)
    for a in (0.9, 0.99):
        assert rm.weighted_var(x, a, w) == rm.weighted_var(x[perm], a, 7.0 * w[perm])
        assert rm.weighted_es(x, a, w) == pytest.approx(rm.weighted_es(x[perm], a, 7.0 * w[perm]))


# ---------------------------------------------------------------------------
# Equal weights reproduce the usual empirical estimators
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("alpha", [0.9, 0.95, 0.99, 0.999])
def test_equal_weights_match_empirical_estimators(alpha: float) -> None:
    x = np.random.default_rng(1).lognormal(size=10_000)
    assert rm.weighted_var(x, alpha) == np.quantile(x, alpha, method="inverted_cdf")
    assert rm.weighted_var(x, alpha, np.ones_like(x)) == rm.weighted_var(x, alpha)
    k = round(x.size * (1 - alpha))
    assert rm.weighted_es(x, alpha) == pytest.approx(np.sort(x)[-k:].mean(), rel=1e-12)
    var, es = rm.var_es(x, alpha)
    assert es >= var


def test_tail_statistics_bundle() -> None:
    x = np.random.default_rng(2).normal(size=4000)
    el, var, es, ec = rm.tail_statistics(x, 0.99)
    assert el == pytest.approx(x.mean())
    assert var == rm.weighted_var(x, 0.99)
    assert es == pytest.approx(rm.weighted_es(x, 0.99))
    assert ec == pytest.approx(var - el)


def test_mean_standard_error_equal_weights() -> None:
    x = np.random.default_rng(3).normal(size=1000)
    assert rm.mean_standard_error(x) == pytest.approx(x.std(ddof=0) / np.sqrt(x.size))


def test_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        rm.weighted_var([1.0, 2.0], 1.0)
    with pytest.raises(ValueError):
        rm.weighted_var([1.0, 2.0], 0.5, [1.0, -1.0])
    with pytest.raises(ValueError):
        rm.weighted_es([1.0, 2.0], 0.5, [1.0])
    with pytest.raises(ValueError):
        rm.weighted_mean([])


# ---------------------------------------------------------------------------
# Confidence intervals
# ---------------------------------------------------------------------------


def test_order_statistic_ranks() -> None:
    lo, hi = rm.order_statistic_ranks(1_000_000, 0.999)
    assert lo < 999_000 < hi
    assert hi - lo == pytest.approx(2 * 1.96 * np.sqrt(1_000_000 * 0.999 * 0.001), abs=2)
    assert rm.order_statistic_ranks(10, 0.999) == (1, 10) or rm.order_statistic_ranks(10, 0.999)[1] == 10


def test_order_statistic_ci_covers_at_nominal_rate() -> None:
    rng = np.random.default_rng(4)
    alpha, n, reps = 0.99, 2_000, 400
    truth = norm.ppf(alpha)
    hits = sum(lo <= truth <= hi for lo, hi in (rm.quantile_ci(rng.standard_normal(n), alpha) for _ in range(reps)))
    assert 0.92 <= hits / reps <= 0.985


def test_fast_bootstrap_equals_full_bootstrap() -> None:
    x = np.random.default_rng(5).lognormal(size=20_000)
    fast = rm.bootstrap_tail_statistics(x, 0.99, 25, np.random.default_rng(7))
    r = np.random.default_rng(7)
    xs = np.sort(x)
    full = np.vstack([rm.tail_statistics(xs[r.integers(0, xs.size, xs.size)], 0.99) for _ in range(25)])
    np.testing.assert_allclose(fast, full, rtol=1e-12, atol=1e-12)


def test_bootstrap_with_weights_runs_and_brackets_estimate() -> None:
    rng = np.random.default_rng(6)
    x, w = rng.normal(size=3000), rng.uniform(0.5, 1.5, size=3000)
    draws = rm.bootstrap_tail_statistics(x, 0.95, 200, np.random.default_rng(8), weights=w)
    lo, hi = rm.percentile_interval(draws)
    est = rm.tail_statistics(x, 0.95, w)
    assert np.all(lo <= est) and np.all(est <= hi)
