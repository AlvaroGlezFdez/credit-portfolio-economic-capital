"""Tests for bc4.raroc: RAROC, hurdle spreads, the Step 9 action rule and the exit alternative."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bc4 import economics as eco
from bc4 import raroc as rr


def _toy_loans() -> pd.DataFrame:
    return pd.DataFrame({
        "loan_id": ["A", "B", "C"],
        "ead": [10_000_000.0, 4_000_000.0, 1_000_000.0],
        "pd": [0.01, 0.002, 0.04],
        "lgd": [0.40, 0.45, 0.35],
        "spread_bps": [180.0, 110.0, 400.0],
    })


def test_raroc_hand_example() -> None:
    # loan A: spread income 180 bps x 10 M = 180,000; EL 1% x 40% x 10 M = 40,000;
    # operating cost 0.35% x 10 M = 35,000 -> net income 105,000; capital 700,000 -> 15%
    loans = _toy_loans()
    ni = eco.net_income(loans)
    assert ni.iloc[0] == pytest.approx(105_000.0)
    assert rr.raroc(ni.iloc[0], 700_000.0) == pytest.approx(0.15)
    assert rr.raroc([2.0, -1.0], [10.0, 4.0]) == pytest.approx([0.2, -0.25])


def test_raroc_rejects_non_positive_capital() -> None:
    with pytest.raises(ValueError):
        rr.raroc(1.0, 0.0)


def test_required_spread_brings_raroc_exactly_to_hurdle() -> None:
    loans = _toy_loans()
    capital = np.array([900_000.0, 150_000.0, 120_000.0])
    el = (loans["pd"] * loans["lgd"] * loans["ead"]).to_numpy()
    star = rr.required_spread_bps(loans["ead"], el, capital, hurdle=0.15)
    repriced = loans.assign(spread_bps=star)
    np.testing.assert_allclose(rr.raroc(eco.net_income(repriced), capital), 0.15, rtol=1e-12)
    # the repricing is the difference between the hurdle spread and the current one
    np.testing.assert_allclose(rr.repricing_bps(loans["ead"], eco.net_income(loans), capital),
                               star - loans["spread_bps"].to_numpy(), atol=1e-9)


def test_required_spread_for_a_group_uses_the_ead_weighted_spread() -> None:
    loans = _toy_loans()
    capital = np.array([900_000.0, 150_000.0, 120_000.0])
    g = eco.economics_by_group(loans.assign(sector="Energy"), "sector").loc["Energy"]
    star = float(rr.required_spread_bps(g["ead_eur"], g["el_eur"], capital.sum()))
    shift = star - g["spread_bps"]
    repriced = loans.assign(spread_bps=loans["spread_bps"] + shift)  # same bps added to every loan
    assert eco.net_income(repriced).sum() / capital.sum() == pytest.approx(0.15, rel=1e-12)
    assert float(rr.repricing_bps(g["ead_eur"], g["net_income_eur"], capital.sum())) == pytest.approx(shift)


@pytest.mark.parametrize(("reg", "econ", "gap", "expected"), [
    (0.16, 0.30, -5.0, rr.GROW),
    (0.15, 0.15, 0.0, rr.GROW),  # both at the hurdle: met
    (0.14, 0.20, 15.0, rr.HOLD),  # the threshold itself is still a hold
    (0.14, 0.20, 15.01, rr.REPRICE),
    (0.10, 0.1499, 40.0, rr.REPRICE_AND_REDUCE),
    (0.20, 0.10, -10.0, rr.REPRICE_AND_REDUCE),  # economic capital below the hurdle comes first
])
def test_action_rule(reg: float, econ: float, gap: float, expected: str) -> None:
    assert rr.action(reg, econ, gap) == expected


def test_action_rejects_nan_and_vectorises() -> None:
    with pytest.raises(ValueError):
        rr.action(np.nan, 0.2, 0.0)
    assert rr.actions([0.2, 0.1], [0.3, 0.1], [0.0, 30.0]) == [rr.GROW, rr.REPRICE_AND_REDUCE]


def test_target_spread() -> None:
    assert rr.target_spread_bps(rr.GROW, 150.0, 140.0, 120.0) == 150.0
    assert rr.target_spread_bps(rr.HOLD, 150.0, 160.0, 120.0) == 150.0
    assert rr.target_spread_bps(rr.REPRICE, 150.0, 180.0, 120.0) == 180.0
    assert rr.target_spread_bps(rr.REPRICE_AND_REDUCE, 150.0, 180.0, 200.0) == 200.0
    with pytest.raises(ValueError):
        rr.target_spread_bps("Sell", 1.0, 1.0, 1.0)


def test_income_gap() -> None:
    np.testing.assert_allclose(rr.income_gap([1.0, 2.0], [10.0, 10.0], 0.15), [0.5, 0.0])


def test_exit_to_hurdle_hand_example() -> None:
    # RAROCs: 30%, 10%, 6%, -10%. Exiting the -10% loan leaves (3 + 1 + 0.6) / 30 = 15.3% -> stop.
    ni = np.array([3.0, 1.0, 0.6, -1.0])
    cap = np.array([10.0, 10.0, 10.0, 10.0])
    ead = np.array([100.0, 200.0, 300.0, 400.0])
    out = rr.exit_to_hurdle(ni, cap, ead, 0.15)
    assert out["n_loans_exited"] == 1
    assert out["ead_exited_eur"] == 400.0
    assert out["net_income_forgone_eur"] == -1.0
    assert out["capital_freed_eur"] == 10.0
    assert out["raroc_after"] == pytest.approx(4.6 / 30)
    # a stricter hurdle needs one more exit: (3 + 1) / 20 = 20%
    assert rr.exit_to_hurdle(ni, cap, ead, 0.18)["n_loans_exited"] == 2


def test_exit_to_hurdle_nothing_to_exit_and_impossible() -> None:
    ni, cap, ead = np.array([2.0, 3.0]), np.array([10.0, 10.0]), np.array([1.0, 1.0])
    assert rr.exit_to_hurdle(ni, cap, ead, 0.15)["n_loans_exited"] == 0
    with pytest.raises(ValueError):
        rr.exit_to_hurdle(np.array([0.1, 0.2]), cap, ead, 0.15)
    with pytest.raises(ValueError):
        rr.exit_to_hurdle(ni, cap[:1], ead, 0.15)
