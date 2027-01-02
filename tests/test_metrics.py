import numpy as np
import pytest

import config
import metrics
from env import StressEnv


def fresh(seed=5):
    e = StressEnv()
    e.reset(seed=seed)
    return e


def test_healthy_system_has_zero_metrics():
    e = fresh()
    assert metrics.summary(e) == {
        "n_defaults": 0, "capital_shortfall": 0.0,
        "liquidity_shortfall": 0.0, "price_decline": 0.0}


def test_n_defaults_counts_failed_banks():
    e = fresh()
    e.alive[[0, 3, 7]] = False
    assert metrics.n_defaults(e) == 3


def test_capital_shortfall_is_exact():
    e = fresh()
    a = e.total_assets[2]
    e.capital[2] = 0.5 * config.MIN_CAPITAL_RATIO * a
    assert metrics.capital_shortfall(e) == pytest.approx(
        0.5 * config.MIN_CAPITAL_RATIO * e.total_assets[2])


def test_capital_shortfall_adds_up_across_banks():
    e = fresh()
    for b in (1, 4):
        e.capital[b] = 0.0
    expected = config.MIN_CAPITAL_RATIO * e.total_assets[[1, 4]].sum()
    assert metrics.capital_shortfall(e) == pytest.approx(expected)


def test_liquidity_shortfall_is_exact():
    e = fresh()
    e.liquid[6] = 0.0
    assert metrics.liquidity_shortfall(e) == pytest.approx(
        config.MIN_LIQUIDITY_RATIO * e.total_assets[6])


def test_shortfalls_ignore_failed_banks():
    e = fresh()
    e.capital[0] = -50.0
    e.liquid[0] = 0.0
    e.alive[0] = False
    assert metrics.capital_shortfall(e) == 0.0
    assert metrics.liquidity_shortfall(e) == 0.0


def test_surplus_does_not_offset_shortfall():
    e = fresh()
    e.capital[0] = 0.0                        # bank 0 short of capital
    e.capital[1] *= 5                         # bank 1 has lots of spare capital
    assert metrics.capital_shortfall(e) == pytest.approx(
        config.MIN_CAPITAL_RATIO * e.total_assets[0] * 1.0, rel=1e-6)


def test_price_decline_is_average_fall():
    e = fresh()
    e.prices = np.array([1.0, 0.7, 0.4])
    assert metrics.price_decline(e) == pytest.approx((0.0 + 0.3 + 0.6) / 3)