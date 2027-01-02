"""Day 4: outcome metrics for a crisis, measured on the environment's current state.

Shortfalls are in the same arbitrary currency units as the balance sheets and
count only banks that are still alive; a failed bank's own shortfall is already
captured by the default count.
"""

import numpy as np

import config


def n_defaults(env) -> int:
    """Number of banks that have failed."""
    return int((~env.alive).sum())


def capital_shortfall(env) -> float:
    """Total capital alive banks are missing relative to the minimum ratio."""
    need = config.MIN_CAPITAL_RATIO * env.total_assets - env.capital
    return float(np.clip(need, 0.0, None)[env.alive].sum())


def liquidity_shortfall(env) -> float:
    """Total liquid assets alive banks are missing relative to the minimum ratio."""
    need = config.MIN_LIQUIDITY_RATIO * env.total_assets - env.liquid
    return float(np.clip(need, 0.0, None)[env.alive].sum())


def price_decline(env) -> float:
    """Average fall in asset prices across classes (0 = no fall, 1 = worthless)."""
    return float(np.mean(1.0 - env.prices))


def summary(env) -> dict:
    return {
        "n_defaults": n_defaults(env),
        "capital_shortfall": capital_shortfall(env),
        "liquidity_shortfall": liquidity_shortfall(env),
        "price_decline": price_decline(env),
    }