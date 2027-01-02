"""Day 4: baseline behaviour models and a crisis runner.

A policy is a function `policy(env) -> actions`, where actions is an int array
with one entry per bank (indices into config.ACTIONS). Failed banks are ignored
by the environment, so policies do not need to filter them out.

  static      every bank holds, whatever happens (behaviour never changes)
  rule_based  banks react to fixed thresholds: sell assets when capital is low,
              recall interbank loans when liquidity is low
  rule_liquidity  the same liquidity rule without the asset-sale rule

The RL agents on Day 5 plug into the same `run_crisis` as a third policy.
"""

import numpy as np

import env as E
import metrics

# Trigger levels sit between the regulatory minimums (8% capital, 10% liquidity)
# and the starting ratios (at least 10% and 12%): an early-warning buffer.
CAP_TRIGGER = 0.09
LIQ_TRIGGER = 0.11


def static_policy(env):
    return np.full(env.n_banks, E.ACTION_HOLD)


def rule_based_policy(env, cap_trigger=CAP_TRIGGER, liq_trigger=LIQ_TRIGGER):
    """Capital below trigger -> sell assets; else liquidity below trigger -> hoard."""
    actions = np.full(env.n_banks, E.ACTION_HOLD)
    low_liquidity = env.liquidity_ratio < liq_trigger
    low_capital = env.capital_ratio < cap_trigger
    actions[low_liquidity] = E.ACTION_HOARD
    actions[low_capital] = E.ACTION_SELL          # capital problems take priority
    return actions


def liquidity_rule_policy(env, liq_trigger=LIQ_TRIGGER):
    """Liquidity below trigger -> hoard (recall interbank loans); never sell assets.

    Included because selling into a falling market is itself a source of stress:
    without it, the rule-based model would be an unfairly weak benchmark.
    """
    actions = np.full(env.n_banks, E.ACTION_HOLD)
    actions[env.liquidity_ratio < liq_trigger] = E.ACTION_HOARD
    return actions


POLICIES = {
    "static": static_policy,
    "rule_based": rule_based_policy,
    "rule_liquidity": liquidity_rule_policy,
}


def run_crisis(policy, shock, seed, n_banks=None, max_steps=None):
    """Play one crisis from reset to done and return its outcome metrics."""
    kwargs = {}
    if max_steps is not None:
        kwargs["max_steps"] = max_steps
    env = E.StressEnv(n_banks=n_banks, **kwargs)
    env.reset(seed=seed, shock=shock)

    n_actions = 0
    done = False
    while not done:
        actions = policy(env)
        n_actions += int(((actions != E.ACTION_HOLD) & env.alive).sum())
        _, done = env.step(actions)

    return {"rounds": env.t, "n_actions": n_actions, **metrics.summary(env)}