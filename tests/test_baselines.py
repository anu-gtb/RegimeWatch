import numpy as np
import pandas as pd
import pytest

import config
import env as E
from baselines import (POLICIES, liquidity_rule_policy, rule_based_policy,
                       run_crisis, static_policy)
from env import SHOCKS, StressEnv
from experiments import main, run_experiment

HOLD, SELL, HOARD = E.ACTION_HOLD, E.ACTION_SELL, E.ACTION_HOARD


def fresh(seed=5, shock=None):
    e = StressEnv()
    e.reset(seed=seed, shock=shock)
    return e


# ------------------------------------------------------------------ policies
def test_static_policy_always_holds():
    e = fresh(shock=SHOCKS["severe"])
    assert (static_policy(e) == HOLD).all()
    assert static_policy(e).shape == (config.N_BANKS,)


def test_static_run_matches_plain_environment_steps():
    """run_crisis with the static policy must reproduce stepping the env directly."""
    result = run_crisis(static_policy, SHOCKS["severe"], seed=1003)
    e = fresh(seed=1003, shock=SHOCKS["severe"])
    done = False
    while not done:
        _, done = e.step()
    assert result["n_defaults"] == int((~e.alive).sum())
    assert result["rounds"] == e.t
    assert result["n_actions"] == 0


def test_rule_based_sells_when_capital_is_low():
    e = fresh()
    e.capital[2] = 0.05 * e.total_assets[2]
    a = rule_based_policy(e)
    assert a[2] == SELL
    assert (np.delete(a, 2) == HOLD).all()


def test_rule_based_hoards_when_only_liquidity_is_low():
    e = fresh()
    e.liquid[4] = 0.05 * e.total_assets[4]
    a = rule_based_policy(e)
    assert a[4] == HOARD
    assert (np.delete(a, 4) == HOLD).all()


def test_rule_based_capital_problem_beats_liquidity_problem():
    e = fresh()
    e.capital[1] = 0.05 * e.total_assets[1]
    e.liquid[1] = 0.05 * e.total_assets[1]
    assert rule_based_policy(e)[1] == SELL


def test_rule_based_is_quiet_in_a_healthy_system():
    assert (rule_based_policy(fresh()) == HOLD).all()


def test_rule_based_thresholds_can_be_changed():
    e = fresh()                                    # capital ratios are 10-14%
    assert (rule_based_policy(e, cap_trigger=0.5) == SELL).all()


def test_liquidity_rule_never_sells():
    e = fresh()
    e.capital[:] = 0.01 * e.total_assets           # awful capital everywhere
    e.liquid[3] = 0.05 * e.total_assets[3]
    a = liquidity_rule_policy(e)
    assert (a != SELL).all()
    assert a[3] == HOARD


def test_policies_registry():
    assert set(POLICIES) == {"static", "rule_based", "rule_liquidity"}


# --------------------------------------------------------------- run_crisis
def test_run_crisis_returns_expected_fields():
    r = run_crisis(rule_based_policy, SHOCKS["severe"], seed=1000)
    assert set(r) == {"rounds", "n_actions", "n_defaults", "capital_shortfall",
                      "liquidity_shortfall", "price_decline"}
    assert 1 <= r["rounds"] <= E.MAX_STEPS
    assert 0 <= r["n_defaults"] <= config.N_BANKS
    assert r["capital_shortfall"] >= 0 and r["liquidity_shortfall"] >= 0
    assert 0 <= r["price_decline"] <= 1


def test_run_crisis_is_deterministic():
    a = run_crisis(rule_based_policy, SHOCKS["combined"], seed=1007)
    b = run_crisis(rule_based_policy, SHOCKS["combined"], seed=1007)
    assert a == b


def test_rule_based_acts_under_stress_but_not_without():
    calm = run_crisis(rule_based_policy, E.Shock(), seed=1000)
    stressed = run_crisis(rule_based_policy, SHOCKS["severe"], seed=1000)
    assert calm["n_actions"] == 0
    assert stressed["n_actions"] > 0


def test_actions_count_only_alive_banks():
    """A policy that always sells can only be counted for banks that are alive."""
    def always_sell(env):
        return np.full(env.n_banks, SELL)
    r = run_crisis(always_sell, SHOCKS["severe"], seed=1000)
    assert r["n_actions"] <= r["rounds"] * config.N_BANKS


def test_running_more_severe_shocks_does_not_reduce_static_defaults():
    def total(shock):
        return sum(run_crisis(static_policy, SHOCKS[shock], s)["n_defaults"]
                   for s in range(1000, 1015))
    assert total("mild") <= total("severe") <= total("combined")


# -------------------------------------------------------------- experiments
def test_run_experiment_shape_and_columns():
    df = run_experiment(seeds=range(1000, 1003))
    assert len(df) == 3 * len(SHOCKS) * len(POLICIES)
    assert {"model", "shock", "seed", "n_defaults", "capital_shortfall",
            "liquidity_shortfall", "price_decline"} <= set(df.columns)
    assert set(df["model"]) == set(POLICIES)


def test_run_experiment_is_reproducible():
    a = run_experiment(seeds=range(1000, 1003))
    b = run_experiment(seeds=range(1000, 1003))
    pd.testing.assert_frame_equal(a, b)


def test_all_models_face_identical_systems():
    """Same seed and shock must start every model from the same crisis, so with
    no actions taken the outcomes would be identical. Spot check: a policy that
    always holds gives the static results."""
    df = run_experiment(policies={"static": static_policy, "also_hold": static_policy},
                        shocks={"severe": SHOCKS["severe"]}, seeds=range(1000, 1004))
    a = df[df.model == "static"].drop(columns="model").reset_index(drop=True)
    b = df[df.model == "also_hold"].drop(columns="model").reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_main_writes_csv(tmp_path, monkeypatch, capsys):
    import experiments
    monkeypatch.setattr(experiments, "EVAL_SEEDS", range(1000, 1002))
    monkeypatch.setattr(experiments, "run_experiment",
                        lambda: run_experiment(seeds=range(1000, 1002)))
    path = tmp_path / "out" / "baselines.csv"
    main(str(path))
    df = pd.read_csv(path)
    assert len(df) == 2 * len(SHOCKS) * len(POLICIES)
    assert "Saved" in capsys.readouterr().out