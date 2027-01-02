"""Day 4: run every behaviour model on every shock across many seeds.

    python experiments.py            # writes results/baselines.csv

Evaluation seeds start at 1000 so that the RL agents, which will train on
other seeds (Day 6), are never tested on systems they have already seen.
"""

import os

import pandas as pd

from baselines import POLICIES, run_crisis
from env import SHOCKS

EVAL_SEEDS = range(1000, 1050)
RESULTS_FILE = os.path.join("results", "baselines.csv")


def run_experiment(policies=POLICIES, shocks=SHOCKS, seeds=EVAL_SEEDS):
    """One row per (model, shock, seed). Same seed = same bank system for every model."""
    rows = []
    for shock_name, shock in shocks.items():
        for seed in seeds:
            for model_name, policy in policies.items():
                result = run_crisis(policy, shock, seed)
                rows.append({"model": model_name, "shock": shock_name,
                             "seed": seed, **result})
    return pd.DataFrame(rows)


def main(path=RESULTS_FILE):
    df = run_experiment()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

    pd.set_option("display.float_format", "{:.2f}".format)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)
    cols = ["n_defaults", "capital_shortfall", "liquidity_shortfall", "price_decline"]
    order = list(SHOCKS)
    table = df.groupby(["shock", "model"])[cols].mean()
    print(table.reindex(order, level="shock"))
    print(f"\nSaved {len(df)} rows to {path}")


if __name__ == "__main__":
    main()