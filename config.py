SEED=42
NUM_OF_BANKS=15
NUM_OF_FIRMS=5

MIN_CAPITAL_RATIO=0.08
MIN_LIQUIDITY_RATIO=0.10

ACTIONS=["hold","cut_lending","sell_assets","hoard_liquidity"]

REWARD_WEIGHTS={
  "profit":1.0,
  "capital_breach":5.0,
  "liquidity_breach":3.0,
  "default":20.0
}

NUM_OF_EPISODES=2000
NUM_OF_SEEDS=5