"""Day 3: stress-testing environment (shock, contagion channels, defaults).

One call to `step()` is one round of stress, in this order:
  1. Bank actions (default: everyone holds). Only banks still alive act.
  2. Funding withdrawal: banks below the capital limit lose deposits. They pay
     from liquid assets first, then by force-selling securities. A bank that
     cannot pay in full is illiquid.
  3. Fire-sale price impact: all securities sold this round (voluntary and
     forced) push down the price of their asset class. Every holder, alive or
     not, is marked to market.
  4. Defaults: a bank fails if its capital is <= 0 (insolvent) or it is illiquid.
  5. Counterparty losses: lenders to banks that failed this round write off
     LGD of what they were owed. Any new failures this causes show up in the
     next round, which is how contagion spreads round by round.

Capital is tracked explicitly and every operation changes assets and
liabilities + capital by the same amount, so `balance_gap()` stays at ~0.
That is the main invariant the tests check.

Quantities of securities are measured in "units worth 1.0 at the start".
"""

from dataclasses import dataclass, field

import numpy as np

import config
from data_gen import generate_system

# ---- mechanics (tune these on Day 9 sensitivity tests) ----
LGD = 0.6                  # loss given default on interbank claims
PRICE_IMPACT = 0.5         # price falls by this x (share of class sold)
WITHDRAWAL_MAX = 0.10      # max share of deposits withdrawn per round
SELL_FRACTION = 0.20       # 'sell_assets': share of each holding sold
CUT_FRACTION = 0.10        # 'cut_lending': share of loans called in
CUT_HAIRCUT = 0.02         # share of called loans lost in the process
HOARD_FRACTION = 0.25      # 'hoard_liquidity': share of interbank loans recalled
MAX_STEPS = 10

ACTION_HOLD, ACTION_CUT, ACTION_SELL, ACTION_HOARD = (
    config.ACTIONS.index(a)
    for a in ("hold", "cut_lending", "sell_assets", "hoard_liquidity")
)


@dataclass
class Shock:
    """Initial shock: fractional price falls by asset class, plus loan losses."""
    price_drops: dict = field(default_factory=dict)   # {"equities": 0.3, ...}
    loan_loss: float = 0.0                            # share of loans written off


# Starting presets; Day 7 runs these on all three models.
# Sized so that, on 15 banks over many seeds, mild causes ~0 failures, severe
# about a third of the banks, and combined about half.
SHOCKS = {
    "mild": Shock({"equities": 0.25, "corporate_bonds": 0.10}),
    "severe": Shock({"equities": 0.45, "corporate_bonds": 0.20, "govt_bonds": 0.02}),
    "combined": Shock({"equities": 0.45, "corporate_bonds": 0.20, "govt_bonds": 0.02},
                      loan_loss=0.02),
}


class StressEnv:
    def __init__(self, n_banks=None, density=0.25, max_steps=MAX_STEPS):
        self.n_banks = config.NUM_OF_BANKS if n_banks is None else n_banks
        self.density = density
        self.max_steps = max_steps
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self, seed=None, shock=None):
        """Generate a fresh system, apply the shock (if any), return shock info."""
        s = generate_system(self.n_banks, seed, self.density)
        self.asset_classes = list(s.asset_classes)
        self.loans = s.loans.copy()
        self.liquid = s.liquid_assets.copy()
        self.quantities = s.securities.copy()
        self.exposures = s.exposures.copy()
        self.deposits = s.deposits.copy()
        self.capital = s.capital.copy()
        self.prices = np.ones(len(self.asset_classes))
        self.total_qty0 = self.quantities.sum(axis=0)
        self.alive = np.ones(self.n_banks, dtype=bool)
        self.t = 0
        return self._apply_shock(shock) if shock is not None else {
            "mtm_change": 0.0, "loan_loss": 0.0}

    def _apply_shock(self, shock):
        drops = np.zeros(len(self.asset_classes))
        for name, drop in shock.price_drops.items():
            if name not in self.asset_classes:
                raise ValueError(f"unknown asset class: {name}")
            drops[self.asset_classes.index(name)] = drop
        if ((drops < 0) | (drops > 1)).any() or not 0 <= shock.loan_loss <= 1:
            raise ValueError("shock sizes must be between 0 and 1")

        new_prices = self.prices * (1 - drops)
        mtm = self.quantities @ (new_prices - self.prices)
        self.capital += mtm
        self.prices = new_prices

        loss = shock.loan_loss * self.loans
        self.loans -= loss
        self.capital -= loss
        return {"mtm_change": float(mtm.sum()), "loan_loss": float(loss.sum())}

    # --------------------------------------------------------- balance sheets
    @property
    def securities_value(self):
        return self.quantities @ self.prices

    @property
    def interbank_lending(self):
        return self.exposures.sum(axis=1)

    @property
    def interbank_borrowing(self):
        return self.exposures.sum(axis=0)

    @property
    def total_assets(self):
        return (self.loans + self.liquid + self.securities_value
                + self.interbank_lending)

    @property
    def capital_ratio(self):
        return self.capital / self.total_assets

    @property
    def liquidity_ratio(self):
        return self.liquid / self.total_assets

    def balance_gap(self):
        """Assets - (deposits + interbank borrowing + capital). Should be ~0."""
        return self.total_assets - (self.deposits + self.interbank_borrowing
                                    + self.capital)

    # ------------------------------------------------------------------- step
    def step(self, actions=None):
        """Run one round. `actions` is an int array (indices into config.ACTIONS)."""
        n = self.n_banks
        if actions is None:
            actions = np.full(n, ACTION_HOLD)
        actions = np.asarray(actions)
        if actions.shape != (n,) or actions.min() < 0 or actions.max() >= len(config.ACTIONS):
            raise ValueError(f"actions must be {n} integers in 0..{len(config.ACTIONS) - 1}")

        capital_before = self.capital.copy()
        sold_qty = np.zeros(len(self.asset_classes))
        acting = self.alive

        # 1a. cut lending: call in loans, losing a small haircut
        amt = CUT_FRACTION * self.loans * (acting & (actions == ACTION_CUT))
        cut_cost = CUT_HAIRCUT * amt
        self.loans -= amt
        self.liquid += amt - cut_cost
        self.capital -= cut_cost

        # 1b. hoard liquidity: recall interbank loans; borrowers repay what they can
        hoarders = acting & (actions == ACTION_HOARD)
        request = HOARD_FRACTION * self.exposures * hoarders[:, None]
        request[:, ~self.alive] = 0.0           # failed borrowers cannot repay
        asked = request.sum(axis=0)
        pay_share = np.divide(self.liquid, asked, out=np.ones_like(asked),
                              where=asked > 0)
        repaid = request * np.minimum(1.0, pay_share)[None, :]
        self.exposures -= repaid
        self.liquid += repaid.sum(axis=1) - repaid.sum(axis=0)

        # 1c. sell assets at the current price (the price impact comes later)
        q = SELL_FRACTION * self.quantities * (acting & (actions == ACTION_SELL))[:, None]
        self.quantities -= q
        self.liquid += q @ self.prices
        sold_qty += q.sum(axis=0)

        # 2. funding withdrawal, paid from liquid assets then forced sales
        stress = np.clip((config.MIN_CAPITAL_RATIO - self.capital_ratio)
                         / config.MIN_CAPITAL_RATIO, 0.0, 1.0) * self.alive
        outflow = WITHDRAWAL_MAX * stress * self.deposits
        from_liquid = np.minimum(outflow, self.liquid)
        shortfall = outflow - from_liquid
        sec_value = self.securities_value
        forced_value = np.minimum(shortfall, sec_value)
        share = np.divide(forced_value, sec_value, out=np.zeros_like(sec_value),
                          where=sec_value > 0)
        forced_q = self.quantities * share[:, None]
        self.quantities -= forced_q
        sold_qty += forced_q.sum(axis=0)
        unpaid = shortfall - forced_value
        paid = outflow - unpaid
        self.deposits -= paid
        self.liquid -= from_liquid          # forced-sale cash goes straight to depositors
        illiquid = self.alive & (unpaid > 1e-9)

        # 3. fire-sale price impact, marked to market for every holder
        new_prices = self.prices * np.clip(
            1 - PRICE_IMPACT * sold_qty / self.total_qty0, 0.0, 1.0)
        mtm = self.quantities @ (new_prices - self.prices)
        self.capital += mtm
        self.prices = new_prices

        # 4. defaults
        new_default = self.alive & ((self.capital <= 0) | illiquid)
        self.alive = self.alive & ~new_default

        # 5. counterparty losses for lenders to banks that just failed
        # The written-off claim also leaves the failed bank's liabilities, so its
        # capital rises by the same amount and its books still balance.
        loss = LGD * self.exposures * new_default[None, :]
        self.exposures -= loss
        self.capital -= loss.sum(axis=1)
        self.capital += loss.sum(axis=0)

        self.t += 1
        activity = (paid.sum() > 0 or sold_qty.sum() > 0 or new_default.any()
                    or (actions[acting] != ACTION_HOLD).any())
        info = {
            "new_defaults": np.flatnonzero(new_default),
            "n_alive": int(self.alive.sum()),
            "mtm_change": float(mtm.sum()),
            "counterparty_loss": float(loss.sum()),
            "cut_cost": float(cut_cost.sum()),
            "withdrawn": float(paid.sum()),
            "capital_change": float((self.capital - capital_before).sum()),
            "prices": self.prices.copy(),
            "stable": not activity,
        }
        done = info["stable"] or self.t >= self.max_steps or not self.alive.any()
        return info, done