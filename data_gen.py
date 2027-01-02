"""Day 2: synthetic banking system (balance sheets + interbank network).

Generation order (this is what keeps the books balanced by construction):
  1. Draw total assets, capital, liquid assets and securities for each bank.
  2. Draw a directed interbank network. Edge i -> j means bank i lends to bank j.
     Each bank's lending is the sum of its outgoing edges, and its borrowing is
     the sum of its incoming edges, so system-wide lending equals borrowing.
  3. Loans are the residual asset: total assets minus everything else.
  4. Deposits are the balancing liability: total assets minus interbank
     borrowing minus capital.

Units are arbitrary (think "millions"). Run `python data_gen.py` for a summary.
"""

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd

import config

# Starting ranges, taken from NOTES.md. Tune these if the system looks unrealistic.
ASSET_RANGE = (100.0, 1000.0)
CAPITAL_RATIO_RANGE = (0.10, 0.14)      # capital / total assets
LIQUIDITY_RATIO_RANGE = (0.12, 0.18)    # liquid assets / total assets
SECURITIES_SHARE_RANGE = (0.20, 0.30)   # securities / total assets
INTERBANK_LENDING_RANGE = (0.05, 0.15)  # interbank lending / total assets
MAX_BORROWING_SHARE = 0.25              # cap on interbank borrowing / total assets
DEFAULT_ASSET_CLASSES = ["govt_bonds", "corporate_bonds", "equities"]


@dataclass
class BankSystem:
    """A synthetic banking system. Array index i always refers to bank i."""

    loans: np.ndarray               # (n,)  loans to firms
    liquid_assets: np.ndarray       # (n,)  cash and reserves
    securities: np.ndarray          # (n, k) holdings in each asset class
    exposures: np.ndarray           # (n, n) exposures[i, j] = amount i lends to j
    deposits: np.ndarray            # (n,)
    capital: np.ndarray             # (n,)
    asset_classes: list

    # ---- interbank items, derived from the network so they always agree ----
    @property
    def n_banks(self) -> int:
        return len(self.loans)

    @property
    def interbank_lending(self) -> np.ndarray:
        return self.exposures.sum(axis=1)

    @property
    def interbank_borrowing(self) -> np.ndarray:
        return self.exposures.sum(axis=0)

    # ---- balance sheet totals ----
    @property
    def total_securities(self) -> np.ndarray:
        return self.securities.sum(axis=1)

    @property
    def total_assets(self) -> np.ndarray:
        return (self.loans + self.interbank_lending
                + self.total_securities + self.liquid_assets)

    @property
    def total_liabilities(self) -> np.ndarray:
        return self.deposits + self.interbank_borrowing

    @property
    def capital_ratio(self) -> np.ndarray:
        return self.capital / self.total_assets

    @property
    def liquidity_ratio(self) -> np.ndarray:
        return self.liquid_assets / self.total_assets

    def balance_gap(self) -> np.ndarray:
        """Assets - (liabilities + capital) per bank. Should be ~0."""
        return self.total_assets - (self.total_liabilities + self.capital)

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "loans": self.loans,
            "interbank_lending": self.interbank_lending,
            "securities": self.total_securities,
            "liquid_assets": self.liquid_assets,
            "total_assets": self.total_assets,
            "deposits": self.deposits,
            "interbank_borrowing": self.interbank_borrowing,
            "capital": self.capital,
            "capital_ratio": self.capital_ratio,
            "liquidity_ratio": self.liquidity_ratio,
        })
        df.index.name = "bank"
        return df

    def to_graph(self) -> nx.DiGraph:
        """Directed graph; edge i -> j carries weight = exposure of i to j."""
        return nx.from_numpy_array(self.exposures, create_using=nx.DiGraph)

    def network_density(self) -> float:
        n = self.n_banks
        return np.count_nonzero(self.exposures) / (n * (n - 1))


def _draw_exposures(rng, n, lending_targets, density):
    """Random directed network whose row sums equal the lending targets."""
    mask = rng.random((n, n)) < density
    np.fill_diagonal(mask, False)

    # Every bank lends to at least one other bank.
    for i in np.flatnonzero(~mask.any(axis=1)):
        j = rng.choice([k for k in range(n) if k != i])
        mask[i, j] = True

    weights = np.where(mask, rng.random((n, n)) + 0.05, 0.0)
    weights *= (lending_targets / weights.sum(axis=1))[:, None]
    return weights


def generate_system(n_banks=None, seed=None, density=0.25, n_asset_classes=3) -> BankSystem:
    """Build a reproducible synthetic banking system."""
    n = config.NUM_OF_BANKS if n_banks is None else n_banks
    seed = config.SEED if seed is None else seed
    if n < 2:
        raise ValueError("n_banks must be at least 2")
    if not 0 < density <= 1:
        raise ValueError("density must be in (0, 1]")
    if n_asset_classes < 2:
        raise ValueError("n_asset_classes must be at least 2")

    rng = np.random.default_rng(seed)

    # 1. Sizes
    total = rng.uniform(*ASSET_RANGE, n)
    capital = total * rng.uniform(*CAPITAL_RATIO_RANGE, n)
    liquid = total * rng.uniform(*LIQUIDITY_RATIO_RANGE, n)
    securities_total = total * rng.uniform(*SECURITIES_SHARE_RANGE, n)
    lending_targets = total * rng.uniform(*INTERBANK_LENDING_RANGE, n)

    # 2. Securities split across 2-3 asset classes per bank
    holdings = np.zeros((n, n_asset_classes))
    for i in range(n):
        k = rng.integers(2, min(3, n_asset_classes) + 1)
        chosen = rng.choice(n_asset_classes, size=k, replace=False)
        holdings[i, chosen] = securities_total[i] * rng.dirichlet(np.ones(k))

    # 3. Interbank network. Scaling down the columns of heavily borrowing banks
    #    only ever lowers lending, so no bank's lending target is exceeded.
    exposures = _draw_exposures(rng, n, lending_targets, density)
    borrowing = exposures.sum(axis=0)
    cap = MAX_BORROWING_SHARE * total
    shrink = np.ones(n)
    over = borrowing > cap   # banks that borrow nothing are never over the cap
    shrink[over] = cap[over] / borrowing[over]
    exposures = exposures * shrink[None, :]
    lending = exposures.sum(axis=1)
    borrowing = exposures.sum(axis=0)

    # 4. Balancing items
    loans = total - lending - holdings.sum(axis=1) - liquid
    deposits = total - borrowing - capital

    if n_asset_classes == len(DEFAULT_ASSET_CLASSES):
        names = list(DEFAULT_ASSET_CLASSES)
    else:
        names = [f"class_{c}" for c in range(n_asset_classes)]

    return BankSystem(loans=loans, liquid_assets=liquid, securities=holdings,
                      exposures=exposures, deposits=deposits, capital=capital,
                      asset_classes=names)


if __name__ == "__main__":
    system = generate_system()
    pd.set_option("display.float_format", "{:.2f}".format)
    print(system.to_frame())
    print(f"\nNetwork density: {system.network_density():.2f}")
    print(f"Max balance gap: {np.abs(system.balance_gap()).max():.2e}")