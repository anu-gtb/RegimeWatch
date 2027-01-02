import numpy as np
import pytest

import config
from data_gen import generate_system

SEEDS = [0, 1, 7, 42, 123, 2027]


@pytest.fixture
def system():
    return generate_system(seed=config.SEED)


@pytest.mark.parametrize("seed", SEEDS)
def test_assets_equal_liabilities_plus_capital(seed):
    s = generate_system(seed=seed)
    assert np.allclose(s.balance_gap(), 0.0, atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_interbank_lending_equals_borrowing(seed):
    s = generate_system(seed=seed)
    assert np.isclose(s.interbank_lending.sum(), s.interbank_borrowing.sum())
    # Per-bank items come from the network itself
    assert np.allclose(s.interbank_lending, s.exposures.sum(axis=1))
    assert np.allclose(s.interbank_borrowing, s.exposures.sum(axis=0))


@pytest.mark.parametrize("seed", SEEDS)
def test_all_values_non_negative(seed):
    s = generate_system(seed=seed)
    for arr in (s.loans, s.liquid_assets, s.securities, s.exposures,
                s.deposits, s.capital):
        assert (arr >= 0).all()


def test_no_self_lending(system):
    assert np.all(np.diag(system.exposures) == 0)


def test_every_bank_lends_to_someone(system):
    assert (system.interbank_lending > 0).all()


def test_same_seed_gives_same_system():
    a = generate_system(seed=5)
    b = generate_system(seed=5)
    assert np.array_equal(a.exposures, b.exposures)
    assert np.array_equal(a.securities, b.securities)
    assert np.array_equal(a.capital, b.capital)


def test_different_seed_gives_different_system():
    a = generate_system(seed=5)
    b = generate_system(seed=6)
    assert not np.array_equal(a.exposures, b.exposures)


def test_default_size_comes_from_config(system):
    assert system.n_banks == config.NUM_OF_BANKS
    assert system.exposures.shape == (config.NUM_OF_BANKS, config.NUM_OF_BANKS)


@pytest.mark.parametrize("seed", SEEDS)
def test_banks_start_above_regulatory_limits(seed):
    s = generate_system(seed=seed)
    assert (s.capital_ratio > config.MIN_CAPITAL_RATIO).all()
    assert (s.liquidity_ratio > config.MIN_LIQUIDITY_RATIO).all()


def test_starting_ratios_match_notes(system):
    assert ((system.capital_ratio >= 0.10) & (system.capital_ratio <= 0.14)).all()
    assert ((system.liquidity_ratio >= 0.12) & (system.liquidity_ratio <= 0.18)).all()
    share = system.total_securities / system.total_assets
    assert ((share > 0.15) & (share < 0.35)).all()


def test_each_bank_holds_two_or_three_asset_classes(system):
    held = (system.securities > 0).sum(axis=1)
    assert ((held >= 2) & (held <= 3)).all()
    assert system.securities.shape[1] == 3
    assert len(system.asset_classes) == 3


def test_network_density_is_plausible(system):
    assert 0.10 <= system.network_density() <= 0.45


def test_borrowing_is_capped(system):
    assert (system.interbank_borrowing <= 0.25 * system.total_assets + 1e-9).all()


def test_graph_matches_exposure_matrix(system):
    g = system.to_graph()
    assert g.number_of_nodes() == system.n_banks
    assert g.number_of_edges() == np.count_nonzero(system.exposures)
    i, j = next(iter(g.edges))
    assert g[i][j]["weight"] == pytest.approx(system.exposures[i, j])


def test_dataframe_has_one_row_per_bank(system):
    df = system.to_frame()
    assert len(df) == system.n_banks
    assert {"total_assets", "capital_ratio", "liquidity_ratio"} <= set(df.columns)


@pytest.mark.parametrize("kwargs", [
    {"n_banks": 1},
    {"density": 0.0},
    {"density": 1.5},
    {"n_asset_classes": 1},
])
def test_bad_inputs_raise(kwargs):
    with pytest.raises(ValueError):
        generate_system(**kwargs)


@pytest.mark.parametrize("n_banks", [2, 5, 30])
def test_works_for_other_sizes(n_banks):
    s = generate_system(n_banks=n_banks, seed=3)
    assert s.n_banks == n_banks
    assert np.allclose(s.balance_gap(), 0.0, atol=1e-9)
    assert (s.loans >= 0).all() and (s.deposits >= 0).all()