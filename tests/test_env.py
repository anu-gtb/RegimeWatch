import numpy as np
import pytest

import config
import env as E
from env import SHOCKS, Shock, StressEnv

SEEDS = [0, 1, 7, 42, 123]
HOLD, CUT, SELL, HOARD = E.ACTION_HOLD, E.ACTION_CUT, E.ACTION_SELL, E.ACTION_HOARD


def fresh(seed=config.SEED, shock=None):
    e = StressEnv()
    e.reset(seed=seed, shock=shock)
    return e


def run(e, actions_fn=None):
    """Step until done; return the list of info dicts."""
    infos = []
    for _ in range(e.max_steps):
        info, done = e.step(actions_fn(e) if actions_fn else None)
        infos.append(info)
        if done:
            break
    return infos


# ---------------------------------------------------------------- reset/shock
def test_reset_gives_balanced_healthy_system():
    e = fresh()
    assert np.allclose(e.balance_gap(), 0, atol=1e-9)
    assert e.alive.all() and e.t == 0
    assert np.allclose(e.prices, 1.0)


def test_shock_cuts_prices_and_capital_exactly():
    e = fresh(seed=3)
    capital0 = e.capital.copy()
    q = e.quantities.copy()
    e2 = StressEnv()
    info = e2.reset(seed=3, shock=Shock({"equities": 0.4}))
    eq = e2.asset_classes.index("equities")
    assert e2.prices[eq] == pytest.approx(0.6)
    assert np.allclose(e2.capital, capital0 - 0.4 * q[:, eq])
    assert info["mtm_change"] == pytest.approx(-0.4 * q[:, eq].sum())
    assert np.allclose(e2.balance_gap(), 0, atol=1e-9)


def test_loan_loss_reduces_loans_and_capital():
    e0 = fresh(seed=3)
    e = fresh(seed=3, shock=Shock({}, loan_loss=0.05))
    assert np.allclose(e.loans, 0.95 * e0.loans)
    assert np.allclose(e.capital, e0.capital - 0.05 * e0.loans)
    assert np.allclose(e.balance_gap(), 0, atol=1e-9)


def test_bad_shocks_raise():
    with pytest.raises(ValueError):
        fresh(shock=Shock({"not_a_class": 0.1}))
    with pytest.raises(ValueError):
        fresh(shock=Shock({"equities": 1.5}))
    with pytest.raises(ValueError):
        fresh(shock=Shock({}, loan_loss=-0.1))


def test_reset_is_reproducible():
    a, b = fresh(seed=9, shock=SHOCKS["severe"]), fresh(seed=9, shock=SHOCKS["severe"])
    ia, ib = run(a), run(b)
    assert [i["n_alive"] for i in ia] == [i["n_alive"] for i in ib]
    assert np.array_equal(a.capital, b.capital)


# ---------------------------------------------------------- stress outcomes
def test_no_shock_is_stable_immediately():
    e = fresh()
    info, done = e.step()
    assert done and info["stable"]
    assert info["n_alive"] == config.NUM_OF_BANKS


@pytest.mark.parametrize("seed", SEEDS)
def test_mild_shock_causes_no_failures(seed):
    e = fresh(seed, SHOCKS["mild"])
    assert run(e)[-1]["n_alive"] == config.NUM_OF_BANKS


def test_severe_is_worse_than_mild_on_average():
    def failures(shock):
        out = []
        for seed in range(20):
            e = fresh(seed, shock)
            out.append(config.NUM_OF_BANKS - run(e)[-1]["n_alive"])
        return np.mean(out)
    assert failures(SHOCKS["severe"]) > failures(SHOCKS["mild"])
    assert failures(SHOCKS["combined"]) >= failures(SHOCKS["severe"])


def test_contagion_spreads_over_several_rounds():
    """Somewhere in 20 severe runs, failures must arrive in 2+ separate rounds."""
    multi_round = 0
    for seed in range(20):
        e = fresh(seed, SHOCKS["severe"])
        rounds = [len(i["new_defaults"]) > 0 for i in run(e)]
        multi_round += sum(rounds) >= 2
    assert multi_round > 0


@pytest.mark.parametrize("seed", SEEDS)
def test_failed_banks_never_come_back(seed):
    e = fresh(seed, SHOCKS["combined"])
    alive_counts = [i["n_alive"] for i in run(e)]
    assert alive_counts == sorted(alive_counts, reverse=True)


# --------------------------------------------------------------- invariants
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shock", ["mild", "severe", "combined"])
def test_books_balance_with_random_actions(seed, shock):
    rng = np.random.default_rng(seed)
    e = fresh(seed, SHOCKS[shock])
    for _ in range(e.max_steps):
        info, done = e.step(rng.integers(0, len(config.ACTIONS), config.NUM_OF_BANKS))
        assert np.allclose(e.balance_gap(), 0, atol=1e-8)
        if done:
            break


@pytest.mark.parametrize("seed", SEEDS)
def test_nothing_goes_negative(seed):
    rng = np.random.default_rng(seed)
    e = fresh(seed, SHOCKS["combined"])
    for _ in range(e.max_steps):
        e.step(rng.integers(0, len(config.ACTIONS), config.NUM_OF_BANKS))
        for arr in (e.loans, e.liquid, e.quantities, e.exposures, e.deposits, e.prices):
            assert (arr >= -1e-9).all()
        assert (e.prices <= 1 + 1e-12).all()


@pytest.mark.parametrize("seed", SEEDS)
def test_capital_change_equals_recorded_losses(seed):
    """Total capital change = mark-to-market - haircuts. Counterparty write-offs
    move capital from lenders to the failed borrower and net to zero."""
    e = fresh(seed, SHOCKS["severe"])
    rng = np.random.default_rng(seed)
    for _ in range(e.max_steps):
        info, done = e.step(rng.integers(0, len(config.ACTIONS), config.NUM_OF_BANKS))
        assert info["capital_change"] == pytest.approx(
            info["mtm_change"] - info["cut_cost"], abs=1e-8)
        if done:
            break


# --------------------------------------------------------- the channels
def test_fire_sale_lowers_prices_and_raises_cash():
    e = fresh()
    liquid0, prices0 = e.liquid.copy(), e.prices.copy()
    info, _ = e.step(np.full(config.NUM_OF_BANKS, SELL))
    assert (e.prices < prices0).all()
    assert (e.liquid > liquid0).all()
    # everyone sold 20% of each holding; price falls by PRICE_IMPACT x 20%
    assert np.allclose(e.prices, 1 - E.PRICE_IMPACT * E.SELL_FRACTION)
    # the price fall is a mark-to-market loss for all holders
    assert info["mtm_change"] < 0


def test_cut_lending_reduces_loans_and_costs_capital():
    e = fresh()
    loans0, capital0, liquid0 = e.loans.copy(), e.capital.copy(), e.liquid.copy()
    info, _ = e.step(np.full(config.NUM_OF_BANKS, CUT))
    assert np.allclose(e.loans, loans0 * (1 - E.CUT_FRACTION))
    assert np.allclose(e.capital, capital0 - E.CUT_HAIRCUT * E.CUT_FRACTION * loans0)
    assert (e.liquid > liquid0).all()
    assert info["cut_cost"] > 0


def test_hoarding_moves_cash_from_borrowers_to_lenders():
    e = fresh()
    liquid0, expo0 = e.liquid.copy(), e.exposures.copy()
    e.step(np.full(config.NUM_OF_BANKS, HOARD))
    assert e.liquid.sum() == pytest.approx(liquid0.sum())      # cash is only moved
    assert e.exposures.sum() < expo0.sum()                      # claims shrank
    assert np.allclose(e.balance_gap(), 0, atol=1e-9)


def test_borrower_repays_only_what_it_can():
    e = fresh()
    borrower = int(np.argmax(e.exposures.sum(axis=0)))
    e.liquid[borrower] = 0.0
    e.loans[borrower] += 0.0                      # books need not balance for this check
    expo0 = e.exposures[:, borrower].copy()
    e.step(np.full(config.NUM_OF_BANKS, HOARD))
    assert np.allclose(e.exposures[:, borrower], expo0)         # nothing repaid
    assert e.liquid[borrower] >= -1e-9


def test_failed_banks_do_not_act():
    e = fresh()
    e.alive[0] = False
    q0, loans0 = e.quantities[0].copy(), e.loans[0]
    e.step(np.full(config.NUM_OF_BANKS, SELL))
    assert np.allclose(e.quantities[0], q0)
    assert e.loans[0] == loans0


def test_funding_run_drains_weak_banks_only():
    e = fresh()
    weak = 0
    e.capital[weak] = 0.5 * config.MIN_CAPITAL_RATIO * e.total_assets[weak]
    deposits0 = e.deposits.copy()
    info, _ = e.step()
    assert e.deposits[weak] < deposits0[weak]
    healthy = np.arange(config.NUM_OF_BANKS) != weak
    assert np.allclose(e.deposits[healthy], deposits0[healthy])
    assert info["withdrawn"] > 0


def test_insolvent_bank_fails_and_lenders_take_a_loss():
    e = fresh()
    j = int(np.argmax(e.exposures.sum(axis=0)))
    lenders = np.flatnonzero(e.exposures[:, j] > 0)
    expo = e.exposures[lenders, j].copy()
    capital0 = e.capital[lenders].copy()
    e.capital[j] = -1.0
    info, _ = e.step()
    assert not e.alive[j] and j in info["new_defaults"]
    assert np.allclose(e.capital[lenders], capital0 - E.LGD * expo, atol=1e-6)
    assert np.allclose(e.exposures[lenders, j], (1 - E.LGD) * expo)
    assert info["counterparty_loss"] == pytest.approx(E.LGD * expo.sum())


def test_losses_are_charged_once_only():
    e = fresh()
    e.capital[0] = -1.0
    e.step()
    capital_after_first = e.capital.copy()
    e.step()
    assert np.allclose(e.capital, capital_after_first)


def test_bank_that_cannot_pay_depositors_fails_as_illiquid():
    e = fresh()
    b = 0
    e.capital[b] = 0.2 * config.MIN_CAPITAL_RATIO * e.total_assets[b]   # deep run
    e.liquid[b] = 0.0
    e.quantities[b] = 0.0
    info, _ = e.step()
    assert not e.alive[b]
    assert e.capital[b] > 0        # it failed for lack of cash, not insolvency


# ------------------------------------------------------------ the interface
def test_done_after_max_steps():
    e = StressEnv(max_steps=3)
    e.reset(seed=1, shock=SHOCKS["severe"])
    infos = run(e)
    assert len(infos) <= 3


@pytest.mark.parametrize("bad", [np.zeros(3, dtype=int),
                                 np.full(config.NUM_OF_BANKS, 9),
                                 np.full(config.NUM_OF_BANKS, -1)])
def test_bad_actions_raise(bad):
    with pytest.raises(ValueError):
        fresh().step(bad)


def test_forced_sales_depress_prices_of_the_classes_sold():
    e = fresh()
    b = 0
    e.capital[b] = 0.5 * config.MIN_CAPITAL_RATIO * e.total_assets[b]   # run on bank 0
    e.liquid[b] = 0.0                                                   # so it must sell
    held = e.quantities[b] > 0
    q0 = e.quantities[b].copy()
    prices0 = e.prices.copy()
    e.step()
    assert (e.quantities[b][held] < q0[held]).all()
    assert (e.prices[held] < prices0[held]).all()
    assert np.allclose(e.prices[~held], prices0[~held])       # other classes untouched