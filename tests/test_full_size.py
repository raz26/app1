"""The real size: 18,000 index bonds, 2,100 issuers, 12,000 buyable bonds."""

from __future__ import annotations

import pytest
from conftest import DAY, as_inputs, by_hand

from fi_optimizer.report import issuer_table
from fi_optimizer.run import build
from fi_optimizer.settings import Settings


@pytest.mark.parametrize("most, value", [(2_000, 5e8), (1_000, None)])
def test_all_limits_hold(full, most, value):
    portfolio = build(as_inputs(*full), Settings(as_of=DAY, max_bonds=most, portfolio_value=value))
    assert portfolio.failed.empty, portfolio.failed
    assert 0.8 * most < len(portfolio.result.holdings) <= most
    assert max(by_hand(portfolio.excel, *full, value).values()) <= 0.20
    assert portfolio.result.seconds < 60


def test_a_thousand_buyable_bonds_are_spread_over_all_issuers(full):
    """With 1,000 buyable bonds and a limit of 0.15% the old version held 384 bonds, and most
    issuers were more than 0.10% overweight."""
    index, buyable = full
    few = buyable.sample(1_000, random_state=1)
    portfolio = build(as_inputs(index, few), Settings(as_of=DAY, issuer=0.15))
    table = issuer_table(portfolio.universe, portfolio.result)
    can = table[table["Buyable bonds"] > 0]
    assert portfolio.failed.empty, portfolio.failed
    assert (can["Bonds held"] > 0).mean() > 0.98
    assert (table["Overweight %"] > 0.10).sum() == 0
