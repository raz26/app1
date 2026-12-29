"""One test per requirement and per problem found in the earlier version."""

from __future__ import annotations

import io
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import DAY, as_inputs, by_hand, small_files

from fi_optimizer import optimizer
from fi_optimizer.audit import audit
from fi_optimizer.data import WEIGHTS_PART, WEIGHTS_VALUES, DataError, prepare
from fi_optimizer.optimizer import _Model
from fi_optimizer.report import breakdown, issuer_table, workbook
from fi_optimizer.run import build
from fi_optimizer.settings import LIMITS, Settings


def settings(**changes) -> Settings:
    return Settings(as_of=DAY, **changes)


def status(portfolio) -> dict[str, str]:
    return dict(zip(portfolio.checks["Limit"], portfolio.checks["Status"]))


# --- all limits together ----------------------------------------------------

@pytest.mark.parametrize("value", [None, 5e8, 1e9])
def test_all_limits_hold(small, value):
    portfolio = build(as_inputs(*small), settings(portfolio_value=value))
    assert portfolio.failed.empty, portfolio.failed
    assert portfolio.result.nominal == (value is not None)
    assert max(by_hand(portfolio.excel, *small, value).values()) <= 0.20


@pytest.mark.parametrize("key, limit", [
    ("issuer", 0.08), ("duration", 0.002), ("maturity", 0.01), ("currency", 0.02),
    ("currency_duration", 0.003), ("rating", 0.01), ("sector", 0.01), ("seniority", 0.01)])
def test_every_limit_can_be_changed(small, key, limit):
    portfolio = build(as_inputs(*small), settings(**{key: limit}))
    row = portfolio.checks.set_index("Limit").loc[
        next(entry.label for entry in LIMITS if entry.key == key)]
    assert row["Allowed"] == limit
    assert abs(row["Largest deviation"]) <= limit + 1e-6


def test_bucket_limits_can_be_changed(small):
    portfolio = build(as_inputs(*small), settings(bucket_edges=(1, 4, 8, 12)))
    table = breakdown(portfolio.universe, portfolio.result, "bucket")
    assert list(table["Maturity"]) == ["1-4y", "4-8y", "8-12y", ">12y"]
    assert table["Active %"].abs().max() <= 0.10


def test_a_limit_that_is_off_is_not_enforced_but_shown(small):
    portfolio = build(as_inputs(*small), settings(rating=None, issuer=None))
    assert status(portfolio)["Rating weight"] == "Off"
    assert status(portfolio)["Issuer overweight"] == "Off"
    assert portfolio.failed.empty


# --- issuer limit -------------------------------------------------------------

def test_issuer_limit_uses_the_true_weights_if_the_file_is_only_a_part(small):
    """The old version rescaled a partial index to 100% and measured the limit against
    the inflated weights. The real overweight was then far above the limit."""
    index, buyable = small
    part = index[index["ISIN"].isin(buyable["ISIN"])]
    with pytest.raises(DataError, match="not to 100%"):
        prepare(as_inputs(part, buyable), settings())
    portfolio = build(as_inputs(part, buyable, weights_are=WEIGHTS_PART), settings(issuer=0.4))
    assert max(by_hand(portfolio.excel, index).values()) <= 0.4


def test_market_values_as_weights(small):
    index, buyable = small
    values = index.rename(columns={"Index Weight (%)": "Market Value"})
    values["Market Value"] *= 123_456
    portfolio = build(as_inputs(values, buyable, weights_are=WEIGHTS_VALUES), settings())
    assert max(by_hand(portfolio.excel, index).values()) <= 0.20


@pytest.mark.parametrize("factor", [0.01, 100])
def test_weights_as_fractions_or_basis_points(small, factor):
    index, buyable = small
    scaled = index.assign(**{"Index Weight (%)": index["Index Weight (%)"] * factor})
    portfolio = build(as_inputs(scaled, buyable), settings())
    assert max(by_hand(portfolio.excel, index).values()) <= 0.20


def test_issuer_limit_covers_all_currencies_and_spellings(small):
    """'BAC US', 'BAC LN' and 'BAC_EUR' are one issuer. The limit has to hold for the
    issuer and for each ticker as written."""
    index, buyable = small
    suffix = {"USD": " US", "EUR": "_EUR", "GBP": " LN", "JPY": " JP EQUITY"}
    spelled = index.assign(Ticker=index["Ticker"] + index["Currency"].map(suffix).fillna(""))
    portfolio = build(as_inputs(spelled, buyable), settings())
    assert portfolio.failed.empty
    per_ticker = by_hand(portfolio.excel, spelled)
    per_issuer = by_hand(portfolio.excel, spelled, name=lambda t: t.split(" ")[0].split("_")[0])
    worst = max(*per_ticker.values(), *per_issuer.values())
    assert worst <= 0.20
    assert abs(portfolio.largest_overweight - worst) < 1e-3
    where = portfolio.checks.set_index("Limit").at["Issuer overweight", "Where"]
    assert where.startswith(("ticker ", "issuer "))


def test_bonds_without_ticker_are_never_bought(small):
    """The old version had no issuer limit at all for these bonds."""
    index, buyable = small
    blank = index["Ticker"].isin(index["Ticker"].unique()[:40])
    holes = index.assign(Ticker=index["Ticker"].mask(blank, None))
    portfolio = build(as_inputs(holes, buyable), settings(issuer=0.3))
    assert not set(portfolio.result.holdings["id"]) & set(index.loc[blank, "ISIN"])
    assert any("without a ticker" in n.text for n in portfolio.universe.notices)
    assert status(portfolio)["Issuer overweight"] == "Met"


def test_the_check_ignores_subtotals_as_well(small):
    index, buyable = small
    sums = index.groupby("Ticker")["Index Weight (%)"].sum().reset_index()
    portfolio = build(as_inputs(pd.concat([index, sums], ignore_index=True), buyable), settings())
    found = portfolio.checks.set_index("Limit").loc["Issuer overweight", "Largest deviation"]
    worst = max(by_hand(portfolio.excel, index).values())
    assert worst <= 0.20 and abs(found - worst) < 1e-3


def test_issuer_table_shows_the_weights_of_the_file(small):
    index, buyable = small
    portfolio = build(as_inputs(index, buyable), settings())
    table = issuer_table(portfolio.universe, portfolio.result).set_index("Issuer")
    expected = index.groupby("Ticker")["Index Weight (%)"].sum()
    assert len(table) == len(expected)
    assert np.allclose(table["Index %"], expected.reindex(table.index), atol=1e-12)
    assert np.isclose(table["Portfolio %"].sum(), 100)


@pytest.mark.parametrize("limit", [0.0, 0.0005, 0.2, None])
def test_issuer_caps_leave_room_for_shares_of_the_invested_amount(small, limit):
    """With up to 0.05% cash the limit has to hold for shares of the invested amount too."""
    chosen = settings(issuer=limit, portfolio_value=5e9)
    model = _Model(prepare(as_inputs(*small), chosen), chosen, chosen.portfolio_value)
    if limit is None:
        assert (model.issuer_cap == 100).all()
    else:
        assert (model.issuer_cap / 0.9995 <= model.issuer_index + limit).all()
    assert model.choose().sum() <= 100 + 1e-6  # solvable, even if the cap is below the index


# --- number of bonds, spread over issuers ---------------------------------------

@pytest.mark.parametrize("most", [600, 350, 250])
def test_maximum_number_of_bonds_is_never_exceeded(small, most):
    portfolio = build(as_inputs(*small), settings(max_bonds=most, issuer=0.5))
    assert len(portfolio.result.holdings) <= most
    assert portfolio.failed.empty, portfolio.failed


def test_overweight_is_spread_over_all_buyable_issuers(small):
    index, buyable = small
    few = buyable.sample(500, random_state=1)
    portfolio = build(as_inputs(index, few), settings(issuer=0.4))
    table = issuer_table(portfolio.universe, portfolio.result)
    can = table[table["Buyable bonds"] > 0]
    assert portfolio.failed.empty, portfolio.failed
    assert (can["Bonds held"] > 0).mean() >= 0.95
    assert table["Overweight %"].max() < 0.6 * 0.4


# --- nominals --------------------------------------------------------------------

@pytest.mark.parametrize("value", [3e8, 5e8])
def test_nominals_sit_on_the_lot_grid_and_the_money_is_invested(small, value):
    index, buyable = small
    portfolio = build(as_inputs(index, buyable), settings(portfolio_value=value, issuer=0.3))
    held = portfolio.result.holdings.merge(buyable, left_on="id", right_on="ISIN")
    assert (held["nominal"] >= held["Min Amount"]).all()
    assert np.allclose((held["nominal"] - held["Min Amount"]) % held["Min Increment"], 0)
    spent = (held["nominal"] * held["Dirty Price (base ccy)"] / 100).sum()
    assert 0 <= value - spent <= 0.0002 * value
    # Duration and currencies are measured including the cash that is left
    duration = (held["nominal"] * held["Dirty Price (base ccy)"] / 100 * held["duration"]).sum()
    target = (index["Index Weight (%)"] * index["Duration"]).sum() / 100
    assert abs(duration / value - target) <= 0.02
    assert portfolio.failed.empty, portfolio.failed


def test_a_position_just_below_its_minimum_is_not_rounded_below_it(small):
    """The solver may return 0.0199999999 for a smallest position of 0.02."""
    chosen = settings(portfolio_value=5e8)
    model = _Model(prepare(as_inputs(*small), chosen), chosen, chosen.portfolio_value)
    weights = model.choose()
    held = weights > 0
    weights[held] = np.maximum(weights[held], model.least[held]) - 5e-8
    _, nominals = model.to_lots(weights)
    assert (nominals[nominals > 0] >= model.piece[nominals > 0]).all()


def test_hard_limits_hold_even_if_the_solver_finds_no_rounding_in_time(small, monkeypatch):
    monkeypatch.setattr(optimizer, "milp", lambda *_, **__: SimpleNamespace(x=None))
    index, buyable = small
    portfolio = build(as_inputs(index, buyable), settings(portfolio_value=1e8, issuer=0.05))
    assert status(portfolio)["Nominals off the lot grid"] == "Met"
    assert max(by_hand(portfolio.excel, index, buyable, 1e8).values()) <= 0.05
    assert 0 <= portfolio.result.cash < 5


@pytest.mark.parametrize("missing", ["Dirty Price (base ccy)", "Min Amount and Min Increment"])
def test_weights_only_if_prices_or_lots_are_missing(small, missing):
    index, buyable = small
    portfolio = build(as_inputs(index, buyable.drop(columns=missing.split(" and "))),
                      settings(portfolio_value=5e8))
    assert not portfolio.result.nominal
    assert "nominal" not in portfolio.result.holdings
    assert portfolio.failed.empty


def test_bonds_without_price_are_not_bought_for_nominals(small):
    index, buyable = small
    holes = buyable.copy()
    holes.loc[holes.index[::3], "Dirty Price (base ccy)"] = np.nan
    portfolio = build(as_inputs(index, holes), settings(portfolio_value=5e8, issuer=0.4))
    assert not set(portfolio.result.holdings["id"]) & set(holes["ISIN"].iloc[::3])


# --- limits that cannot be met -----------------------------------------------------

def test_impossible_limits_are_reported_and_the_issuer_limit_still_holds(small):
    index, buyable = small
    no_yen = buyable[~buyable["ISIN"].isin(index.loc[index["Currency"] == "JPY", "ISIN"])]
    portfolio = build(as_inputs(index, no_yen), settings(currency=0.05))
    assert "Currency weight" in set(portfolio.failed["Limit"])
    assert any(text.startswith("JPY") for text in portfolio.result.reasons)
    assert max(by_hand(portfolio.excel, index).values()) <= 0.20


def test_too_few_issuers_to_invest_everything(small):
    index, buyable = small
    portfolio = build(as_inputs(index, buyable.head(60)), settings())
    assert "Cash" in set(portfolio.failed["Limit"])
    assert status(portfolio)["Issuer overweight"] == "Met"  # a share of the whole portfolio
    text = " ".join(portfolio.result.reasons)
    assert "could not be invested" in text and "cannot meet all limits" in text
    assert max(by_hand(portfolio.excel, index).values()) <= 0.20


def test_the_reason_names_the_maximum_number_of_bonds(small):
    portfolio = build(as_inputs(*small), settings(max_bonds=15, issuer=None))
    assert not portfolio.failed.empty
    assert any("without the maximum of 15 bonds" in text for text in portfolio.result.reasons)
    assert len(portfolio.result.holdings) <= 15


def test_largest_position(small):
    portfolio = build(as_inputs(*small), settings(max_bond_weight=0.25, portfolio_value=5e8))
    assert portfolio.result.holdings["weight"].max() <= 0.25
    assert status(portfolio)["Largest position"] == "Met"
    portfolio = build(as_inputs(*small), settings(max_bond_weight=0.25, max_bonds=100))
    assert any("take at most 25.0%" in text for text in portfolio.result.reasons)


def test_portfolio_too_small_for_any_bond(small):
    index, buyable = small
    with pytest.raises(DataError, match="smallest possible position"):
        build(as_inputs(index, buyable.assign(**{"Min Amount": 10_000_000_000})),
              settings(portfolio_value=1e8))


# --- the check itself ------------------------------------------------------------

@pytest.mark.parametrize("change, limit", [
    ("one position three times as large", "Issuer overweight"),
    ("a bond that is not buyable", "Bonds outside the buyable list"),
    ("a nominal of a 1,000 lot off the grid", "Nominals off the lot grid"),
    ("a nominal of a 100,000,000 lot off the grid", "Nominals off the lot grid"),
    ("half of the bonds sold", "Cash")])
def test_the_check_finds_errors(small, change, limit):
    index, buyable = small
    inputs, chosen = as_inputs(index, buyable), settings(portfolio_value=5e8)
    portfolio = build(inputs, chosen)
    held = portfolio.result.holdings.copy()
    if change.startswith("one"):
        held.loc[0, "nominal"] *= 3
    elif change.startswith("a bond"):
        other = index.loc[~index["ISIN"].isin(buyable["ISIN"]), "ISIN"].iloc[0]
        held.loc[0, "id"] = other
    elif change.startswith("a nominal"):
        lot = int(change.split()[4].replace(",", ""))
        held.loc[(held["increment"] == lot).idxmax(), "nominal"] += 1
    else:
        held = held.iloc[::2]
    portfolio.result.holdings = held.reset_index(drop=True)
    excel = workbook(portfolio.universe, portfolio.result, chosen, inputs, {})
    checks = audit(excel, inputs, portfolio.universe, chosen)
    assert limit in set(checks.loc[checks["Status"] == "Not met", "Limit"])


# --- random settings -----------------------------------------------------------------

@pytest.mark.parametrize("seed", range(12))
def test_random_settings(seed):
    """Whatever is asked for: the limits that are never relaxed hold, and the check and
    the check by hand agree."""
    rng = np.random.default_rng(seed)
    index, buyable = small_files(seed + 10, bonds=1_500, issuers=250, buyable=1_000)
    value = rng.choice([None, 5e7, 2e8, 1e9])
    chosen = settings(
        issuer=float(rng.choice([0.1, 0.2, 0.5, 1.0])), rating=float(rng.choice([0.05, 0.5])),
        sector=float(rng.choice([0.05, 0.5])), currency=float(rng.choice([0.02, 0.1, 0.5])),
        currency_duration=float(rng.choice([0.005, 0.02])),
        max_bonds=int(rng.choice([150, 300, 2_000])), portfolio_value=value)
    portfolio = build(as_inputs(index, buyable), chosen)
    worst = max(by_hand(portfolio.excel, index, buyable, value).values())
    assert worst <= chosen.issuer
    assert len(portfolio.result.holdings) <= chosen.max_bonds
    assert portfolio.result.cash >= -1e-6
    assert status(portfolio)["Issuer overweight"] == "Met"
    found = portfolio.checks.set_index("Limit").loc["Issuer overweight", "Largest deviation"]
    assert abs(found - worst) < 1e-3
    if value:
        assert status(portfolio)["Nominals off the lot grid"] == "Met"


def test_excel_summary_shows_the_checks(small):
    portfolio = build(as_inputs(*small), settings())
    summary = pd.read_excel(io.BytesIO(portfolio.excel), sheet_name="Summary", header=None,
                            engine="openpyxl")
    assert summary.iloc[1, 0] == "All limits are met."
    assert "Issuer overweight" in set(summary[0])
