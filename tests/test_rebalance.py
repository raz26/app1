"""Rebalancing: every result is calculated again from the three files and the list of trades."""

from __future__ import annotations

import io
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from conftest import DAY, as_inputs, month_later, rebalanced_by_hand, small_files, with_current

from fi_optimizer import optimizer
from fi_optimizer.audit import audit
from fi_optimizer.data import DataError, portfolio_sheet, read_table, sheet_names
from fi_optimizer.demo import demo_portfolio
from fi_optimizer.report import workbook
from fi_optimizer.run import build, rebalance
from fi_optimizer.settings import LIMITS, Settings


def run(month, **changes):
    index, buyable, current = month
    return rebalance(with_current(as_inputs(index, buyable), current),
                     Settings(as_of=DAY, **changes))


def check(portfolio, month, missed=()) -> dict:
    """Everything a rebalancing promises. ``missed`` are the limits that cannot be met."""
    index, buyable, current = month
    chosen, missed = portfolio.settings, set(missed)
    found = rebalanced_by_hand(portfolio.excel, index, buyable, current, chosen.cash_flow)
    now, trades, target = found["now"], found["trades"], found["target"]

    # The target portfolio is the current portfolio plus the trades.
    assert set(target.index) == set(found["listed"].index)
    assert np.allclose(target, found["listed"][target.index], rtol=1e-12, atol=1e-6)

    # Only buyable bonds of the index are bought, and nothing outside the index is left.
    assert trades.index[trades > 0].isin(buyable["ISIN"]).all()
    if not chosen.allow_off_index:
        assert target.index.isin(index["ISIN"]).all()

    # Every trade can be made: a complete position, or the minimum amount plus whole increments,
    # and of the position at least the minimum amount is left.
    part = trades[(trades > 0) | trades.index.isin(target.index)]
    assert (part.abs() * found["unit"][part.index] >= chosen.min_weight - 1e-7).all()
    if "Nominal" in current:
        lots = buyable.set_index("ISIN")[["Min Amount", "Min Increment"]].reindex(part.index)
        if "Minimum amount" in current:
            own = current.drop_duplicates("ISIN").set_index("ISIN").reindex(part.index)
            lots = lots.fillna({"Min Amount": own["Minimum amount"].astype(float),
                                "Min Increment": own["Increment"].astype(float)})
        assert lots.notna().all(axis=None)
        assert (part.abs() >= lots["Min Amount"]).all()
        assert ((part.abs() - lots["Min Amount"]) % lots["Min Increment"] == 0).all()
        assert (target[part.index] >= lots["Min Amount"]).all()

    # These are never exceeded.
    if chosen.issuer is not None:
        assert found["Issuer overweight"] <= chosen.issuer
    if chosen.max_bonds is not None:
        assert found["Number of bonds"] <= chosen.max_bonds
    assert found["Cash"] >= -1e-6

    # All others are met, and the check in the app comes to the same numbers.
    shown = portfolio.checks.set_index("Limit")["Largest deviation"]
    assert abs(shown["Issuer overweight"] - found["Issuer overweight"]) < 1e-3
    for name in [limit.label for limit in LIMITS[1:]] + ["Number of bonds", "Turnover", "Cash"]:
        assert abs(abs(shown[name]) - abs(found[name])) < 1e-6, name
    for limit in LIMITS:
        allowed = getattr(chosen, limit.key)
        if allowed is not None and limit.label not in missed:
            assert found[limit.label] <= allowed + 1e-6, limit.label
    assert set(portfolio.failed["Limit"]) == missed
    return found


@pytest.fixture(scope="module")
def weights(month):
    index, buyable, current = month
    return index, buyable, current[["ISIN", "Weight %"]]


# --- a normal month ------------------------------------------------------------------

def test_all_limits_hold_after_a_few_trades(month):
    portfolio = run(month)
    found = check(portfolio, month)
    assert portfolio.result.nominal
    assert not (portfolio.checks["Status"] == "Not met").any()
    # Bonds outside the index have to be sold, that is 1.9% already.
    gone = ~found["now"].index.isin(month[0]["ISIN"])
    assert gone.sum() > 5
    assert found["Turnover"] < 2 * (found["now"] * found["unit"][found["now"].index])[gone].sum()
    assert len(found["trades"]) < 0.1 * len(found["now"])


def test_trades_in_weights_without_nominals(weights):
    portfolio = run(weights)
    found = check(portfolio, weights)
    assert not portfolio.result.nominal
    assert "no nominals" in portfolio.universe.current.why_weights
    assert found["Turnover"] < 4


def test_trades_in_weights_without_lots(month):
    index, buyable, current = month
    few = current.drop(columns=["Minimum amount", "Increment"])
    portfolio = run((index, buyable.drop(columns=["Min Amount", "Min Increment"]), few))
    assert not portfolio.result.nominal
    assert "minimum amount" in portfolio.universe.current.why_weights
    assert portfolio.failed.empty


def test_market_values_are_enough_for_weights(month):
    index, buyable, current = month
    portfolio = run((index, buyable, current[["ISIN", "Market value"]]))
    assert portfolio.universe.current.value == pytest.approx(current["Market value"].sum())
    held = dict(zip(current["ISIN"], current["Market value"] * 100 / current["Market value"].sum()))
    rows = portfolio.result.holdings
    assert np.allclose(rows["current"], [held.get(i, 0.0) for i in rows["id"]])
    assert np.allclose(rows["current"] + rows["trade"], rows["weight"])
    assert portfolio.failed.empty


@pytest.mark.parametrize("key, limit", [
    ("issuer", 0.05), ("duration", 0.002), ("maturity", 0.01), ("currency", 0.02),
    ("currency_duration", 0.003), ("rating", 0.01), ("sector", 0.01), ("seniority", 0.01)])
def test_every_limit_can_be_changed(weights, key, limit):
    check(run(weights, **{key: limit}), weights)


def test_a_limit_that_is_off_is_not_enforced(month):
    portfolio = run(month, maturity=None, issuer=None)
    status = portfolio.checks.set_index("Limit")["Status"]
    assert status["Maturity bucket weight"] == status["Issuer overweight"] == "Off"
    check(portfolio, month)


def test_nothing_is_traded_if_nothing_has_changed(small):
    built = build(as_inputs(*small), Settings(as_of=DAY, portfolio_value=5e8))
    current = read_table(built.excel, "portfolio.xlsx", "Holdings").rename(
        columns={"Bond ID": "ISIN"})
    same = (*small, current)
    portfolio = run(same)
    assert portfolio.result.trades.empty
    check(portfolio, same)


def test_the_target_portfolio_can_be_the_next_current_portfolio(month):
    index, buyable, _ = month
    first = run(month)
    names = sheet_names(first.excel, "rebalancing.xlsx")
    assert portfolio_sheet(names) == "Target portfolio"
    current = read_table(first.excel, "rebalancing.xlsx", "Target portfolio").rename(
        columns={"Bond ID": "ISIN", "Target nominal": "Nominal"})
    again = run((index, buyable, current))
    found = check(again, (index, buyable, current))
    assert len(found["now"]) == len(first.result.holdings)
    assert found["Turnover"] < 0.2


def test_building_ignores_the_current_portfolio(month):
    index, buyable, current = month
    chosen = Settings(as_of=DAY)
    with_it = build(with_current(as_inputs(index, buyable), current), chosen)
    without = build(as_inputs(index, buyable), chosen)
    pd.testing.assert_frame_equal(with_it.result.holdings, without.result.holdings)
    assert with_it.result.trades is None


def test_the_real_size(full):
    """18,000 index bonds, 12,000 buyable bonds, and 1,500 bonds held."""
    current = demo_portfolio(*full, as_of=DAY).rename(
        columns={"Dirty Price (base ccy)": "Dirty price"})
    portfolio = run((*full, current))
    found = check(portfolio, (*full, current))
    assert len(found["now"]) > 1_400 and len(found["trades"]) < 150
    assert found["Turnover"] < 5
    assert portfolio.result.seconds < 60


# --- bonds that cannot stay, cannot be bought, or have no lot size ----------------------

def test_bonds_outside_the_index_are_sold_unless_they_are_allowed(month):
    index, buyable, current = month
    gone = set(current["ISIN"]) - set(index["ISIN"])
    trades = run(month).result.trades.set_index("id")
    assert (trades.loc[list(gone), "kind"] == "Sell all").all()
    assert (trades.loc[list(gone), "must_sell"] == "Not in the index").all()
    assert (trades.loc[~trades.index.isin(gone), "must_sell"] == "").all()

    portfolio = run(month, allow_off_index=True)
    assert portfolio.failed.empty
    assert gone & set(portfolio.result.holdings["id"])
    assert portfolio.result.turnover < 1.5


def test_bonds_without_a_known_lot_size_are_kept_or_sold_completely(month):
    index, buyable, current = month
    few = current.drop(columns=["Minimum amount", "Increment"])
    portfolio = run((index, buyable, few))
    check(portfolio, (index, buyable, few))
    everything = pd.concat([portfolio.result.holdings, portfolio.result.trades])
    unknown = everything[~everything["id"].isin(buyable["ISIN"])]
    assert len(unknown) > 50
    assert ((unknown["trade_nominal"] == 0) | (unknown["nominal"] == 0)).all()


def test_nothing_is_left(month):
    index, buyable, current = month
    gone = current[~current["ISIN"].isin(index["ISIN"])]
    with pytest.raises(DataError, match="None of the bonds"):  # another kind of ID, most likely
        run((index, buyable, gone))
    nothing = index.assign(Ticker=index["Ticker"].where(~index["ISIN"].isin(current["ISIN"]), ""))
    with pytest.raises(DataError, match="no bond would be left"):
        run((nothing, buyable[buyable["ISIN"].isin(current["ISIN"])], current))


# --- cash, turnover, number of bonds ------------------------------------------------------

@pytest.mark.parametrize("cash", [50e6, -50e6])
def test_cash_is_invested_or_raised(month, cash):
    portfolio = run(month, cash_flow=cash)
    found = check(portfolio, month)
    value = portfolio.universe.current.value
    assert value == pytest.approx((found["now"] * found["unit"][found["now"].index]).sum()
                                  * value / 100 + cash)
    net = (found["trades"] * found["unit"][found["trades"].index]).sum() * value / 100
    assert net == pytest.approx(cash, abs=0.0005 * value)


def test_a_portfolio_can_start_from_one_bond_and_cash(month):
    index, buyable, current = month
    one = current[current["ISIN"].isin(buyable["ISIN"])].head(1)
    portfolio = run((index, buyable, one), cash_flow=5e8)
    assert len(check(portfolio, (index, buyable, one))["target"]) > 200


def test_paying_out_more_than_there_is(month):
    with pytest.raises(DataError, match="not possible to pay out"):
        run(month, cash_flow=-6e8)


def test_the_maximum_turnover_holds_and_is_named_as_the_reason(month):
    needed = run(month).result.turnover
    portfolio = run(month, turnover=needed + 0.5)
    check(portfolio, month)
    portfolio = run(month, turnover=1.5)
    found = check(portfolio, month, missed=portfolio.failed["Limit"])
    assert found["Turnover"] <= 1.5
    assert not portfolio.failed.empty
    assert "with a higher turnover than the maximum of 1.5%" in " ".join(portfolio.result.reasons)


def test_bonds_that_have_to_go_are_sold_even_beyond_the_maximum_turnover(month):
    index, _, current = month
    portfolio = run(month, turnover=0.1)
    check(portfolio, month, missed=portfolio.failed["Limit"])
    trades = portfolio.result.trades
    assert "Turnover" in set(portfolio.failed["Limit"])
    assert set(trades["id"]) == set(current["ISIN"]) - set(index["ISIN"])
    text = portfolio.result.reasons[0]
    assert "maximum turnover of 0.1% is exceeded" in text and "bonds that cannot stay" in text


@pytest.mark.parametrize("most", [600, 300])
def test_too_many_bonds_are_reduced_to_the_maximum(month, most):
    portfolio = run(month, max_bonds=most, issuer=0.5)
    found = check(portfolio, month)
    assert len(found["now"]) > most >= len(found["target"])


def test_largest_position(month):
    portfolio = run(month, max_bond_weight=0.25)
    found = check(portfolio, month)
    before = portfolio.checks.set_index("Limit").at["Largest position", "Before the trades"]
    assert before > 0.25 >= found["Largest position"]


# --- the issuer limit --------------------------------------------------------------------

def test_an_issuer_above_its_limit_is_reduced(month):
    """In all currencies together, and against the weights of the index file."""
    index, buyable, current = month
    ticker = index["ISIN"].map(dict(zip(index["ISIN"], index["Ticker"]))).value_counts().index[0]
    mine = current["ISIN"].isin(index.loc[index["Ticker"] == ticker, "ISIN"])
    assert current.loc[mine, "Currency"].nunique() > 1
    heavy = current.assign(Nominal=current["Nominal"].where(~mine, current["Nominal"] * 3))
    portfolio = run((index, buyable, heavy))
    before = portfolio.checks.set_index("Limit").loc["Issuer overweight"]
    assert before["Before the trades"] > 1
    assert check(portfolio, (index, buyable, heavy))["Issuer overweight"] <= 0.2


def test_tickers_with_country_endings_are_one_issuer(month):
    index, buyable, current = month
    suffix = {"USD": " US", "EUR": "_EUR", "GBP": " LN"}
    spelled = index.assign(Ticker=index["Ticker"] + index["Currency"].map(suffix).fillna(""))
    portfolio = run((spelled, buyable, current), issuer=0.1)
    check(portfolio, (spelled, buyable, current))           # each ticker as written
    check(portfolio, (index, buyable, current))             # and the issuer as a whole


def test_a_bond_is_exchanged_if_a_second_one_would_break_the_issuer_limit():
    """0.3% of the portfolio is in one yen bond, 0.4% is needed. This bond comes in pieces of at
    least 0.3%, the other one of the same issuer in pieces of at least 0.4%."""
    dollar = [f"USD{i:03d}" for i in range(200)]
    index = pd.DataFrame({
        "ISIN": [*dollar, "YEN1", "YEN2"], "Ticker": [*(b[:5] for b in dollar), "Y", "Y"],
        "Currency": ["USD"] * 200 + ["JPY"] * 2, "Index Weight (%)": [0.498] * 200 + [0.2] * 2,
        "Duration": 5.0, "Maturity": pd.Timestamp("2032-01-15"), "Rating": "A",
        "Sector Level 3": "Banking", "Seniority": "Senior"})
    buyable = pd.DataFrame({
        "ISIN": index["ISIN"], "Dirty Price (base ccy)": 100.0,
        "Min Amount": [1_000] * 200 + [300_000, 400_000],
        "Min Increment": [1_000] * 200 + [100_000] * 2})
    current = pd.DataFrame({
        "ISIN": [*dollar, "YEN1"], "Nominal": [498_000, 499_000] * 100 + [300_000]})
    files = (index, buyable, current)
    trades = check(run(files, issuer=0.05, currency=0.05), files)["trades"]
    assert trades["YEN1"] == -300_000 and trades["YEN2"] == 400_000


def test_the_strict_limits_hold_even_if_the_solver_finds_nothing_in_time(month, monkeypatch):
    monkeypatch.setattr(optimizer, "milp", lambda *_, **__: SimpleNamespace(x=None))
    portfolio = run(month, issuer=0.05, max_bonds=600)
    check(portfolio, month, missed=portfolio.failed["Limit"])


# --- the check itself ------------------------------------------------------------------------

@pytest.fixture(scope="module")
def traded(month):
    index, buyable, current = month
    inputs = with_current(as_inputs(index, buyable), current)
    return rebalance(inputs, Settings(as_of=DAY, turnover=50.0)), inputs


@pytest.mark.parametrize("change, limit", [
    ("a trade is missing", "Current + trade ≠ target"),
    ("a purchase that is not buyable", "Purchases outside the buyable list"),
    ("a trade off the grid", "Trades off the lot grid"),
    ("a rest below the minimum amount", "Trades off the lot grid"),
    ("a tiny trade", "Smallest position or trade"),
    ("a bond outside the index is kept", "Bonds outside the index"),
    ("the purchases are only half as large", "Cash")])
def test_the_check_finds_errors(month, traded, change, limit):
    index, buyable, current = month
    portfolio, inputs = traded
    universe, chosen = portfolio.universe, portfolio.settings
    trades, held = portfolio.result.trades.copy(), portfolio.result.holdings.copy()

    def trade(bond: str, amount: float) -> None:
        """Another size of a trade, in both lists."""
        for table in (trades, held):
            row = table["id"] == bond
            table.loc[row, "trade_nominal"] = amount
            table.loc[row, "nominal"] = table.loc[row, "current_nominal"] + amount

    bought, reduced = trades[trades["trade"] > 0], trades[trades["kind"] == "Reduce"]
    if change == "a trade is missing":
        trades = trades.iloc[1:]
    elif change.startswith("a purchase"):
        other = index.loc[~index["ISIN"].isin(buyable["ISIN"]) & ~index["ISIN"].isin(
            current["ISIN"]), "ISIN"].iloc[0]
        for table in (trades, held):
            table["id"] = table["id"].replace(bought["id"].iloc[0], other)
    elif change == "a trade off the grid":
        trade(bought["id"].iloc[0], bought["trade_nominal"].iloc[0] + 1)
    elif change.startswith("a rest"):
        row = reduced[reduced["min_amount"] >= 100_000].iloc[0]
        trade(row["id"], 1_000 - row["current_nominal"])
    elif change == "a tiny trade":
        row = bought.loc[bought["min_amount"].idxmin()]
        trade(row["id"], row["min_amount"])
    elif change.startswith("a bond"):
        row = trades[trades["must_sell"] != ""].iloc[:1]
        trades = trades.drop(row.index)
        held = pd.concat([held, row.assign(nominal=row["current_nominal"], trade_nominal=0.0)])
    else:
        for bond, amount in zip(bought["id"], bought["trade_nominal"]):
            trade(bond, amount / 2)
    result = replace(portfolio.result, trades=trades.reset_index(drop=True),
                     holdings=held.reset_index(drop=True))
    checks = audit(workbook(universe, result, chosen, inputs, {}), inputs, universe, chosen)
    assert portfolio.failed.empty
    assert limit in set(checks.loc[checks["Status"] == "Not met", "Limit"])


# --- any portfolio, any settings ----------------------------------------------------------------

@pytest.mark.parametrize("seed", [*range(8), *range(9, 13)])
def test_random_portfolios_and_settings(seed):
    """Whatever is held and whatever is asked for: the limits that are never exceeded hold, and
    the check in the app agrees with the check by hand."""
    rng = np.random.default_rng(seed)
    old, index, buyable = month_later(
        *small_files(seed + 30, bonds=1_500, issuers=250, buyable=1_000), seed=seed)
    known = old.merge(buyable, on="ISIN").sample(int(rng.choice([1, 30, 300])), random_state=seed)
    share = rng.exponential(1, len(known))
    price = known["Dirty Price (base ccy)"]
    value = float(rng.choice([2e7, 2e8, 2e9]))
    current = pd.DataFrame({
        "ISIN": known["ISIN"], "Dirty price": price,  # nominals of any size, on no lot grid
        "Nominal": (share / share.sum() * value / price * 100).round(-2)})
    current = current[current["Nominal"] > 0]
    if seed % 3 == 0:
        current = pd.DataFrame({"ISIN": known["ISIN"], "Weight %": share * 100 / share.sum()})
    month = index, buyable, current
    portfolio = run(
        month, issuer=float(rng.choice([0.1, 0.2, 1.0])), rating=float(rng.choice([0.05, 0.5])),
        currency=float(rng.choice([0.02, 0.1, 0.5])), max_bonds=int(rng.choice([100, 300, 2_000])),
        turnover=rng.choice([None, 20.0]), min_weight=float(rng.choice([0.0, 0.01, 0.1])),
        cash_flow=0.0 if seed % 3 == 0 else value * float(rng.choice([0, 0, 0.5, -0.2])))
    failed = set(portfolio.failed["Limit"])
    check(portfolio, month, missed=failed)
    assert not failed or portfolio.result.reasons


# --- Excel -------------------------------------------------------------------------------------

def test_the_excel_file(month):
    portfolio = run(month, cash_flow=1e6)
    assert sheet_names(portfolio.excel, "rebalancing.xlsx") == [
        "Summary", "Trades", "Target portfolio", "Issuers", "Maturity", "Currency", "Rating",
        "Sector", "Seniority", "Settings", "Data checks"]
    summary = pd.read_excel(io.BytesIO(portfolio.excel), sheet_name="Summary", header=None,
                            engine="openpyxl")
    assert summary.iloc[1, 0] == "All limits are met."
    assert list(summary.iloc[3])[:4] == [
        "Limit", "Allowed", "Before the trades", "After the trades"]
    trades = read_table(portfolio.excel, "rebalancing.xlsx", "Trades")
    assert list(trades.columns[:11]) == [
        "Side", "Type", "Reason", "Bond ID", "Name", "Ticker", "Currency", "Current nominal",
        "Trade nominal", "Target nominal", "Dirty price"]
    amount = trades["Trade nominal"].astype(float)
    assert ((amount > 0) == (trades["Side"] == "Buy")).all()
    assert np.allclose(trades["Trade value"].astype(float),
                       amount * trades["Dirty price"].astype(float) / 100)
    settings = pd.read_excel(io.BytesIO(portfolio.excel), sheet_name="Settings",
                             engine="openpyxl").set_index("Setting")
    assert settings.at["Cash to invest (+) or pay out (-)", "Value"] == 1e6
