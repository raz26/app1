"""Reading files the way they really look."""

from __future__ import annotations

import io
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from conftest import DAY, as_inputs, with_current

from fi_optimizer import data
from fi_optimizer.data import (
    BUYABLE_FIELDS, CURRENT_FIELDS, INDEX_FIELDS, DataError, clean_rating, clean_seniority,
    guess_columns, issuer_of, portfolio_sheet, prepare, read_table, sheet_names, to_maturity,
    to_number, to_text, to_weight)
from fi_optimizer.report import off_grid
from fi_optimizer.settings import Settings, parse_edges


def cells(*values) -> pd.Series:
    return pd.Series(list(values), dtype=object)


def tiny(**columns) -> pd.DataFrame:
    """Four index bonds of three issuers; any column can be replaced."""
    base = {
        "ISIN": ["A1", "A2", "B1", "C1"], "Ticker": ["AAA", "AAA", "BBB", "CCC"],
        "Index Weight (%)": [40.0, 20.0, 25.0, 15.0], "Duration": [2.0, 4.0, 6.0, 8.0],
        "Maturity": [datetime(2028, 6, 30), datetime(2030, 6, 30), datetime(2034, 1, 1),
                     datetime(2040, 1, 1)],
        "Currency": ["USD", "EUR", "USD", "GBP"], "Rating": ["A", "Baa1", "BBB+ *-", "AA2"],
        "Sector": ["Banking", "BANKING", "Banking", "Energy"],
        "Seniority": ["Sr Unsecured", "Subordinated", "Senior", "Jr Subordinated"]}
    return pd.DataFrame({**base, **columns})


def ready(index: pd.DataFrame, buyable: pd.DataFrame | None = None, **changes):
    return prepare(as_inputs(index, buyable), Settings(as_of=DAY, **changes))


def notes(universe) -> str:
    return " ".join(n.text for n in universe.notices)


# --- columns ------------------------------------------------------------------

@pytest.mark.parametrize("header, key", [
    ("ISIN", "id"), ("Security ID", "id"), ("Bench Weight", "weight"), ("MV %", "weight"),
    ("Index Weight (%)", "weight"), ("OAD", "duration"), ("Mod. Duration", "duration"),
    ("Maturity Date", "maturity"), ("Years to Maturity", "maturity"), ("CCY", "currency"),
    ("Index Rating", "rating"), ("Barclays Level 3", "sector"), ("BCLASS3", "sector"),
    ("Payment Rank", "seniority"), ("Tradable", "buyable"), ("Dirty Price (base ccy)", "price"),
    ("Min Piece", "min_amount"), ("Minimum Amount", "min_amount"), ("Min Increment", "increment")])
def test_headers_are_recognised(header, key):
    assert guess_columns([header], INDEX_FIELDS)[key] == header


@pytest.mark.parametrize("header, key", [
    ("Yield to Maturity", "maturity"), ("Spread Duration", "duration"), ("Level 2", "sector"),
    ("Clean Price", "price"), ("Issuer Name", "ticker"), ("Dirty Price (base ccy)", "currency")])
def test_misleading_headers_are_not_suggested(header, key):
    assert guess_columns([header], INDEX_FIELDS)[key] is None


@pytest.mark.parametrize("header, key", [
    ("Nominal", "nominal"), ("Par Amount", "nominal"), ("Face Value", "nominal"),
    ("Quantity", "nominal"), ("Position", "nominal"), ("Holding", "nominal"),
    ("Nominal Value (local)", "nominal"), ("Market Value (base ccy)", "value"), ("MV", "value"),
    ("Weight %", "weight"), ("Portfolio Weight", "weight"), ("MV %", "weight")])
def test_headers_of_the_current_portfolio_are_recognised(header, key):
    found = guess_columns([header], CURRENT_FIELDS)
    assert {k for k, column in found.items() if column} == {key}


@pytest.mark.parametrize("header, key", [
    ("Min Nominal", "nominal"), ("Trade nominal", "nominal"), ("Market Value (local)", "value"),
    ("Index Weight", "weight"), ("Active Weight", "weight"), ("Issuer Weight", "weight")])
def test_misleading_headers_of_the_current_portfolio_are_not_suggested(header, key):
    assert guess_columns([header], CURRENT_FIELDS)[key] is None


def test_the_best_of_several_columns_wins():
    names = ["Issuer", "Ticker", "Issuer Weight", "Weight", "Index Weight", "Duration Bucket",
             "Duration"]
    found = guess_columns(names, INDEX_FIELDS)
    assert (found["ticker"], found["weight"], found["duration"]) == (
        "Ticker", "Index Weight", "Duration")


# --- files -----------------------------------------------------------------------

def excel(frame: pd.DataFrame, title_rows: int = 0) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        writer.book.add_worksheet("Empty")
        frame.to_excel(writer, sheet_name="Bonds", index=False, startrow=title_rows)
        for i in range(title_rows):
            writer.sheets["Bonds"].write(i, 0, "Global corporate index")
    return buffer.getvalue()


@pytest.mark.parametrize("reader", ["calamine", "openpyxl"])
def test_excel_with_title_rows(reader, monkeypatch):
    if reader == "openpyxl":  # what happens if python-calamine is not installed
        monkeypatch.setitem(__import__("sys").modules, "python_calamine", None)
    content = excel(tiny(), title_rows=3)
    assert sheet_names(content, "x.xlsx") == ["Bonds"]
    table = read_table(content, "x.xlsx")  # the first sheet is empty
    assert list(table.columns) == list(tiny().columns)
    assert ready(table).bonds["index_weight"].tolist() == [40, 20, 25, 15]


def test_csv_with_semicolons_and_decimal_commas():
    text = ("Index\n\nISIN;Ticker;Weight;Duration;Maturity;Currency;Rating;Sector;Seniority\n"
            "A1;AAA;60,5;2,125;30.06.2028;USD;A;Banking;Senior\n"
            "B1;NA;39,5;4,250;01.12.2030;EUR;BBB;Energy;Senior\n")
    bonds = ready(read_table(text.encode("cp1252"), "index.csv")).bonds
    assert bonds["index_weight"].tolist() == [60.5, 39.5]
    assert bonds["duration"].tolist() == [2.125, 4.25]
    assert bonds["maturity"].tolist() == [date(2028, 6, 30), date(2030, 12, 1)]
    assert bonds["ticker"].tolist() == ["AAA", "NA"]  # NA is a ticker, not an empty cell


def test_unreadable_and_empty_files_give_a_clear_message():
    with pytest.raises(DataError, match="could not be opened"):
        read_table(b"not an excel file", "x.xlsx")
    with pytest.raises(DataError, match="empty"):
        read_table(b"", "x.csv")
    with pytest.raises(DataError, match="no data"):
        read_table(b"ISIN,Ticker,Weight\n", "x.csv")


# --- cells -------------------------------------------------------------------------

def test_numbers():
    assert to_number(cells("1,234.5", "7.25", 3)).tolist() == [1234.5, 7.25, 3]
    assert to_number(cells("1.234,5", "7,25")).tolist() == [1234.5, 7.25]
    assert to_number(cells("7,125", "0,250")).tolist() == [7.125, 0.25]
    assert to_number(cells("0.5%", "12 %")).tolist() == [0.5, 12]
    assert to_number(cells("0.125", "7.250")).tolist() == [0.125, 7.25]
    assert to_number(cells("100,000", "1,000"), whole=True).tolist() == [100_000, 1_000]
    assert to_number(cells("100.000", "1.000"), whole=True).tolist() == [100_000, 1_000]
    assert to_number(cells("1\u00a0000", "200'000"), whole=True).tolist() == [1_000, 200_000]
    assert to_number(cells("#N/A", "", None, "n.a.", True)).isna().all()


def test_weights_and_market_values_as_text():
    assert to_weight(cells("0,125", "1,250")).tolist() == [0.125, 1.25]
    assert to_weight(cells("0.125", "1.250")).tolist() == [0.125, 1.25]
    assert to_weight(cells("123,456", "900")).tolist() == [123_456, 900]
    assert to_weight(cells("60,5", "39,5")).tolist() == [60.5, 39.5]


def test_text():
    assert to_text(cells(" bac\u00a0 us ", 700.0, "#N/A N/A", None, float("nan"), "-")).tolist() \
        == ["bac us", "700", "", "", "", ""]


def test_maturities():
    values = cells(datetime(2029, 6, 30), date(2029, 6, 29), 47_299.0, 20290630, 3.0, "2029-06-30",
                   None, "Perpetual", datetime(9999, 12, 31))
    dates, years = to_maturity(values, DAY)
    assert dates[0] == dates[2] == dates[3] == dates[5] == date(2029, 6, 30)
    assert years[[0, 2, 3, 4, 5]].tolist() == [3.0] * 5
    assert years[1] < 3
    assert years[6:].isna().all() and dates[6:].isna().all()


@pytest.mark.parametrize("texts, expected", [
    (("15/03/2031", "02/04/2032"), date(2032, 4, 2)),   # 15 can only be a day
    (("03/15/2031", "02/04/2032"), date(2032, 2, 4)),   # so here the month comes first
    (("03/15/31", "02/04/75"), date(2075, 2, 4))])      # not 1975
def test_day_and_month_order_is_taken_from_the_whole_column(texts, expected):
    assert to_maturity(cells(*texts), DAY)[0][1] == expected


def test_bucket_edges_belong_to_the_longer_bucket():
    dates = [datetime(2027, 6, 30), datetime(2029, 6, 29), datetime(2029, 6, 30),
             datetime(2056, 7, 1)]
    assert ready(tiny(Maturity=dates)).bonds["bucket"].tolist() == ["1-3y", "1-3y", "3-5y", ">30y"]


def test_ready_made_buckets_and_perpetuals():
    universe = ready(tiny(Maturity=["1-3 years", "10+ years", "3-5 years", None]))
    assert universe.order["bucket"] == ["1-3 years", "3-5 years", "10+ years", "No maturity"]


def test_categories():
    assert [clean_rating(t) for t in ("Aa1", "BBB+ *-", "Baa3", "BBB+u", "A1", "aaa", "NR")] == [
        "AA+", "BBB+", "BBB-", "BBB+", "A+", "AAA", "NR"]
    assert [clean_seniority(t) for t in (
        "Sr Unsecured", "Senior Non-Preferred", "Subordinated", "Senior Subordinated", "Jr Sub",
        "Tier 2", "AT1", "1st lien", "Unsubordinated", "Other")] == [
        "Senior", "Senior", "Subordinated", "Subordinated", "Subordinated", "Subordinated",
        "Subordinated", "Senior", "Senior", "Other"]
    assert set(ready(tiny()).bonds["sector"]) == {"Banking", "Energy"}


def test_ticker_variants():
    assert {issuer_of(t) for t in (
        "BAC", "BAC US", "BAC LN EQUITY", "BAC CORP", "BAC_EUR", "BAC-USD", "BAC GBP")} == {"BAC"}
    for ticker in ("BRK/A", "T", "NA", "BANK OF AMERICA", "CITIGROUP INC", "EUR"):
        assert issuer_of(ticker) == ticker


# --- what the app must not do silently --------------------------------------------------

@pytest.mark.parametrize("weights", [[4, 2, 2.5, 1.5], [30, 20, 10, 5], [4e6, 2e6, 1e6, 1e6]])
def test_weights_that_do_not_add_up_stop_with_a_question(weights):
    with pytest.raises(DataError, match="not to 100%"):
        ready(tiny(**{"Index Weight (%)": weights}))


def test_total_rows_duplicates_and_missing_values_are_reported():
    index = pd.concat([tiny(), tiny().iloc[[3]]], ignore_index=True)
    index["Index Weight (%)"] = [40, 20, 25, 10, 5]
    index.loc[len(index), ["ISIN", "Index Weight (%)"]] = ["Total", 100]
    index.loc[1, "Duration"] = None
    index.loc[2, "Rating"] = None
    universe = ready(index)
    bonds = universe.bonds.set_index("id")
    assert bonds["index_weight"].to_dict() == {"A1": 40, "A2": 20, "B1": 25, "C1": 15}
    assert not bonds.loc["A2", "can_buy"] and bonds.loc["A2", "duration"] > 0
    assert bonds.loc["B1", "rating"] == "Unknown"
    for part in ("without any bond details", "more than once", "without a duration",
                 "without a rating"):
        assert part in notes(universe)


def test_subtotals_per_issuer_do_not_count():
    """They would double the index weight of the issuer and with it loosen its limit."""
    index = tiny()
    for row in (["", "AAA", 60], ["", "BBB", 25], ["Grand Total", "All", 100]):
        index.loc[len(index), ["ISIN", "Ticker", "Index Weight (%)"]] = row
    universe = ready(index)
    assert universe.bonds.groupby("ticker")["index_weight"].sum().to_dict() == {
        "AAA": 60, "BBB": 25, "CCC": 15}
    assert universe.skipped.tolist() == [4, 5, 6]
    assert "3 rows without any bond details" in notes(universe)


def test_bond_without_id_keeps_its_index_weight():
    universe = ready(tiny(ISIN=["A1", None, "B1", "C1"]))
    assert universe.bonds["index_weight"].sum() == 100
    assert universe.bonds["can_buy"].tolist() == [True, False, True, True]


def test_negative_weights_stop():
    with pytest.raises(DataError, match="negative"):
        ready(tiny(**{"Index Weight (%)": [60, 25, 20, -5]}))


def test_missing_optional_column_is_reported_and_not_matched():
    universe = ready(tiny().drop(columns="Seniority"))
    assert "seniority" not in universe.available and "no column for seniority" in notes(universe)


def test_missing_required_column_stops():
    with pytest.raises(DataError, match="ticker"):
        ready(tiny().drop(columns="Ticker"))


def test_almost_every_bond_with_its_own_ticker_is_suspicious():
    index = pd.concat([tiny()] * 25, ignore_index=True)
    index["ISIN"] = [f"X{i}" for i in range(100)]
    index["Ticker"] = [f"T{i} 3.5 05/01/30" for i in range(100)]
    index["Index Weight (%)"] = 1.0
    assert "own ticker" in notes(ready(index))


# --- buyable list -----------------------------------------------------------------------

def test_buyable_list_and_its_flag():
    listed = pd.DataFrame({"ISIN": ["a1 Corp", "B1", "C1", "ZZ"], "Buyable": ["yes", "x", "no", 1]})
    universe = ready(tiny(), listed)
    assert universe.bonds.set_index("id")["can_buy"].to_dict() == {
        "A1": True, "A2": False, "B1": True, "C1": False}
    assert "1 buyable bond not in the index: not bought" in notes(universe)


def test_buyable_column_in_the_index_file():
    universe = ready(tiny(Buyable=["Y", "N", True, 0]))
    assert universe.bonds["can_buy"].tolist() == [True, False, True, False]


def test_different_kinds_of_id_stop_with_examples():
    with pytest.raises(DataError, match="same kind of ID"):
        ready(tiny(), pd.DataFrame({"ISIN": ["0001", "0002"]}))


def test_bonds_outside_the_index_only_if_allowed():
    extra = tiny().iloc[[0, 1]].assign(ISIN=["A1", "NEW"], Ticker=["AAA", "DDD"])
    assert "NEW" not in set(ready(tiny(), extra).bonds["id"])
    bonds = ready(tiny(), extra, allow_off_index=True).bonds.set_index("id")
    assert bonds.loc["NEW", "can_buy"] and bonds.loc["NEW", "index_weight"] == 0


def test_prices_and_lots():
    listed = pd.DataFrame({
        "ISIN": ["A1", "A2", "B1", "C1"], "Dirty Price": [99.0, 101.0, None, 98.0],
        "Min Amount": [1000, None, 1000, None], "Increment": [None, 5000, 1000, None]})
    universe = ready(tiny(), listed, portfolio_value=1e8)
    bonds = universe.bonds.set_index("id")
    assert universe.has_lots and universe.price_per == 100
    assert bonds.loc["A1", ["price", "min_amount", "increment"]].tolist() == [0.99, 1000, 1000]
    assert bonds.loc["A2", ["min_amount", "increment"]].tolist() == [5000, 5000]
    assert bonds["can_buy"].to_dict() == {"A1": True, "A2": True, "B1": False, "C1": False}
    per_one = listed.assign(**{"Dirty Price": [0.99, 1.01, None, 0.98]})
    assert ready(tiny(), per_one).price_per == 1


def test_tickers_that_differ_between_the_files_are_reported():
    listed = pd.DataFrame({"ISIN": ["A1", "B1", "C1"], "Ticker": ["AAA US", "BBB", "CCC"]})
    assert "different ticker" not in notes(ready(tiny(), listed))  # only another spelling
    listed.loc[1, "Ticker"] = "XYZ"
    universe = ready(tiny(), listed)
    assert "1 bond with a different ticker" in notes(universe)
    assert "B1: BBB in the index file, XYZ in the buyable list" in notes(universe)
    assert universe.bonds.set_index("id").loc["B1", "ticker"] == "BBB"


def test_buyable_list_without_a_buyable_bond():
    listed = pd.DataFrame({"ISIN": ["A1", "B1"], "Buyable": ["no", "no"]})
    with pytest.raises(DataError, match=r"no bond that can be bought.*yes/no column \('Buyable'\)"):
        ready(tiny(), listed)


def test_lot_grid():
    amount = np.array([100_000_000, 100_000_001, 200_000_000, 50_000_000, 1_250.01, 1_250.013])
    least = np.array([100_000_000] * 4 + [1_000.0] * 2)
    step = np.array([100_000_000] * 4 + [0.01] * 2)
    assert off_grid(amount, least, step).tolist() == [False, True, False, True, False, True]


def test_yen_prices_that_are_not_in_base_currency_are_noticed():
    listed = pd.DataFrame({"ISIN": ["A1", "A2", "B1", "C1"], "Dirty Price": [99, 98, 101, 100],
                           "Min Amount": 1000, "Increment": 1000})
    index = tiny(Currency=["USD", "JPY", "USD", "GBP"])
    assert "base currency" in notes(ready(index, listed, portfolio_value=1e8))


# --- current portfolio -------------------------------------------------------------------

LOTS = pd.DataFrame({
    "ISIN": ["A1", "A2", "B1", "C1"], "Dirty Price": [100.0, 110.0, 95.0, 120.0],
    "Min Amount": 1000, "Increment": 1000})


def owned(current, index: pd.DataFrame | None = None, buyable: pd.DataFrame | None = LOTS,
          **changes):
    inputs = as_inputs(tiny() if index is None else index, buyable)
    return prepare(with_current(inputs, pd.DataFrame(current)), Settings(as_of=DAY, **changes))


def shares(universe, column: str = "current") -> dict:
    values = universe.bonds.set_index("id")[column]
    return {bond: round(value, 6) for bond, value in values.items() if value}


def test_nominals_are_valued_at_the_prices_of_the_new_files():
    """An old price in the portfolio file does not matter if the other files have a new one."""
    universe = owned({"ISIN": ["A1", "B1"], "Nominal": ["1,000,000", "2,000,000"],
                      "Dirty Price": [90.0, 90.0]})
    current = universe.current
    assert current.nominal and current.value == 1e6 + 1.9e6 and current.bonds == 2
    assert shares(universe) == {"A1": round(100 / 2.9, 6), "B1": round(190 / 2.9, 6)}
    assert shares(universe, "current_nominal") == {"A1": 1e6, "B1": 2e6}


def test_a_portfolio_file_the_way_it_really_looks():
    lines = pd.DataFrame(
        [["a1 Corp", "Bank A", 1_000_000, 1_000_000.0], ["B1", "Bank B", 2_000_000, 1_900_000.0],
         ["C1", "Sold last week", 0, 0.0], ["A2", "Amount is missing", None, None],
         ["CASH EUR", "Cash balance", 250_000, 250_000.0],
         ["RXH7 Comdty", "Euro bund future", 20, 0.0], [None, "FX forward USD", 5_000, 5_000.0],
         [None, "Unknown", 7_000, 7_000.0], [None, None, None, None],
         ["Total", None, 3_262_020, 3_162_000.0], ["Source: custodian", None, None, None]],
        columns=["ISIN", "Security Name", "Nominal", "Market Value (base ccy)"])
    universe = owned(read_table(excel(lines, title_rows=4), "positions.xlsx"))
    assert universe.current.value == 2.9e6
    assert shares(universe, "current_nominal") == {"A1": 1e6, "B1": 2e6}
    told = {n.text: n.warning for n in universe.notices if "current portfolio" in n.text}
    assert told == {
        "1 line in the current portfolio with totals: ignored (TOTAL 3,262,020).": False,
        "3 lines in the current portfolio with cash or other positions that are not bonds: ignored "
        "(CASH EUR Cash balance 250,000; RXH7 COMDTY Euro bund future 20; FX forward USD 5,000). "
        "Cash that is to be invested can be entered in the settings under 'Rebalancing'.": True,
        "1 line in the current portfolio without a bond ID: ignored (Unknown 7,000).": True,
        "2 lines in the current portfolio without a nominal: ignored (A2 Amount is missing; "
        "SOURCE: CUSTODIAN).": True}


def test_bonds_in_the_index_are_never_mistaken_for_cash_or_totals():
    names = ["First Cash 4.625 2028", "Total Capital 3.7 2040"]
    universe = owned({"ISIN": ["A1", "B1"], "Name": names, "Nominal": [1e6, 1e6]})
    assert universe.current.bonds == 2 and "ignored" not in notes(universe)


def test_repeated_lines_of_the_current_portfolio_are_added():
    universe = owned({"ISIN": ["A1", "B1", "A1"], "Nominal": [1e6, 2e6, 5e5]})
    assert shares(universe, "current_nominal") == {"A1": 1.5e6, "B1": 2e6}
    assert "1 bond listed more than once in the current portfolio: added" in notes(universe)


@pytest.mark.parametrize("weights, expected", [
    ([60, 40], [60, 40]), (["60%", "40%"], [60, 40]), ([0.6, 0.4], [60, 40]),
    ([60, 37], [60, 37]), ([60.3, 40.2], [60, 40])])
def test_weights_of_the_current_portfolio(weights, expected):
    universe = owned({"ISIN": ["A1", "B1"], "Weight": weights})
    assert list(shares(universe).values()) == pytest.approx(expected)
    assert not universe.current.nominal and universe.current.value is None
    assert ("3.00% is treated as cash to invest" in notes(universe)) == (sum(expected) < 100)


def test_market_values_as_the_only_amount():
    universe = owned({"ISIN": ["A1", "B1"], "Market Value": [3e6, 1e6]}, cash_flow=1e6)
    assert shares(universe) == {"A1": 60, "B1": 20}
    assert universe.current.value == 5e6
    assert universe.current.why_weights == "no nominals in the current portfolio"


def test_nominals_without_lots_give_weights():
    universe = owned({"ISIN": ["A1", "B1"], "Nominal": [1e6, 1e6]},
                     buyable=LOTS[["ISIN", "Dirty Price"]])
    assert not universe.current.nominal
    assert universe.current.why_weights == "no minimum amount and increment"
    assert shares(universe) == {"A1": round(100 / 1.95, 6), "B1": round(95 / 1.95, 6)}


def test_a_price_of_the_portfolio_file_is_used_only_if_there_is_no_other():
    prices = LOTS.iloc[:3]
    held = {"ISIN": ["A1", "C1"], "Nominal": [1e6, 1e6]}
    universe = owned({**held, "Dirty Price": [101.0, 80.0]}, buyable=prices)
    assert universe.current.value == 1.8e6
    assert "1 held bond valued with the price of the current portfolio file" in notes(universe)
    universe = owned({**held, "Market Value": [1.01e6, 0.8e6]}, buyable=prices)
    assert universe.current.value == 1.8e6
    with pytest.raises(DataError, match=r"1 bond in the current portfolio without a .*\(C1\)"):
        owned(held, buyable=prices)


def test_prices_of_the_portfolio_file_in_local_currency_are_refused():
    """A yen price of 100 taken as base currency would make the position 150 times too large."""
    index = tiny(Currency=["JPY", "USD", "USD", "JPY"])
    listed = LOTS.iloc[:3].assign(**{"Dirty Price": [0.65, 99.0, 101.0]})
    held = {"ISIN": ["A1", "B1", "C1"], "Nominal": [1e8, 1e6, 1e8], "Price": [100.0, 101.0, 98.0]}
    with pytest.raises(DataError, match=r"not in base currency \(JPY\)"):
        owned(held, index, listed)
    universe = owned({**held, "Price": [0.65, 101.0, 0.64]}, index, listed)
    assert universe.current.value == pytest.approx(0.65e6 + 1.01e6 + 0.64e6)


def test_nominals_in_thousands_are_noticed():
    held = {"ISIN": ["A1", "B1"], "Nominal": [1000, 2000], "Market Value": [1.0e6, 1.9e6]}
    assert "full amounts, not thousands" in notes(owned(held))


def test_bonds_that_cannot_stay():
    held = {"ISIN": ["A1", "OLD", "B1", "NEW"], "Nominal": [1e6] * 4, "Dirty Price": 100.0,
            "Ticker": ["AAA", "DDD", "BBB", ""], "Duration": [2.0, None, 6.0, 3.0]}
    index = tiny(Ticker=["AAA", "AAA", "", "CCC"])
    assert {b: r for b, r in zip(*owned(held, index).bonds[["id", "must_sell"]].T.values) if r} == {
        "OLD": "Not in the index", "NEW": "Not in the index", "B1": "No ticker"}
    allowed = owned(held, index, allow_off_index=True)
    assert {b: r for b, r in zip(*allowed.bonds[["id", "must_sell"]].T.values) if r} == {
        "OLD": "No duration", "NEW": "No ticker", "B1": "No ticker"}


def test_held_bonds_that_are_not_buyable_may_stay():
    universe = owned({"ISIN": ["A1", "C1"], "Nominal": [1e6, 1e6], "Dirty Price": 100.0},
                     buyable=LOTS.iloc[:3])
    bonds = universe.bonds.set_index("id")
    assert not bonds.loc["C1", "can_buy"] and bonds.loc["C1", "must_sell"] == ""
    assert "1 held bond that cannot be bought at the moment: kept or sold." in notes(universe)
    assert "1 held bond without a minimum amount and increment: kept or sold completely." \
        in notes(universe)


def test_the_buyable_list_also_has_prices_for_bonds_that_cannot_be_bought():
    """If it contains every bond with a yes or no, a held bond with a no is valued with it."""
    listed = LOTS.assign(Buyable=["yes", "yes", "yes", "no"])
    listed.loc[4] = ["OLD", 80.0, 2000, 1000, "no"]
    universe = owned({"ISIN": ["A1", "C1", "OLD"], "Nominal": [1e6] * 3}, buyable=listed)
    bonds = universe.bonds.set_index("id")
    assert universe.current.value == 1e6 + 1.2e6 + 0.8e6
    assert not bonds.loc["C1", "can_buy"] and bonds.loc["C1", "increment"] == 1000
    assert bonds.loc["OLD", "must_sell"] == "Not in the index"


@pytest.mark.parametrize("current, message", [
    ({"Bond": ["A1"], "Nominal": [1e6]}, "Choose the column with the bond ID in the current"),
    ({"ISIN": ["A1"], "Comment": ["x"]}, "Choose the column with the nominal, the market value or"),
    ({"ISIN": ["A1", "B1"], "Nominal": [0, 0]}, "The current portfolio has no bonds"),
    ({"ISIN": ["A1", "B1"], "Nominal": [1e6, -5e5]}, r"negative positions \(B1\)"),
    ({"ISIN": ["0001"], "Nominal": [1e6]}, "same kind of ID"),
    ({"ISIN": ["A1", "B1"], "Weight": [30, 12]}, "add up to 42, not to about 100%"),
    ({"ISIN": ["A1", "B1"], "Weight": [600, 400]}, "add up to 1,000, not to about 100%")])
def test_problems_of_the_current_portfolio_are_explained(current, message):
    with pytest.raises(DataError, match=message):
        owned(current)


def test_the_sheet_with_the_portfolio_is_found():
    assert portfolio_sheet(["Summary", "Trades", "Target portfolio"]) == "Target portfolio"
    assert portfolio_sheet(["Summary", "Holdings", "Issuers"]) == "Holdings"
    assert portfolio_sheet(["Notes", "Positions 2026"]) == "Positions 2026"
    assert portfolio_sheet(["Sheet1"]) is None


# --- settings ------------------------------------------------------------------------------

def test_settings_reject_nonsense():
    for wrong in ({"issuer": -0.1}, {"max_bonds": 0}, {"bucket_edges": (3, 1)},
                  {"portfolio_value": 0}, {"bucket_edges": ()}, {"turnover": -1}):
        with pytest.raises(ValueError):
            Settings(**wrong)
    assert parse_edges("1; 3, 5  7.5") == (1, 3, 5, 7.5)
    with pytest.raises(ValueError, match="numbers"):
        parse_edges("1, x")


def test_all_known_fields_have_unique_keys():
    for fields in (INDEX_FIELDS, BUYABLE_FIELDS, CURRENT_FIELDS):
        assert len({f.key for f in fields}) == len(fields)
    assert np.isnan(data.to_number(cells("abc"))[0])
