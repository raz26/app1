"""Reading files the way they really look."""

from __future__ import annotations

import io
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from conftest import DAY, as_inputs

from fi_optimizer import data
from fi_optimizer.data import (
    BUYABLE_FIELDS, INDEX_FIELDS, DataError, clean_rating, clean_seniority, guess_columns,
    issuer_of, prepare, read_table, sheet_names, to_maturity, to_number, to_text, to_weight)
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


# --- settings ------------------------------------------------------------------------------

def test_settings_reject_nonsense():
    for wrong in ({"issuer": -0.1}, {"max_bonds": 0}, {"bucket_edges": (3, 1)},
                  {"portfolio_value": 0}, {"bucket_edges": ()}):
        with pytest.raises(ValueError):
            Settings(**wrong)
    assert parse_edges("1; 3, 5  7.5") == (1, 3, 5, 7.5)
    with pytest.raises(ValueError, match="numbers"):
        parse_edges("1, x")


def test_all_known_fields_have_unique_keys():
    for fields in (INDEX_FIELDS, BUYABLE_FIELDS):
        assert len({f.key for f in fields}) == len(fields)
    assert np.isnan(data.to_number(cells("abc"))[0])
