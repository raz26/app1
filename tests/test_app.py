"""The app itself, driven without a browser."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from conftest import DAY, small_files
from streamlit.testing.v1 import AppTest

from fi_optimizer.demo import demo_portfolio

APP = str(Path(__file__).parent.parent / "app.py")
EXCEL = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def as_excel(table: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    table.to_excel(buffer, index=False)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def files():
    return small_files()


@pytest.fixture(scope="module")
def current(files):
    return demo_portfolio(*files, value=3e8, n_bonds=900, as_of=DAY)


def start(*tables: pd.DataFrame | bytes) -> AppTest:
    """The app with these files: index, buyable list, current portfolio."""
    app = AppTest.from_file(APP, default_timeout=90).run()
    for uploader, table in zip(app.file_uploader, tables):
        content = table if isinstance(table, bytes) else as_excel(table)
        uploader.upload("bonds.xlsx", content, EXCEL)
    app = app.run()
    assert not app.exception
    return app


def button(app: AppTest, label: str):
    return next((b for b in app.button if b.label == label), None)


def press(app: AppTest, label: str) -> AppTest:
    button(app, label).click()
    app = app.run()
    assert not app.exception, app.exception
    return app


def press_build(app: AppTest) -> AppTest:
    return press(app, "Build portfolio")


def number(app: AppTest, label: str):
    return next(n for n in app.number_input if n.label.startswith(label))


def messages(app: AppTest) -> str:
    return " ".join(e.value for kind in (app.error, app.warning, app.success, app.info, app.caption)
                    for e in kind)


def test_start_page():
    app = AppTest.from_file(APP, default_timeout=60).run()
    assert not app.exception
    assert "Select the index file" in app.info[0].value


def test_build_change_and_build_again(files):
    app = press_build(start(*files))
    assert "All limits are met." in messages(app)
    assert [t.label for t in app.tabs] == [
        "Holdings", "Issuers", "Maturity", "Currency", "Rating", "Sector", "Seniority"]
    number(app, "Maximum number of bonds").set_value(400)
    app = app.run()
    assert "have changed since" in messages(app)
    app = press_build(app)
    assert "have changed since" not in messages(app)
    assert len(app.session_state["portfolio"].result.holdings) <= 400


def test_nominals_with_a_portfolio_value(files):
    app = start(*files)
    assert "enter the portfolio value" in messages(app)
    number(app, "Portfolio value").set_value(500.0)
    app = press_build(app.run())
    portfolio = app.session_state["portfolio"]
    assert portfolio.result.nominal and "nominal" in portfolio.result.holdings
    assert "nominals for a portfolio of 500,000,000" in messages(app)


def test_partial_index_asks_first(files):
    index, buyable = files
    part = index[index["ISIN"].isin(buyable["ISIN"])].reset_index(drop=True)
    total = part["Index Weight (%)"].sum()
    part.loc[len(part), ["ISIN", "Index Weight (%)"]] = ["Total", total]
    app = start(part, buyable)
    assert f"add up to {total:.6g}, not to 100%" in messages(app)
    assert not button(app, "Build portfolio")
    app.radio[0].set_value("part")
    app = app.run()
    assert not app.exception
    assert "covers" in messages(app)
    assert button(app, "Build portfolio")


def test_a_total_row_in_a_complete_index_is_no_reason_to_ask(files):
    index = files[0].copy()
    index.loc[len(index), ["ISIN", "Index Weight (%)"]] = ["Total", 100.0]
    app = start(index, files[1])
    assert not app.radio and "not to 100%" not in messages(app)
    assert button(app, "Build portfolio")


def test_a_limit_can_be_switched_off(files):
    app = start(*files)
    next(c for c in app.checkbox if "Rating weight" in c.label).uncheck()
    app = press_build(app.run())
    checks = app.session_state["portfolio"].checks.set_index("Limit")
    assert checks.loc["Rating weight", "Status"] == "Off"


def test_missing_column_is_explained(files):
    app = start(files[0].drop(columns="Ticker"))
    assert "Choose the column with the ticker" in messages(app)


def test_wrong_bucket_limits_are_explained(files):
    app = start(*files)
    next(t for t in app.text_input if t.label.startswith("Maturity bucket")).set_value("1, 5, 3")
    app = app.run()
    assert "must be increasing" in messages(app)


# --- rebalancing ------------------------------------------------------------------------

def test_rebalance_and_change_the_settings(files, current):
    app = start(*files)
    assert button(app, "Rebalance").disabled and not button(app, "Build portfolio").disabled
    assert "Select the file with the current portfolio" in messages(app)

    app = start(*files, current)
    assert not button(app, "Rebalance").disabled
    app = press(app, "Rebalance")
    portfolio = app.session_state["portfolio"]
    value, trades = portfolio.universe.current.value, portfolio.result.trades
    assert "All limits are met after the trades." in messages(app)
    assert [t.label for t in app.tabs][:3] == ["Trades", "Target portfolio", "Issuers"]
    shown = {m.label.split(" (")[0]: m.value for m in app.metric}
    assert shown["Trades"] == f"{len(trades):,}" and 0 < len(trades) < 200
    assert shown["Turnover"] == f"{portfolio.result.turnover:.2f}%"

    number(app, "Portfolio value").set_value(100.0)  # only for a new portfolio
    app = app.run()
    assert "have changed since" not in messages(app)
    number(app, "Cash to invest").set_value(30.0)
    app = app.run()
    assert "have changed since these trades were calculated" in messages(app)
    app = press(app, "Rebalance")
    assert "have changed since" not in messages(app)
    portfolio = app.session_state["portfolio"]
    assert portfolio.universe.current.value == pytest.approx(value + 30e6)
    assert portfolio.result.trades["trade_value"].sum() == pytest.approx(30e6, abs=2e5)


def test_the_excel_file_of_the_app_is_the_next_current_portfolio(files):
    app = start(*files)
    number(app, "Portfolio value").set_value(500.0)
    app = press_build(app.run())
    built = app.session_state["portfolio"]
    app = start(*files, built.excel)
    sheet = next(s for s in app.selectbox if s.label == "Sheet of the current portfolio")
    assert sheet.value == "Holdings"
    app = press(app, "Rebalance")
    assert "All limits are met, and no trade is necessary." in messages(app)
    target = app.session_state["portfolio"].result.holdings
    assert dict(zip(target["id"], target["nominal"])) == dict(
        zip(built.result.holdings["id"], built.result.holdings["nominal"]))


def test_building_does_not_depend_on_the_current_portfolio(files, current):
    app = press_build(start(*files, current))
    assert app.tabs[0].label == "Holdings"
    number(app, "Cash to invest").set_value(30.0)
    app = app.run()
    assert "have changed since" not in messages(app)


def test_a_wrong_current_portfolio_is_explained(files, current):
    app = start(*files, current.assign(ISIN=[f"ID{i}" for i in range(len(current))]))
    assert "None of the bonds in the current portfolio is in the index file" in messages(app)
    app = start(*files, current[["ISIN", "Ticker"]])
    assert "Choose the column with the nominal, the market value or the weight" in messages(app)


# --- example data --------------------------------------------------------------------------

@pytest.mark.parametrize("label", ["Build portfolio", "Rebalance"])
def test_example_data(label):
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.toggle[0].set_value(True)
    app = press(app.run(), label)
    assert "All limits are met" in messages(app)
