"""The app itself, driven without a browser."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from conftest import small_files
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).parent.parent / "app.py")
EXCEL = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def as_excel(table: pd.DataFrame) -> bytes:
    buffer = io.BytesIO()
    table.to_excel(buffer, index=False)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def files():
    return small_files()


def start(index: pd.DataFrame | None = None, buyable: pd.DataFrame | None = None) -> AppTest:
    app = AppTest.from_file(APP, default_timeout=90).run()
    for place, table in ((0, index), (1, buyable)):
        if table is not None:
            app.file_uploader[place].upload("bonds.xlsx", as_excel(table), EXCEL)
    app = app.run()
    assert not app.exception
    return app


def press_build(app: AppTest) -> AppTest:
    next(b for b in app.button if b.label == "Build portfolio").click()
    app = app.run()
    assert not app.exception, app.exception
    return app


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
    assert not [b for b in app.button if b.label == "Build portfolio"]
    app.radio[0].set_value("part")
    app = app.run()
    assert not app.exception
    assert "covers" in messages(app)
    assert [b for b in app.button if b.label == "Build portfolio"]


def test_a_total_row_in_a_complete_index_is_no_reason_to_ask(files):
    index = files[0].copy()
    index.loc[len(index), ["ISIN", "Index Weight (%)"]] = ["Total", 100.0]
    app = start(index, files[1])
    assert not app.radio and "not to 100%" not in messages(app)
    assert [b for b in app.button if b.label == "Build portfolio"]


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


def test_example_data_builds():
    app = AppTest.from_file(APP, default_timeout=90).run()
    app.toggle[0].set_value(True)
    app = press_build(app.run())
    assert "All limits are met." in messages(app)
