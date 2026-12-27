"""Shared helpers. ``by_hand`` does not use any code of the app on purpose."""

from __future__ import annotations

import io
from collections import defaultdict
from datetime import date

import pandas as pd
import pytest
from openpyxl import load_workbook

from fi_optimizer.data import BUYABLE_FIELDS, INDEX_FIELDS, Inputs, guess_columns
from fi_optimizer.demo import demo_files

DAY = date(2026, 6, 30)


def small_files(seed: int = 1, bonds: int = 2_500, issuers: int = 400, buyable: int = 1_700):
    return demo_files(bonds, issuers, buyable, seed=seed, as_of=DAY)


def as_inputs(index: pd.DataFrame, buyable: pd.DataFrame | None = None, **more) -> Inputs:
    """What the app would make of the two tables."""
    index = index.astype(object).reset_index(drop=True)
    if buyable is None:
        return Inputs(index, guess_columns(index.columns, INDEX_FIELDS), **more)
    buyable = buyable.astype(object).reset_index(drop=True)
    return Inputs(index, guess_columns(index.columns, INDEX_FIELDS),
                  buyable, guess_columns(buyable.columns, BUYABLE_FIELDS), **more)


def by_hand(excel: bytes, index: pd.DataFrame, buyable: pd.DataFrame | None = None,
            value: float | None = None, name=lambda ticker: ticker) -> dict[str, float]:
    """Overweight per issuer, calculated the way one would do it in a separate file:
    portfolio weight per ticker minus the index weight per ticker from the index file."""
    rows = load_workbook(io.BytesIO(excel), data_only=True)["Holdings"].iter_rows(values_only=True)
    header = next(rows)
    held = [dict(zip(header, row)) for row in rows]
    if value is None:
        weights = {row["Bond ID"]: row["Weight %"] for row in held}
    else:
        price = dict(zip(buyable["ISIN"], buyable["Dirty Price (base ccy)"]))
        weights = {row["Bond ID"]: row["Nominal"] * price[row["Bond ID"]] / 100 / value * 100
                   for row in held}
    ticker = dict(zip(index["ISIN"], index["Ticker"]))
    over: dict[str, float] = defaultdict(float)
    for bond, weight in weights.items():
        over[name(ticker[bond])] += weight
    for issuer, weight in zip(index["Ticker"], index["Index Weight (%)"]):
        if name(issuer) in over:
            over[name(issuer)] -= weight
    return dict(over)


@pytest.fixture(scope="session")
def small():
    return small_files()


@pytest.fixture(scope="session")
def full():
    return demo_files(as_of=DAY)
