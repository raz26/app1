"""Shared helpers. ``by_hand`` does not use any code of the app on purpose."""

from __future__ import annotations

import io
from collections import defaultdict
from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

from fi_optimizer.data import (
    BUYABLE_FIELDS, CURRENT_FIELDS, INDEX_FIELDS, Inputs, guess_columns, read_table)
from fi_optimizer.demo import demo_files
from fi_optimizer.run import build
from fi_optimizer.settings import Settings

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


def with_current(inputs: Inputs, current: pd.DataFrame) -> Inputs:
    current = current.astype(object).reset_index(drop=True)
    return replace(inputs, current=current,
                   current_columns=guess_columns(current.columns, CURRENT_FIELDS))


def sheet(excel: bytes, name: str) -> list[dict]:
    rows = load_workbook(io.BytesIO(excel), data_only=True)[name].iter_rows(values_only=True)
    header = next(rows)
    return [dict(zip(header, row)) for row in rows]


def by_hand(excel: bytes, index: pd.DataFrame, buyable: pd.DataFrame | None = None,
            value: float | None = None, name=lambda ticker: ticker) -> dict[str, float]:
    """Overweight per issuer, calculated the way one would do it in a separate file:
    portfolio weight per ticker minus the index weight per ticker from the index file."""
    held = sheet(excel, "Holdings")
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


def rebalanced_by_hand(excel: bytes, index: pd.DataFrame, buyable: pd.DataFrame,
                       current: pd.DataFrame, cash: float = 0.0) -> dict:
    """A rebalancing calculated again from the three files and the list of trades: what is held
    after the trades, and how far that is from the index."""
    nominal = "Nominal" in current
    amount = "nominal" if nominal else "%"

    def exported(name: str, column: str) -> pd.Series:
        rows = sheet(excel, name)
        return pd.Series([r[f"{column} {amount}"] for r in rows], dtype=float,
                         index=pd.Index([r["Bond ID"] for r in rows], dtype=object))

    now = current.groupby("ISIN")["Nominal" if nominal else "Weight %"].sum().astype(float)
    trades, listed = exported("Trades", "Trade"), exported("Target portfolio", "Target")
    target = now.add(trades, fill_value=0.0)
    target = target[target.abs() > 1e-6]
    unit = pd.Series(1.0, index=now.index.union(trades.index))
    if nominal:
        price = buyable.set_index("ISIN")["Dirty Price (base ccy)"]
        own = current.drop_duplicates("ISIN").set_index("ISIN")["Dirty price"].astype(float) \
            if "Dirty price" in current else pd.Series(dtype=float)
        unit = price.reindex(unit.index).fillna(own.reindex(unit.index)) / 100
        unit *= 100 / ((now * unit[now.index]).sum() + cash)

    bonds = index.set_index("ISIN")
    benchmark = bonds["Index Weight (%)"]
    share = benchmark * 100 / benchmark.sum()
    weight = target * unit[target.index]
    known = weight[weight.index.isin(bonds.index)]
    later = pd.to_datetime(bonds["Maturity"])
    bonds["Bucket"] = sum((later >= pd.Timestamp(DAY) + pd.DateOffset(years=y)).astype(int)
                          for y in (1, 3, 5, 7, 10, 15, 20, 30))

    def off(column: str, times=1.0) -> float:
        """The largest difference to the index within the groups of a column."""
        groups = bonds[column]
        own = (known * times).groupby(groups[known.index]).sum()
        return float(own.sub((share * times).groupby(groups).sum(), fill_value=0.0).abs().max())

    duration = bonds["Duration"] / 100
    ticker = bonds["Ticker"][known.index]
    over = known.groupby(ticker).sum() - benchmark.groupby(bonds["Ticker"]).sum()
    return {
        "now": now, "trades": trades, "target": target, "listed": listed, "unit": unit,
        "Issuer overweight": float(over.max()),
        "Duration": abs(float((known * duration).sum() - (share * duration).sum())),
        "Maturity bucket weight": off("Bucket"), "Currency weight": off("Currency"),
        "Currency duration": off("Currency", duration), "Rating weight": off("Rating"),
        "Sector weight": off("Sector Level 3"), "Seniority weight": off("Seniority"),
        "Number of bonds": len(target), "Largest position": float(weight.max()),
        "Turnover": float((trades.abs() * unit[trades.index]).sum()) / 2,
        "Cash": 100 - float(weight.sum())}


def month_later(index: pd.DataFrame, buyable: pd.DataFrame, seed: int = 1):
    """Last month's index, and the new index and buyable list: some bonds have left, others have
    joined, weights, durations and prices have moved."""
    rng = np.random.default_rng(seed)
    change = rng.random(len(index))

    def complete(rows: pd.DataFrame) -> pd.DataFrame:
        weight = rows["Index Weight (%)"]
        return rows.assign(**{"Index Weight (%)": weight * 100 / weight.sum()}).reset_index(
            drop=True)

    new = index[change > 0.03]
    new = new.assign(**{
        "Index Weight (%)": new["Index Weight (%)"] * np.exp(rng.normal(0, 0.01, len(new))),
        "Duration": (new["Duration"] - 0.08).clip(lower=0.1)})
    price = buyable["Dirty Price (base ccy)"] * np.exp(rng.normal(0, 0.01, len(buyable)))
    fresh = buyable.assign(**{"Dirty Price (base ccy)": price.round(5)})
    return complete(index[change < 0.97]), complete(new), fresh[rng.random(len(fresh)) < 0.9]


@pytest.fixture(scope="session")
def small():
    return small_files()


@pytest.fixture(scope="session")
def month(small):
    """The new index, the new buyable list, and the portfolio that this app built and exported a
    month ago, read from its Excel file."""
    old, index, buyable = month_later(*small)
    built = build(as_inputs(old, small[1]), Settings(as_of=DAY, portfolio_value=5e8))
    current = read_table(built.excel, "portfolio.xlsx", "Holdings").rename(
        columns={"Bond ID": "ISIN"})
    return index, buyable, current


@pytest.fixture(scope="session")
def full():
    return demo_files(as_of=DAY)
