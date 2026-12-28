"""Result tables and the Excel file."""

from __future__ import annotations

import io

import numpy as np
import pandas as pd

from .data import Inputs, Universe
from .optimizer import Result
from .settings import LIMITS, Settings

# column in the bond table -> title of the table and sheet
DIMENSIONS = {
    "bucket": "Maturity", "currency": "Currency", "rating": "Rating",
    "sector": "Sector", "seniority": "Seniority"}


def shown_dimensions(universe: Universe) -> dict[str, str]:
    """The dimensions the index file has a column for."""
    return {c: t for c, t in DIMENSIONS.items() if c == "bucket" or c in universe.available}


def breakdown(universe: Universe, result: Result, column: str) -> pd.DataFrame:
    """Index and portfolio weight per category; for currencies also the duration."""
    bonds, held = universe.bonds, result.holdings
    out = pd.DataFrame({
        "Index %": bonds.groupby(column)["target_weight"].sum(),
        "Portfolio %": held.groupby(column)["weight"].sum(),
    }).reindex(universe.order[column]).fillna(0.0)
    out["Active %"] = out["Portfolio %"] - out["Index %"]
    if column == "currency":
        index = (bonds["target_weight"] * bonds["duration"] / 100).groupby(bonds[column]).sum()
        own = (held["weight"] * held["duration"] / 100).groupby(held[column]).sum()
        out["Index duration"] = index.reindex(out.index).fillna(0.0)
        out["Portfolio duration"] = own.reindex(out.index).fillna(0.0)
        out["Active duration"] = out["Portfolio duration"] - out["Index duration"]
    out["Bonds"] = held.groupby(column).size().reindex(out.index).fillna(0).astype(int)
    return out.rename_axis(DIMENSIONS[column]).reset_index()


def issuer_table(universe: Universe, result: Result) -> pd.DataFrame:
    """Every issuer of the index or the portfolio, largest overweight first.

    'Index %' is the sum of the weights in the index file, over all currencies and
    including bonds that cannot be bought.
    """
    bonds, held = universe.bonds, result.holdings
    known = bonds[bonds["ticker"] != ""]
    groups = known.groupby("issuer")
    own = held.groupby("issuer")
    out = pd.DataFrame({
        "Index %": groups["index_weight"].sum(),
        "Portfolio %": own["weight"].sum(),
    }).fillna(0.0)
    out["Overweight %"] = out["Portfolio %"] - out["Index %"]
    out["Bonds held"] = own.size().reindex(out.index).fillna(0).astype(int)
    out["Currencies held"] = own["currency"].agg(
        lambda c: ", ".join(sorted(set(c)))).reindex(out.index).fillna("")
    out["Buyable bonds"] = known["can_buy"].groupby(known["issuer"]).sum().astype(int)
    if universe.merged:
        out["Tickers"] = [", ".join(universe.merged.get(i, [i])) for i in out.index]
    return (out.sort_values(["Overweight %", "Index %"], ascending=False)
            .rename_axis("Issuer").reset_index())


def holdings_table(universe: Universe, result: Result) -> pd.DataFrame:
    """The portfolio with the column names used in the app and in Excel."""
    held = result.holdings
    out = pd.DataFrame({
        "Bond ID": held["id"], "Name": held["name"], "Ticker": held["ticker"],
        "Currency": held["currency"]})
    if result.nominal:
        out["Nominal"] = held["nominal"]
        out["Dirty price"] = held["price"] * universe.price_per
        out["Market value"] = held["value"]
    out["Weight %"] = held["weight"]
    out["Index weight %"] = held["index_weight"]
    out["Maturity"] = pd.to_datetime(held["maturity"], errors="coerce")
    out["Bucket"] = held["bucket"]
    out["Duration"] = held["duration"]
    out["Rating"], out["Sector"], out["Seniority"] = (
        held["rating"], held["sector"], held["seniority"])
    if result.nominal:
        out["Minimum amount"] = held["min_amount"]
        out["Increment"] = held["increment"]
    if (out["Name"] == "").all():
        out = out.drop(columns="Name")
    if out["Maturity"].isna().all():
        out = out.drop(columns="Maturity")
    return out


def key_figures(universe: Universe, result: Result, settings: Settings) -> dict[str, float]:
    bonds, held = universe.bonds, result.holdings
    issuers = issuer_table(universe, result)
    out_of_reach = issuers.loc[issuers["Buyable bonds"] == 0, "Index %"].sum()
    figures = {
        "Bonds": len(held),
        "Issuers": held["issuer"].nunique(),
        "Issuers that can be bought": int((issuers["Buyable bonds"] > 0).sum()),
        "Index weight of issuers that cannot be bought (%)": out_of_reach,
        "Portfolio duration": float((held["weight"] * held["duration"]).sum() / 100),
        "Index duration": float((bonds["target_weight"] * bonds["duration"]).sum() / 100),
        "Cash (%)": max(result.cash, 0.0) if abs(result.cash) > 1e-6 else 0.0,
    }
    if result.nominal:
        figures["Portfolio value"] = settings.portfolio_value
        figures["Invested"] = float(held["value"].sum())
    return figures


def settings_table(settings: Settings, inputs: Inputs, files: dict[str, str]) -> pd.DataFrame:
    rows = [(f"{limit.label} limit ({limit.unit})", _off(getattr(settings, limit.key)))
            for limit in LIMITS]
    rows += [
        ("Maximum number of bonds", _off(settings.max_bonds)),
        ("Smallest position (%)", settings.min_weight),
        ("Largest position (%)", _off(settings.max_bond_weight)),
        ("Portfolio value", settings.portfolio_value or "not given"),
        ("Maturity bucket limits (years)", ", ".join(f"{e:g}" for e in settings.bucket_edges)),
        ("As-of date", settings.as_of.isoformat()),
        ("Tickers of one issuer combined", "yes" if settings.merge_tickers else "no"),
        ("Bonds outside the index allowed", "yes" if settings.allow_off_index else "no"),
    ]
    rows += list(files.items())
    for title, columns in (("Index file", inputs.index_columns),
                           ("Buyable list", inputs.buyable_columns)):
        rows += [(f"{title}, column for {key.replace('_', ' ')}", str(column))
                 for key, column in columns.items() if column]
    return pd.DataFrame(rows, columns=["Setting", "Value"])


def _off(value):
    return "off" if value is None else value


# --------------------------------------------------------------------------
# Excel
# --------------------------------------------------------------------------

_FORMATS = {
    "%": "0.0000", "duration": "0.0000", "Duration": "0.000", "Dirty price": "0.0000",
    "Nominal": "#,##0.##", "Market value": "#,##0.00", "Minimum amount": "#,##0.##",
    "Increment": "#,##0.##", "Maturity": "yyyy-mm-dd"}


def workbook(universe: Universe, result: Result, settings: Settings, inputs: Inputs,
             files: dict[str, str], checks: pd.DataFrame | None = None) -> bytes:
    """The Excel file. ``checks`` is what ``audit`` found in the same file without it."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="xlsxwriter") as writer:
        book = writer.book
        style = {
            "title": book.add_format({"bold": True, "font_size": 14}),
            "head": book.add_format({
                "bold": True, "bg_color": "#F0EFEC", "bottom": 1, "text_wrap": True,
                "valign": "top"}),
            "bold": book.add_format({"bold": True}),
            "good": book.add_format({"font_color": "#006300", "bold": True}),
            "bad": book.add_format({"font_color": "#B42323", "bold": True}),
        }

        def table(frame: pd.DataFrame, sheet: str, row: int = 0) -> None:
            frame.to_excel(writer, sheet_name=sheet, index=False, startrow=row)
            ws = writer.sheets[sheet]
            for i, name in enumerate(frame.columns):
                ws.write(row, i, name, style["head"])
                kind = next((f for key, f in _FORMATS.items() if key in str(name)), None)
                longest = max((len(str(v)) for v in frame[name].head(300)), default=0)
                numeric = pd.api.types.is_numeric_dtype(frame[name])
                width = 13 if numeric or name == "Maturity" else min(max(longest, 10) + 2, 60)
                ws.set_column(i, i, max(width, min(len(str(name)) + 2, 16)),
                              book.add_format({"num_format": kind}) if kind and row == 0 else None)
            if row == 0:
                ws.freeze_panes(1, 1)
                if len(frame):
                    ws.autofilter(0, 0, len(frame), len(frame.columns) - 1)

        if checks is not None:
            failed = int((checks["Status"] == "Not met").sum())
            table(checks, "Summary", 3)
            ws = writer.sheets["Summary"]
            ws.write(0, 0, "Index tracker portfolio", style["title"])
            ws.write(1, 0, "All limits are met." if not failed else
                     f"{failed} limit{'s are' if failed > 1 else ' is'} not met.",
                     style["bad" if failed else "good"])
            four = book.add_format({"num_format": "#,##0.####"})
            for i, check in enumerate(checks.itertuples(index=False), start=4):
                ws.write(i, 2, check[2], four)
                ws.write(i, 5, check[5], style["bad"] if check[5] == "Not met" else None)
            row = 6 + len(checks)
            for text in result.reasons:
                ws.write(row, 0, text)
                row += 1
            row += 1
            for name, value in key_figures(universe, result, settings).items():
                ws.write(row, 0, name)
                ws.write(row, 1, value, four)
                row += 1
            ws.set_column(0, 0, 46)
            ws.set_column(4, 4, 24)

        table(holdings_table(universe, result), "Holdings")
        table(issuer_table(universe, result), "Issuers")
        for column, title in shown_dimensions(universe).items():
            table(breakdown(universe, result, column), title)
        table(settings_table(settings, inputs, files), "Settings")
        notes = pd.DataFrame({
            "Data check": [n.text for n in universe.notices] or ["Nothing to report."],
            "Kind": ["Check" if n.warning else "Note" for n in universe.notices] or ["Note"]})
        table(notes, "Data checks")
        writer.sheets["Data checks"].set_column(0, 0, 130)
    return buffer.getvalue()


def off_grid(amount: np.ndarray, least: np.ndarray, step: np.ndarray) -> np.ndarray:
    """True where a nominal is below the minimum or not a whole number of increments."""
    rest = (amount - least) - np.round((amount - least) / step) * step
    noise = 1e-6 * np.minimum(step, 1.0) + 1e-15 * amount  # of the last digits in Excel
    return (amount < least - noise) | (np.abs(rest) > noise)
