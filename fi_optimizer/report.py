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

# Sheets with the bonds
HOLDINGS, TRADES, TARGET = "Holdings", "Trades", "Target portfolio"


def shown_dimensions(universe: Universe) -> dict[str, str]:
    """The dimensions the index file has a column for."""
    return {c: t for c, t in DIMENSIONS.items() if c == "bucket" or c in universe.available}


def own_name(result: Result) -> str:
    """What the finished portfolio is called in tables: after rebalancing there are two."""
    return "Portfolio" if result.trades is None else "Target"


def breakdown(universe: Universe, result: Result, column: str) -> pd.DataFrame:
    """Index and portfolio weight per category; for currencies also the duration."""
    own, held = own_name(result), result.holdings
    parts = [("Index", universe.bonds, "target_weight"), (own, held, "weight")]
    if result.trades is not None:
        parts.insert(1, ("Current", universe.bonds, "current"))
    out = pd.DataFrame(index=pd.Index(universe.order[column], name=DIMENSIONS[column]))
    for unit in ("%", "duration") if column == "currency" else ("%",):
        for name, rows, weight in parts:
            values = rows[weight] if unit == "%" else rows[weight] * rows["duration"] / 100
            total = values.groupby(rows[column]).sum()
            out[f"{name} {unit}"] = total.reindex(out.index).fillna(0.0)
        out[f"Active {unit}"] = out[f"{own} {unit}"] - out[f"Index {unit}"]
    out["Bonds"] = held.groupby(column).size().reindex(out.index).fillna(0).astype(int)
    return out.reset_index()


def issuer_table(universe: Universe, result: Result) -> pd.DataFrame:
    """Every issuer of the index or the portfolio, largest overweight first.

    'Index %' is the sum of the weights in the index file, over all currencies and
    including bonds that cannot be bought.
    """
    bonds, held = universe.bonds, result.holdings
    known = bonds[bonds["ticker"] != ""]
    groups = known.groupby("issuer")
    own, name = held.groupby("issuer"), f"{own_name(result)} %"
    out = pd.DataFrame({
        "Index %": groups["index_weight"].sum(),
        **({} if result.trades is None else {"Current %": groups["current"].sum()}),
        name: own["weight"].sum(),
    }).fillna(0.0)
    out["Overweight %"] = out[name] - out["Index %"]
    out["Bonds held"] = own.size().reindex(out.index).fillna(0).astype(int)
    out["Currencies held"] = own["currency"].agg(
        lambda c: ", ".join(sorted(set(c)))).reindex(out.index).fillna("")
    out["Buyable bonds"] = known["can_buy"].groupby(known["issuer"]).sum().astype(int)
    if universe.merged:
        out["Tickers"] = [", ".join(universe.merged.get(i, [i])) for i in out.index]
    return (out.sort_values(["Overweight %", "Index %"], ascending=False)
            .rename_axis("Issuer").reset_index())


def holdings_table(universe: Universe, result: Result) -> pd.DataFrame:
    """The portfolio with the column names used in the app and in Excel. After rebalancing also
    the way there: current + trade = target."""
    return _bond_table(universe, result, result.holdings).drop(
        columns="Trade value", errors="ignore")


def trades_table(universe: Universe, result: Result) -> pd.DataFrame:
    """All trades, sales first. Purchases are positive, sales negative."""
    trades = result.trades
    out = _bond_table(universe, result, trades).drop(columns="Market value", errors="ignore")
    out.insert(0, "Side", np.where(trades["trade"] > 0, "Buy", "Sell"))
    out.insert(1, "Type", trades["kind"])
    if (trades["must_sell"] != "").any():
        out.insert(2, "Reason", trades["must_sell"])
    return out


def _bond_table(universe: Universe, result: Result, rows: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({
        "Bond ID": rows["id"], "Name": rows["name"], "Ticker": rows["ticker"],
        "Currency": rows["currency"]})
    rebalanced = result.trades is not None
    if result.nominal:
        if rebalanced:
            out["Current nominal"] = rows["current_nominal"]
            out["Trade nominal"] = rows["trade_nominal"]
        out["Target nominal" if rebalanced else "Nominal"] = rows["nominal"]
        out["Dirty price"] = rows["price"] * universe.price_per
        if rebalanced:
            out["Trade value"] = rows["trade_value"]
        out["Market value"] = rows["value"]
    if rebalanced:
        out["Current %"], out["Trade %"], out["Target %"] = (
            rows["current"], rows["trade"], rows["weight"])
    else:
        out["Weight %"] = rows["weight"]
    out["Index weight %"] = rows["index_weight"]
    out["Maturity"] = pd.to_datetime(rows["maturity"], errors="coerce")
    out["Bucket"] = rows["bucket"]
    out["Duration"] = rows["duration"]
    out["Rating"], out["Sector"], out["Seniority"] = (
        rows["rating"], rows["sector"], rows["seniority"])
    if result.nominal:
        out["Minimum amount"] = rows["min_amount"]
        out["Increment"] = rows["increment"]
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
    current = universe.current
    if current is not None:
        figures |= {
            "Trades": len(result.trades),
            "Purchases (%)": float(result.trades["trade"].clip(lower=0).sum()),
            "Sales (%)": float(-result.trades["trade"].clip(upper=0).sum()),
            "Turnover (%), purchases plus sales by two": result.turnover,
            "Bonds before the trades": current.bonds,
        }
        if current.value is not None:
            figures["Cash to invest (+) or pay out (-)"] = settings.cash_flow
    if result.nominal:
        figures["Portfolio value"] = settings.portfolio_value if current is None else current.value
        figures["Invested"] = float(held["value"].sum())
    return figures


def settings_table(settings: Settings, inputs: Inputs, files: dict[str, str]) -> pd.DataFrame:
    rows = [(f"{limit.label} limit ({limit.unit})", _off(getattr(settings, limit.key)))
            for limit in LIMITS]
    rebalancing = inputs.current is not None
    rows += [
        ("Maximum number of bonds", _off(settings.max_bonds)),
        (f"Smallest position{' or trade' if rebalancing else ''} (%)", settings.min_weight),
        ("Largest position (%)", _off(settings.max_bond_weight)),
        *([("Maximum turnover (%)", _off(settings.turnover)),
           ("Cash to invest (+) or pay out (-)", settings.cash_flow)] if rebalancing else
          [("Portfolio value", settings.portfolio_value or "not given")]),
        ("Maturity bucket limits (years)", ", ".join(f"{e:g}" for e in settings.bucket_edges)),
        ("As-of date", settings.as_of.isoformat()),
        ("Tickers of one issuer combined", "yes" if settings.merge_tickers else "no"),
        ("Bonds outside the index allowed", "yes" if settings.allow_off_index else "no"),
    ]
    rows += list(files.items())
    for title, columns in (("Index file", inputs.index_columns),
                           ("Buyable list", inputs.buyable_columns),
                           ("Current portfolio", inputs.current_columns)):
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
    "Nominal": "#,##0.##", "nominal": "#,##0.##", "Market value": "#,##0.00",
    "Trade value": "#,##0.00", "Minimum amount": "#,##0.##",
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
            if result.trades is not None:
                checks = checks.rename(columns={"Largest deviation": "After the trades"})
            table(checks, "Summary", 3)
            ws = writer.sheets["Summary"]
            ws.write(0, 0, "Index tracker portfolio" if result.trades is None else
                     "Index tracker portfolio, rebalanced", style["title"])
            ws.write(1, 0, "All limits are met." if not failed else
                     f"{failed} limit{'s are' if failed > 1 else ' is'} not met.",
                     style["bad" if failed else "good"])
            four = book.add_format({"num_format": "#,##0.####"})
            for j, name in enumerate(checks.columns):
                for i, value in enumerate(checks[name], start=4):
                    if name in ("Before the trades", "After the trades",
                                "Largest deviation") and value == value:
                        ws.write(i, j, value, four)
                    elif value == "Not met":
                        ws.write(i, j, value, style["bad"])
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
            where = checks.columns.get_loc("Where")
            ws.set_column(where, where, 24)

        if result.trades is None:
            table(holdings_table(universe, result), HOLDINGS)
        else:
            table(trades_table(universe, result), TRADES)
            table(holdings_table(universe, result), TARGET)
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
