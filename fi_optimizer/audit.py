"""Checks the finished portfolio against every limit, independently of the optimizer.

The check starts from the Excel file the user gets and from the rows of the input
files, the same way someone would check it by hand. It uses no number that the
optimizer calculated. Only what this check finds is shown as met or not met.
"""

from __future__ import annotations

import pandas as pd

from .data import (
    Inputs, Universe, clean_id, is_yes, issuer_of, read_table, to_number, to_text, to_weight)
from .report import off_grid, shown_dimensions
from .settings import LIMITS, MOST_CASH, Settings

TOLERANCE = 1e-6  # in percent or years


def audit(workbook: bytes, inputs: Inputs, universe: Universe, settings: Settings) -> pd.DataFrame:
    """One row per limit: what is allowed, the largest deviation found, and where."""
    held = read_table(workbook, "portfolio.xlsx", "Holdings")
    held.index = pd.Index(to_text(held["Bond ID"]))
    rows: list[tuple] = []

    def add(name, allowed, actual, unit, where, ok) -> None:
        status = "Off" if allowed is None else "Met" if ok else "Not met"
        rows.append((name, "off" if allowed is None else allowed, actual, unit, where, status))

    def deviation(key: str, active: pd.Series) -> None:
        """The largest deviation in a list of active weights or durations."""
        limit = next(entry for entry in LIMITS if entry.key == key)
        allowed = getattr(settings, key)
        where = active.abs().idxmax()
        worst = float(active[where])
        add(limit.label, allowed, worst, limit.unit, where,
            allowed is None or abs(worst) <= allowed + TOLERANCE)

    # --- positions ----------------------------------------------------------
    if "Nominal" in held:
        amount = to_number(held["Nominal"])
        price = _lookup(inputs, "price", held.index) / universe.price_per
        weight = amount * price * 100 / settings.portfolio_value
    else:
        amount = None
        weight = to_number(held["Weight %"])
    cash = 100 - float(weight.sum())

    # --- issuer limit, straight from the rows of the index file ---------------
    index, columns = inputs.index.drop(universe.skipped), inputs.index_columns
    ticker = to_text(index[columns["ticker"]]).str.upper()
    index_weight = to_weight(index[columns["weight"]]) * universe.factor
    of_bond = _lookup(inputs, "ticker", held.index)
    # Weights are shares of the whole portfolio. If it is fully invested, the limit also has to
    # hold for shares of the invested amount, which differ in the last digits.
    shares = [weight] if cash > MOST_CASH else [weight, weight * 100 / weight.sum()]
    worst, where = float("-inf"), ""
    groupings = [("ticker ", str)] + [("issuer ", issuer_of)] * settings.merge_tickers
    for kind, name in groupings:
        benchmark = index_weight.groupby(ticker.map(name)).sum()
        for share in shares:
            own = share.groupby(of_bond.map(name).to_numpy()).sum()
            over = own.sub(benchmark.reindex(own.index).fillna(0.0))
            if over.max() > worst + TOLERANCE:
                worst, where = float(over.max()), over.idxmax()
                if issuer_of(where) in universe.merged:  # say which of the two is meant
                    where = kind + where
    add("Issuer overweight", settings.issuer, worst, "%", where,
        settings.issuer is None or worst <= settings.issuer + TOLERANCE)

    # --- duration and categories -----------------------------------------------
    bonds = universe.bonds
    own = bonds.drop_duplicates("id").set_index("id").reindex(held.index)
    contribution = bonds["target_weight"] * bonds["duration"] / 100
    own_contribution = weight * own["duration"] / 100
    deviation("duration", pd.Series(
        {"Portfolio": own_contribution.sum() - contribution.sum()}))

    def active(values: pd.Series, own_values: pd.Series, column: str) -> pd.Series:
        return own_values.groupby(own[column].to_numpy()).sum().sub(
            values.groupby(bonds[column]).sum(), fill_value=0.0)

    for column in shown_dimensions(universe):
        key = "maturity" if column == "bucket" else column
        deviation(key, active(bonds["target_weight"], weight, column))
        if column == "currency":
            deviation("currency_duration", active(contribution, own_contribution, column))

    # --- positions and money -----------------------------------------------------
    add("Number of bonds", settings.max_bonds, len(held), "", "",
        settings.max_bonds is None or len(held) <= settings.max_bonds)
    add("Smallest position", settings.min_weight, float(weight.min()), "%", weight.idxmin(),
        weight.min() >= settings.min_weight - TOLERANCE)
    if settings.max_bond_weight is not None:
        add("Largest position", settings.max_bond_weight, float(weight.max()), "%",
            weight.idxmax(), weight.max() <= settings.max_bond_weight + TOLERANCE)
    not_allowed = ~held.index.isin(_buyable_ids(inputs))
    add("Bonds outside the buyable list", 0, int(not_allowed.sum()), "",
        ", ".join(held.index[not_allowed][:3]), not not_allowed.any())
    if amount is not None:
        least, step = (_lookup(inputs, key, held.index) for key in ("min_amount", "increment"))
        wrong = off_grid(amount.to_numpy(), least.fillna(step).to_numpy(),
                         step.fillna(least).to_numpy())
        add("Nominals off the lot grid", 0, int(wrong.sum()), "",
            ", ".join(held.index[wrong][:3]), not wrong.any())
    add("Cash", MOST_CASH, 0.0 if abs(cash) < TOLERANCE else cash, "%", "",
        -TOLERANCE <= cash <= MOST_CASH)

    order = [limit.label for limit in LIMITS]
    rows.sort(key=lambda row: order.index(row[0]) if row[0] in order else len(order))
    return pd.DataFrame(
        rows, columns=["Limit", "Allowed", "Largest deviation", "Unit", "Where", "Status"])


def _lookup(inputs: Inputs, key: str, ids: pd.Index) -> pd.Series:
    """A value per bond ID. Characteristics come from the index file first, prices and
    amounts from the buyable list first."""
    files = [(inputs.index, inputs.index_columns), (inputs.buyable, inputs.buyable_columns)]
    if key != "ticker":
        files.reverse()
    out = pd.Series(index=ids, dtype=object)
    for table, columns in files:
        if table is None or not columns.get(key):
            continue
        cells = table[columns[key]]
        if key == "ticker":
            cells = to_text(cells).str.upper()
            cells = cells.where(cells != "")
        else:
            cells = to_number(cells, whole=key != "price")
            cells = cells.where(cells > 0)
        cells.index = pd.Index(clean_id(to_text(table[columns["id"]])))
        cells = cells[~cells.index.duplicated()]
        out = out.where(out.notna(), cells.reindex(ids))
    return out if key == "ticker" else out.astype(float)


def _buyable_ids(inputs: Inputs) -> set[str]:
    table, columns = (inputs.index, inputs.index_columns) if inputs.buyable is None else (
        inputs.buyable, inputs.buyable_columns)
    ids = clean_id(to_text(table[columns["id"]]))
    if columns.get("buyable"):
        ids = ids[is_yes(table[columns["buyable"]])]
    return set(ids)
