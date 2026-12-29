"""Checks the finished portfolio against every limit, independently of the optimizer.

The check starts from the Excel file the user gets and from the rows of the input
files, the same way someone would check it by hand. It uses no number that the
optimizer calculated. Only what this check finds is shown as met or not met.
"""

from __future__ import annotations

import pandas as pd

from .data import (
    DataError, Inputs, Universe, clean_id, is_yes, issuer_of, read_table, to_number, to_text,
    to_weight)
from .report import HOLDINGS, TARGET, TRADES, off_grid, shown_dimensions
from .settings import LIMITS, MOST_CASH, Settings

TOLERANCE = 1e-6  # in percent or years


def audit(workbook: bytes, inputs: Inputs, universe: Universe, settings: Settings) -> pd.DataFrame:
    """One row per limit: what is allowed, the largest deviation found, and where.

    After rebalancing also the largest deviation before the trades.
    """
    rebalanced = universe.current is not None
    held = _sheet(workbook, TARGET if rebalanced else HOLDINGS)
    if rebalanced:
        now, weight_now, value = _current(inputs, universe, settings)
    else:
        value = settings.portfolio_value

    # --- weights, from the nominals if there are any --------------------------
    nominal = ("Target nominal" if rebalanced else "Nominal") in held
    if nominal:
        amount = to_number(held["Target nominal" if rebalanced else "Nominal"])
        weight = amount * _prices(inputs, universe, held.index) * 100 / value
    else:
        amount = weight = to_number(held["Target %" if rebalanced else "Weight %"])
    found = _measure(weight, inputs, universe, settings)
    before = _measure(weight_now, inputs, universe, settings) if rebalanced else {}

    rows: list[tuple] = []

    def add(name, allowed, actual, unit, where, ok) -> None:
        status = "Off" if allowed is None else "Met" if ok else "Not met"
        rows.append((name, "off" if allowed is None else allowed,
                     before.get(name, (None, ""))[0], actual, unit, where, status))

    for limit in LIMITS:
        if limit.label in found:
            allowed, (worst, where) = getattr(settings, limit.key), found[limit.label]
            size = worst if limit.key == "issuer" else abs(worst)
            add(limit.label, allowed, worst, limit.unit, where,
                allowed is None or size <= allowed + TOLERANCE)

    # --- positions, trades and money --------------------------------------------
    add("Number of bonds", settings.max_bonds, len(held), "", "",
        settings.max_bonds is None or len(held) <= settings.max_bonds)
    if not rebalanced:
        add("Smallest position", settings.min_weight, float(weight.min()), "%", weight.idxmin(),
            weight.min() >= settings.min_weight - TOLERANCE)
    if settings.max_bond_weight is not None:
        largest, where = found["Largest position"]
        add("Largest position", settings.max_bond_weight, largest, "%", where,
            largest <= settings.max_bond_weight + TOLERANCE)

    def count(name: str, wrong: pd.Series) -> None:
        """Bonds that should not exist."""
        add(name, 0, int(wrong.sum()), "", ", ".join(wrong.index[wrong][:3]), not wrong.any())

    def outside(ids: pd.Index) -> pd.Series:
        return pd.Series(~ids.isin(_buyable_ids(inputs)), index=ids)

    def off_lots(amounts: pd.Series) -> pd.Series:
        least, step = (_lookup(inputs, k, amounts.index) for k in ("min_amount", "increment"))
        least, step = least.fillna(step), step.fillna(least)  # one of the two is enough
        return least.isna() | off_grid(amounts.to_numpy(float), least.to_numpy(), step.to_numpy())

    if rebalanced:
        trades = _sheet(workbook, TRADES)
        traded = to_number(trades["Trade nominal" if nominal else "Trade %"])
        share = traded * _prices(inputs, universe, traded.index) * 100 / value \
            if nominal else traded
        start = now if nominal else weight_now
        gap = start.add(traded, fill_value=0.0).sub(amount, fill_value=0.0).abs()
        count("Current + trade ≠ target",
              gap > (TOLERANCE if not nominal else 1e-9 * start.abs().max() + 1e-6))
        # A position can be sold completely, whatever its size.
        part = traded[(traded > 0) | traded.index.isin(held.index)]
        least = pd.concat([share[part.index].abs(), weight[part.index]], axis=1).min(axis=1)
        if len(part):
            add("Smallest position or trade", settings.min_weight, float(least.min()), "%",
                least.idxmin(), least.min() >= settings.min_weight - TOLERANCE)
        turnover = float(share.abs().sum()) / 2
        add("Turnover", settings.turnover, turnover, "%", "",
            settings.turnover is None or turnover <= settings.turnover + TOLERANCE)
        if not settings.allow_off_index:
            gone = _outside_index(inputs, universe, weight_now.index)
            before["Bonds outside the index"] = int(gone.sum()), ""
            count("Bonds outside the index", _outside_index(inputs, universe, held.index))
        count("Purchases outside the buyable list", outside(traded.index[traded > 0]))
        if nominal:  # and nothing below the minimum amount may be left of a position
            least = _lookup(inputs, "min_amount", part.index).fillna(0.0)
            count("Trades off the lot grid",
                  off_lots(part.abs()) | (amount[part.index] < least * (1 - 1e-9)))
    else:
        count("Bonds outside the buyable list", outside(held.index))
        if nominal:
            count("Nominals off the lot grid", off_lots(amount))
    cash = found["Cash"][0]
    add("Cash", MOST_CASH, cash, "%", "", -TOLERANCE <= cash <= MOST_CASH)

    out = pd.DataFrame(rows, columns=[
        "Limit", "Allowed", "Before the trades", "Largest deviation", "Unit", "Where", "Status"])
    return out if rebalanced else out.drop(columns="Before the trades")


def _measure(weight: pd.Series, inputs: Inputs, universe: Universe,
             settings: Settings) -> dict[str, tuple[float, str]]:
    """The largest deviation per limit, and where it is, for weights by bond ID."""
    cash = 100 - float(weight.sum())
    found = {"Cash": (0.0 if abs(cash) < TOLERANCE else cash, ""),
             "Number of bonds": (len(weight), ""),
             "Largest position": (float(weight.max()), weight.idxmax())}

    # --- issuer limit, straight from the rows of the index file ---------------
    index, columns = inputs.index.drop(universe.skipped), inputs.index_columns
    ticker = to_text(index[columns["ticker"]]).str.upper()
    index_weight = to_weight(index[columns["weight"]]) * universe.factor
    of_bond = _lookup(inputs, "ticker", weight.index).fillna("")
    # Weights are shares of the whole portfolio. If it is fully invested, the limit also has to
    # hold for shares of the invested amount, which differ in the last digits.
    shares = [weight] if abs(cash) > MOST_CASH else [weight, weight * 100 / weight.sum()]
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
    found["Issuer overweight"] = worst, where

    # --- duration and categories -----------------------------------------------
    bonds = universe.bonds
    own = bonds.drop_duplicates("id").set_index("id").reindex(weight.index)
    contribution = bonds["target_weight"] * bonds["duration"] / 100
    own_contribution = weight * own["duration"] / 100

    def deviation(key: str, active: pd.Series) -> None:
        """The largest deviation in a list of active weights or durations."""
        place = active.abs().idxmax()
        label = next(limit.label for limit in LIMITS if limit.key == key)
        found[label] = float(active[place]), place

    def active(values: pd.Series, own_values: pd.Series, column: str) -> pd.Series:
        return own_values.groupby(own[column].to_numpy()).sum().sub(
            values.groupby(bonds[column]).sum(), fill_value=0.0)

    deviation("duration", pd.Series(
        {"Portfolio": own_contribution.sum() - contribution.sum()}))
    for column in shown_dimensions(universe):
        key = "maturity" if column == "bucket" else column
        deviation(key, active(bonds["target_weight"], weight, column))
        if column == "currency":
            deviation("currency_duration", active(contribution, own_contribution, column))
    return found


def _sheet(workbook: bytes, name: str) -> pd.DataFrame:
    try:
        table = read_table(workbook, "portfolio.xlsx", name)
    except DataError:  # no rows: nothing has to be traded
        table = pd.DataFrame(columns=["Bond ID", "Trade nominal", "Trade %"], dtype=object)
    table.index = pd.Index(to_text(table["Bond ID"]))
    return table


def _current(inputs: Inputs, universe: Universe,
             settings: Settings) -> tuple[pd.Series, pd.Series, float | None]:
    """What is held now, from the rows of the file: amounts and weights by bond ID, and the value
    of the portfolio with the cash to invest or pay out."""
    table, columns, current = inputs.current, inputs.current_columns, universe.current
    amounts = to_number(table[columns[current.source]], whole=True)
    ids = clean_id(to_text(table[columns["id"]]))
    amounts = amounts[ids.isin(set(universe.bonds["id"]))].groupby(ids).sum()
    amounts = amounts[amounts > 0]
    if current.source == "weight":
        return amounts, amounts * current.factor, None
    worth = amounts * _prices(inputs, universe, amounts.index) \
        if current.source == "nominal" else amounts
    value = float(worth.sum()) + settings.cash_flow
    return amounts, worth * 100 / value, value


def _prices(inputs: Inputs, universe: Universe, ids: pd.Index) -> pd.Series:
    """Base currency per unit of nominal: from the new files, else from the current portfolio."""
    price = _lookup(inputs, "price", ids) / universe.price_per
    table, columns = inputs.current, inputs.current_columns
    if table is None or not price.isna().any():
        return price
    keys = clean_id(to_text(table[columns["id"]]))

    def own(key: str) -> pd.Series:
        if not columns.get(key):
            return pd.Series(index=ids, dtype=float)
        groups = to_number(table[columns[key]], whole=key != "price").groupby(keys)
        numbers = groups.first() if key == "price" else groups.agg(lambda v: v.sum(skipna=False))
        return numbers.where(numbers > 0).reindex(ids)

    return price.fillna(own("value") / own("nominal")).fillna(
        own("price") / universe.current.price_per)


def _outside_index(inputs: Inputs, universe: Universe, ids: pd.Index) -> pd.Series:
    index, columns = inputs.index.drop(universe.skipped), inputs.index_columns
    weight = to_weight(index[columns["weight"]]).groupby(
        clean_id(to_text(index[columns["id"]]))).sum()
    return pd.Series(~ids.isin(weight.index[weight > 0]), index=ids)


def _lookup(inputs: Inputs, key: str, ids: pd.Index) -> pd.Series:
    """A value per bond ID. Tickers come from the index file first, prices and amounts from the
    buyable list first."""
    index, buyable, current = (
        (inputs.index, inputs.index_columns), (inputs.buyable, inputs.buyable_columns),
        (inputs.current, inputs.current_columns))
    files = {"ticker": [index, current, buyable], "price": [buyable, index]}.get(  # see _prices
        key, [buyable, index, current])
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
