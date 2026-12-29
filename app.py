"""The app. Start it with:  streamlit run app.py"""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import replace
from datetime import date

import pandas as pd
import streamlit as st

from fi_optimizer import charts, report
from fi_optimizer.data import (
    AMOUNTS, BUYABLE_FIELDS, CURRENT_FIELDS, INDEX_FIELDS, WEIGHTS_PART, WEIGHTS_VALUES, DataError,
    Inputs, Universe, WeightsUnclear, guess_columns, portfolio_sheet, prepare, read_table,
    sheet_names, to_text)
from fi_optimizer.demo import demo_files, demo_portfolio
from fi_optimizer.run import Portfolio, build, rebalance
from fi_optimizer.settings import LIMITS, Settings, parse_edges

FILE_TYPES = ["xlsx", "xlsm", "xls", "xlsb", "csv"]
EXCEL = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"


def plain(text) -> str:
    """Text from the files, so that Streamlit does not read '$' or '*' as formatting."""
    return re.sub(r"([\\`*_~$\[\]<>#:|])", r"\\\1", str(text))


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

def optional_number(label: str, value, on: bool = True, help: str | None = None, **options):
    """A checkbox with a number next to it. None if the box is not ticked."""
    left, right = st.columns([1, 7], vertical_alignment="bottom")
    use = left.checkbox(f"Use: {label}", value=on, label_visibility="collapsed")
    number = right.number_input(label, value=value, disabled=not use, help=help, **options)
    return number if use else None


def ask_settings() -> Settings:
    default = Settings()
    with st.sidebar:
        st.header("Limits")
        st.caption("All limits are hard. Untick a limit to switch it off.")
        values = {
            limit.key: optional_number(
                f"{limit.label} ({limit.unit})", getattr(default, limit.key), help=limit.help,
                min_value=0.0, step=limit.step, format="%.3f")
            for limit in LIMITS}

        st.header("Portfolio")
        values["max_bonds"] = optional_number(
            "Maximum number of bonds", default.max_bonds, min_value=1, step=100,
            help="Never exceeded.")
        million = st.number_input(
            "Portfolio value (million, base currency)", value=None, min_value=0.001, step=50.0,
            placeholder="empty: weights only",
            help="Only for a new portfolio. With a value, the result has nominals instead of "
                 "weights only. The files then need the dirty price in base currency, the "
                 "minimum amount and the minimum increment of each bond.")
        values["portfolio_value"] = million * 1e6 if million else None
        values["min_weight"] = st.number_input(
            "Smallest position or trade (%)", value=default.min_weight, min_value=0.0,
            max_value=5.0, step=0.01, format="%.3f",
            help="When rebalancing, no trade is smaller than this, except the sale of a complete "
                 "position. Positions that are held already may be smaller.")
        values["max_bond_weight"] = optional_number(
            "Largest position (%)", 0.5, on=False, min_value=0.01, step=0.05, format="%.3f")

        st.header("Rebalancing")
        flow = st.number_input(
            "Cash to invest (+) or pay out (-) (million)", value=0.0, step=1.0, format="%.3f",
            help="In base currency. The trades then also invest this amount, or raise it by "
                 "selling bonds.")
        values["cash_flow"] = flow * 1e6
        values["turnover"] = optional_number(
            "Maximum turnover (%)", 5.0, on=False, min_value=0.0, step=0.5, format="%.2f",
            help="Purchases plus sales, divided by two, in percent of the portfolio value. Without "
                 "a maximum, only as much is traded as the limits and a close match need.")

        with st.expander("Buckets and data"):
            edges = st.text_input(
                "Maturity bucket limits (years)",
                ", ".join(f"{e:g}" for e in default.bucket_edges),
                help="1, 3, 5 gives the buckets below 1, 1-3, 3-5 and above 5 years.")
            values["as_of"] = st.date_input(
                "Date for years to maturity", date.today(),
                help="Use the date of the index file if it is older.")
            values["merge_tickers"] = st.checkbox(
                "Combine tickers of the same issuer", True,
                help="BAC US, BAC LN and BAC_EUR count as one issuer. The issuer limit then "
                     "holds for each ticker and for the issuer as a whole.")
            values["allow_off_index"] = st.checkbox(
                "Allow buyable bonds that are not in the index", False)
            price_per = st.selectbox(
                "Price is quoted per", ["find out", "100 nominal", "1 nominal"])
            values["price_per"] = {"100 nominal": 100.0, "1 nominal": 1.0}.get(price_per)
        try:
            return Settings(bucket_edges=parse_edges(edges), **values)
        except ValueError as error:
            st.error(plain(error))
            st.stop()


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

@st.cache_data(show_spinner="Creating the example files")
def example_files(day: date) -> tuple[bytes, ...]:
    tables = demo_files(as_of=day)
    out = []
    for table in (*tables, demo_portfolio(*tables, as_of=day)):
        buffer = io.BytesIO()
        table.to_excel(buffer, index=False, engine="xlsxwriter")
        out.append(buffer.getvalue())
    return tuple(out)


@st.cache_data(show_spinner="Reading the file", max_entries=8)
def load(content: bytes, name: str, sheet: str | None) -> pd.DataFrame:
    return read_table(content, name, sheet)


@st.cache_data(show_spinner=False, max_entries=8)
def sheets(content: bytes, name: str) -> list[str]:
    return sheet_names(content, name)


@st.cache_data(show_spinner="Preparing the data", max_entries=4)
def load_universe(_inputs: Inputs, _settings: Settings, key: str) -> Universe:
    return prepare(_inputs, _settings)


def ask_file(title: str, content: bytes | None, name: str, key: str):
    """The table of one file, a description of it, and a key that changes with it."""
    if content is None:
        return None, "", ""
    sheet = None
    names = sheets(content, name)
    if len(names) > 1:
        first = portfolio_sheet(names) if key == "current" else None
        sheet = st.selectbox(f"Sheet of the {title}", names, key=f"{key}-sheet",
                             index=names.index(first) if first else 0)
    mark = hashlib.sha256(content).hexdigest()[:12] + str(sheet)
    return load(content, name, sheet), f"{name}{f', sheet {sheet}' if sheet else ''}", mark


def ask_columns(table: pd.DataFrame, fields, required: set[str], key: str):
    """Which column holds what. Suggested from the headers, changeable by hand."""
    guess, chosen = guess_columns(table.columns, fields), {}
    options = [None, *table.columns]
    for i, field in enumerate(fields):
        if i % 4 == 0:
            cells = st.columns(4)
        with cells[i % 4]:
            chosen[field.key] = st.selectbox(
                f"{field.label}{' (required)' if field.key in required else ''}", options,
                index=options.index(guess[field.key]), key=f"{key}-{field.key}",
                format_func=lambda c: "not in the file" if c is None else str(c))
            if chosen[field.key] is not None:
                sample = [t for t in to_text(table[chosen[field.key]].head(200)) if t][:3]
                st.caption("e.g. " + plain(", ".join(t[:24] for t in sample))
                           if sample else "empty")
    return chosen


def used_columns(fields, chosen: dict) -> str:
    return " · ".join(f"{f.label}: **{plain(chosen[f.key])}**" for f in fields if chosen[f.key])


FILES = (  # key, name, what the user is asked for, explanation, columns
    ("index", "Index file", "Index file: all bonds of the index with their weights",
     "One row per bond: ID, ticker, index weight, duration, maturity, currency, rating, sector and "
     "seniority.", INDEX_FIELDS),
    ("buyable", "Buyable list", "Buyable list (optional): the bonds that can be bought",
     "One row per bond with the same kind of ID as in the index file. For nominals also the dirty "
     "price in base currency, minimum amount and minimum increment. Without this file every index "
     "bond can be bought, unless the index file has a yes/no column for it.", BUYABLE_FIELDS),
    ("current", "Current portfolio", "Current portfolio (only to rebalance): the bonds held now",
     "One row per bond: ID and nominal, or ID and weight. The Excel file from this app can be used "
     "as it is. For bonds without a price in the other files also the dirty price or the market "
     "value in base currency.", CURRENT_FIELDS),
)


def ask_inputs() -> tuple[Inputs, dict[str, str], dict[str, str]]:
    """The tables, a description of the files, and per file a key that changes with it."""
    st.subheader("1. Files")
    example = st.toggle("Use example data", help="An invented index with 18,000 bonds.")
    tables, texts, marks = {}, {}, {}
    contents = example_files(date.today()) if example else (None,) * len(FILES)
    for cell, content, (key, title, question, explanation, _) in zip(
            st.columns(len(FILES)), contents, FILES):
        with cell:
            if example:
                name = f"example_{title.lower().replace(' file', '').replace(' ', '_')}.xlsx"
                st.download_button(f"Download the example {title.lower()}", content, name, EXCEL)
            else:
                upload = st.file_uploader(question, FILE_TYPES, help=explanation)
                content, name = (upload.getvalue(), upload.name) if upload else (None, "")
            try:
                tables[key], texts[title], marks[key] = ask_file(title.lower(), content, name, key)
            except DataError as error:
                st.error(plain(error))
                st.stop()
    if tables["index"] is None:
        st.info("Select the index file to start, or switch on the example data.")
        st.stop()

    st.subheader("2. Data check")
    given = [(key, title, fields) for key, title, _, _, fields in FILES if tables[key] is not None]
    guesses = {key: guess_columns(tables[key].columns, fields) for key, _, fields in given}
    required = {key: {f.key for f in fields if f.required and (key == "index" or f.key == "id")}
                for key, _, fields in given}
    incomplete = any(guesses[key][f] is None for key in guesses for f in required[key]) or (
        "current" in guesses and not any(guesses["current"][f.key] for f in AMOUNTS))
    columns = {key: {} for key in tables}
    with st.expander("Change the columns", expanded=incomplete):
        for key, title, fields in given:
            st.markdown(f"**{title}**")
            columns[key] = ask_columns(tables[key], fields, required[key], f"{key}{marks[key]}")
    for key, title, fields in given:
        st.caption(f"{title}: {used_columns(fields, columns[key])}")

    inputs = Inputs(tables["index"], columns["index"], tables["buyable"], columns["buyable"],
                    current=tables["current"], current_columns=columns["current"])
    return (inputs, {title: text or "none" for title, text in texts.items()},
            {key: repr((marks[key], columns[key])) for key in tables})


def ask_weights(problem: WeightsUnclear) -> str:
    """The weights do not add up to 100%: let the user say why."""
    st.warning(plain(problem))
    meaning = st.radio(
        "What does the index file contain?", [WEIGHTS_PART, WEIGHTS_VALUES], index=None,
        key=f"weights-{problem.total!r}", format_func={  # another file, another total: ask again
            WEIGHTS_PART: "Only a part of the index. The weights are the true index weights.",
            WEIGHTS_VALUES: "The complete index. The column holds market values, not weights.",
        }.get)
    if meaning is None:
        st.stop()
    return meaning


def show_data(universe: Universe, inputs: Inputs) -> None:
    bonds, buy = universe.bonds, universe.bonds[universe.bonds["can_buy"]]
    listed = bonds[bonds["index_weight"] > 0]
    cells = st.columns(6)
    cells[0].metric("Index bonds", f"{len(listed):,}")
    cells[1].metric("Index issuers", f"{listed.loc[listed['issuer'] != '', 'issuer'].nunique():,}")
    cells[2].metric("Sum of index weights", f"{universe.total:.2f}%")
    cells[3].metric("Buyable bonds", f"{len(buy):,}")
    cells[4].metric("Buyable issuers", f"{buy['issuer'].nunique():,}")
    cells[5].metric("Index weight buyable", f"{buy['index_weight'].sum():.1f}%")
    if universe.current is not None:
        held, value = bonds[bonds["current"] > 0], universe.current.value
        cells = st.columns(6)
        cells[0].metric("Bonds held", f"{len(held):,}")
        cells[1].metric("Issuers held", f"{held['issuer'].nunique():,}")
        cells[2].metric("Value (million)", f"{value / 1e6:,.2f}" if value else "unknown",
                        help="Portfolio value in base currency at the prices of the files, "
                             "including the cash to invest or without the cash to pay out.")
        cells[3].metric("Held, buyable", f"{held['can_buy'].sum():,}")
        cells[4].metric("Held, not in the index", f"{(held['index_weight'] == 0).sum():,}")
        sold = held.loc[held["must_sell"] != "", "current"].sum()
        cells[5].metric("Has to be sold", f"{sold:.2f}%")
    warnings = [n.text for n in universe.notices if n.warning]
    if warnings:
        st.warning("\n".join(f"- {plain(text)}" for text in warnings))
    for notice in universe.notices:
        if not notice.warning:
            st.caption(plain(notice.text))
    with st.expander("Index weight per issuer, as read from the file"):
        st.caption("The issuer limit is measured against these weights. They include all "
                   "currencies and the bonds that cannot be bought.")
        groups = listed[listed["issuer"] != ""].groupby("issuer")
        table = pd.DataFrame({
            "Index %": groups["index_weight"].sum(), "Bonds": groups.size(),
            "Currencies": groups["currency"].agg(lambda c: ", ".join(sorted(set(c)))),
            "Tickers": groups["ticker"].agg(lambda c: ", ".join(sorted(set(c))))})
        show_table(table.sort_values("Index %", ascending=False).rename_axis("Issuer")
                   .reset_index(), height=320)


# --------------------------------------------------------------------------
# Result
# --------------------------------------------------------------------------

def show_table(table: pd.DataFrame, **options) -> None:
    def digits(n: int):
        return lambda v: "" if pd.isna(v) else f"{round(v, n) + 0.0:,.{n}f}"  # no "-0.0000"

    formats = {}
    for name in table.columns:
        if name in ("Nominal", "Market value", "Trade value", "Minimum amount", "Increment",
                    "Bonds") or name.endswith(" nominal"):
            formats[name] = digits(0)
        elif name == "Duration":
            formats[name] = digits(3)
        elif "%" in name or name == "Dirty price" or name.endswith(" duration"):
            formats[name] = digits(4)
    columns = {"Reason": st.column_config.Column(width=125)} if "Reason" in table else {}
    if pd.api.types.is_datetime64_any_dtype(table.get("Maturity")):
        columns["Maturity"] = st.column_config.DateColumn(format="YYYY-MM-DD")
    st.dataframe(table.style.format(formats), hide_index=True, width="stretch",
                 column_config=columns, **options)


def show_checks(checks: pd.DataFrame) -> None:
    """The limits with their units, and the status first."""
    symbol = {"Met": "✓ Met", "Not met": "✗ Not met", "Off": "– Off"}
    rows = []
    for check in checks.to_dict("records"):
        name, unit, allowed = check["Limit"], check["Unit"], check["Allowed"]
        end = {"%": "%", "years": " years"}.get(unit, "")
        deviation = name != "Issuer overweight" and name.endswith(
            ("weight", "Duration", "duration"))

        def text(value) -> str:
            if pd.isna(value):
                return ""
            value = round(value, 4) + 0.0  # no "-0.0000"
            return f"{value:{'+' if deviation else ''}.4f}{end}" if unit else f"{value:,.0f}"

        sign = "at least " if name.startswith("Smallest") else "±" if deviation else "at most "
        row = {"Status": symbol[check["Status"]], "Limit": name,
               "Allowed": allowed if allowed == "off" else f"{sign}{allowed:,g}{end}"}
        if "Before the trades" in check:
            row["Before the trades"] = text(check["Before the trades"])
        rows.append(row | {"Largest found": text(check["Largest deviation"]),
                           "Where": check["Where"]})
    table = pd.DataFrame(rows)
    if "Before the trades" in table:
        table = table.rename(columns={"Largest found": "After the trades"})
    st.dataframe(table, hide_index=True, width="stretch", height=35 * len(table) + 38)


def show_dimension(portfolio: Portfolio, column: str, title: str, colors: dict) -> None:
    settings, own = portfolio.settings, report.own_name(portfolio.result)
    table = report.breakdown(portfolio.universe, portfolio.result, column)
    limit = getattr(settings, "maturity" if column == "bucket" else column)
    charted = [("%", f"Weight per {title.lower()}", "Active weight against the limit", limit)]
    if column == "currency":
        charted.append(("duration", "Duration contribution per currency",
                        "Active duration against the limit", settings.currency_duration))
    for kind, first, second, most in charted:
        unit = "%" if kind == "%" else "years"
        before = f"Current {kind}" if f"Current {kind}" in table else None
        left, right = st.columns(2)
        left.markdown(f"**{first}**")
        left.altair_chart(charts.compare(
            table, f"{own} {kind}", f"Index {kind}", unit, colors, before), width="stretch")
        right.markdown(f"**{second}**")
        right.altair_chart(charts.active(
            table, own, f"Active {kind}", most, unit, colors,
            table[before] - table[f"Index {kind}"] if before else None), width="stretch")
    show_table(table)


def show_issuers(portfolio: Portfolio, figures: dict, colors: dict) -> None:
    table = report.issuer_table(portfolio.universe, portfolio.result)
    limit = portfolio.settings.issuer
    st.markdown("**How far issuers are from their index weight**")
    st.altair_chart(charts.issuer_histogram(
        table, report.own_name(portfolio.result), limit, colors), width="stretch")
    missing = figures["Index weight of issuers that cannot be bought (%)"]
    count = figures["Issuers that can be bought"]
    if missing > 1:
        st.caption(
            f"{missing:.1f}% of the index is in issuers without a buyable bond. This weight has to "
            f"go to the {count:,} buyable issuers, which is {missing / count:.3f}% each on average.")
    show_table(table, height=480)


def show(portfolio: Portfolio) -> None:
    result, universe, settings = portfolio.result, portfolio.universe, portfolio.settings
    failed, rebalanced = portfolio.failed, result.trades is not None
    if failed.empty:
        st.success("All limits are met" + (
            "." if not rebalanced else " after the trades." if len(result.trades) else
            ", and no trade is necessary."), icon="✅")
    else:
        names = ", ".join(failed["Limit"].str.lower())
        st.error(f"Not all limits can be met. This is the closest portfolio found; it misses: "
                 f"{names}.", icon="❌")
    for text in result.reasons:
        st.markdown(f"- {plain(text)}")

    figures = report.key_figures(universe, result, settings)
    cells = iter(st.columns(6 if rebalanced else 5))
    if rebalanced:
        buys = int((result.trades["trade"] > 0).sum())
        next(cells).metric(f"Trades ({buys:,} buy, {len(result.trades) - buys:,} sell)",
                           f"{len(result.trades):,}")
        next(cells).metric("Turnover", f"{result.turnover:.2f}%",
                           help="Purchases plus sales, divided by two.")
        next(cells).metric(f"Bonds (before {figures['Bonds before the trades']:,})",
                           f"{figures['Bonds']:,}")
    else:
        next(cells).metric("Bonds", f"{figures['Bonds']:,}")
        next(cells).metric(f"Issuers (of {figures['Issuers that can be bought']:,} buyable)",
                           f"{figures['Issuers']:,}")
    next(cells).metric(f"Duration (index {figures['Index duration']:.3f})",
                       f"{figures['Portfolio duration']:.3f}")
    next(cells).metric("Largest issuer overweight", f"{portfolio.largest_overweight:.3f}%")
    next(cells).metric("Cash", f"{figures['Cash (%)']:.4f}%")

    st.markdown("**Limits, checked again from the Excel file and the input files**")
    show_checks(portfolio.checks)
    if rebalanced and settings.cash_flow and universe.current.value:
        st.caption(f"Before the trades: the bonds held now, as shares of the portfolio value "
                   f"{'with the cash to invest' if settings.cash_flow > 0 else 'after the pay-out'}"
                   f" ({universe.current.value:,.0f}).")
    st.download_button("Download as Excel", portfolio.excel,
                       "rebalancing.xlsx" if rebalanced else "portfolio.xlsx", EXCEL,
                       type="primary")

    theme = getattr(st.context, "theme", None)
    colors = charts.COLORS["dark" if getattr(theme, "type", None) == "dark" else "light"]
    dimensions = report.shown_dimensions(universe)
    bonds = ["Trades", "Target portfolio"] if rebalanced else ["Holdings"]
    tabs = iter(st.tabs([*bonds, "Issuers", *dimensions.values()]))
    if rebalanced:
        with next(tabs):
            st.caption("Current + trade = target. Purchases are positive, sales are negative.")
            show_table(report.trades_table(universe, result), height=560)
    with next(tabs):
        show_table(report.holdings_table(universe, result), height=560)
    with next(tabs):
        show_issuers(portfolio, figures, colors)
    for tab, (column, title) in zip(tabs, dimensions.items()):
        with tab:
            show_dimension(portfolio, column, title, colors)


def main() -> None:
    st.set_page_config(page_title="Index tracker", layout="wide")
    st.title("Corporate bond index tracker")
    settings = ask_settings()
    inputs, files, marks = ask_inputs()
    try:
        try:
            universe = load_universe(inputs, settings, f"{marks}{settings}")
        except WeightsUnclear as problem:
            inputs.weights_are = ask_weights(problem)
            marks["index"] += inputs.weights_are
            universe = load_universe(inputs, settings, f"{marks}{settings}")
    except DataError as error:
        st.error(plain(error))
        st.stop()
    show_data(universe, inputs)

    st.subheader("3. Portfolio")
    current = universe.current
    left, right = st.columns(2)
    with left.container(border=True):
        st.markdown("**New portfolio** from the buyable bonds")
        if universe.has_lots and settings.portfolio_value:
            st.caption(f"Output: nominals for a portfolio of {settings.portfolio_value:,.0f}.")
        elif universe.has_lots:
            st.caption("Output: weights. For nominals, enter the portfolio value on the left.")
        elif settings.portfolio_value:
            st.warning(f"Output: weights only, because the files have no {universe.lots_missing}.")
        else:
            st.caption("Output: weights.")
        new = st.button("Build portfolio", type="secondary" if current else "primary")
    with right.container(border=True):
        st.markdown("**Rebalance** the current portfolio to the new index")
        if current is None:
            st.caption("Select the file with the current portfolio above.")
        elif current.nominal:
            st.caption(f"Output: trades in nominals. Portfolio value {current.value:,.0f}.")
        else:
            st.caption(f"Output: trades in weights, because there are {current.why_weights}.")
        trade = st.button("Rebalance", type="primary" if current else "secondary",
                          disabled=current is None)

    # What each of the two results depends on
    of_new = repr((marks["index"], marks["buyable"], replace(
        settings, cash_flow=0.0, turnover=None)))
    of_trades = repr((marks, replace(settings, portfolio_value=None)))
    if new or trade:
        bar = st.progress(0.0, "Starting")
        run, made_from = (rebalance, of_trades) if trade else (build, of_new)
        if new:
            files = {title: name for title, name in files.items() if title != "Current portfolio"}
        try:
            st.session_state["portfolio"] = run(
                inputs, settings, files, lambda share, text: bar.progress(share, text), universe)
            st.session_state["made_from"] = made_from
        except (DataError, RuntimeError) as error:
            st.session_state.pop("portfolio", None)
            st.error(plain(error))
        bar.empty()
    portfolio = st.session_state.get("portfolio")
    if portfolio is not None:
        if st.session_state["made_from"] not in (of_new, of_trades):
            st.warning("Settings or files have changed since this portfolio was built. "
                       "Build it again to apply them." if portfolio.result.trades is None else
                       "Settings or files have changed since these trades were calculated. "
                       "Rebalance again to apply them.")
        show(portfolio)


main()
