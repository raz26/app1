"""The app. Start it with:  streamlit run app.py"""

from __future__ import annotations

import hashlib
import io
import re
from datetime import date

import pandas as pd
import streamlit as st

from fi_optimizer import charts, report
from fi_optimizer.data import (
    BUYABLE_FIELDS, INDEX_FIELDS, WEIGHTS_PART, WEIGHTS_VALUES, DataError, Inputs, Universe,
    WeightsUnclear, guess_columns, prepare, read_table, sheet_names, to_text)
from fi_optimizer.demo import demo_files
from fi_optimizer.run import Portfolio, build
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
            help="With a value, the result has nominals instead of weights only. The files "
                 "then need the dirty price in base currency, the minimum amount and the "
                 "minimum increment of each bond.")
        values["portfolio_value"] = million * 1e6 if million else None
        values["min_weight"] = st.number_input(
            "Smallest position (%)", value=default.min_weight, min_value=0.0, max_value=5.0,
            step=0.01, format="%.3f")
        values["max_bond_weight"] = optional_number(
            "Largest position (%)", 0.5, on=False, min_value=0.01, step=0.05, format="%.3f")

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
def example_files(day: date) -> tuple[bytes, bytes]:
    out = []
    for table in demo_files(as_of=day):
        buffer = io.BytesIO()
        table.to_excel(buffer, index=False, engine="xlsxwriter")
        out.append(buffer.getvalue())
    return out[0], out[1]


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
        sheet = st.selectbox(f"Sheet of the {title}", names, key=f"{key}-sheet")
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


def ask_inputs() -> tuple[Inputs, dict[str, str], str]:
    st.subheader("1. Files")
    example = st.toggle("Use example data", help="An invented index with 18,000 bonds.")
    left, right = st.columns(2)
    if example:
        index_file, buyable_file = example_files(date.today())
        index_name, buyable_name = "example_index.xlsx", "example_buyable.xlsx"
        left.download_button("Download the example index", index_file, index_name, EXCEL)
        right.download_button("Download the example buyable list", buyable_file, buyable_name, EXCEL)
    else:
        upload = left.file_uploader(
            "Index file: all bonds of the index with their weights", FILE_TYPES,
            help="One row per bond: ID, ticker, index weight, duration, maturity, currency, "
                 "rating, sector and seniority.")
        listed = right.file_uploader(
            "Buyable list (optional): the bonds that can be bought", FILE_TYPES,
            help="One row per bond with the same kind of ID as in the index file. For nominals "
                 "also the dirty price in base currency, minimum amount and minimum increment. "
                 "Without this file every index bond can be bought, unless the index file has "
                 "a yes/no column for it.")
        index_file, index_name = (upload.getvalue(), upload.name) if upload else (None, "")
        buyable_file, buyable_name = (listed.getvalue(), listed.name) if listed else (None, "")
    try:
        with left:
            index, index_text, index_mark = ask_file("index file", index_file, index_name, "index")
        with right:
            buyable, buyable_text, buyable_mark = ask_file(
                "buyable list", buyable_file, buyable_name, "buyable")
    except DataError as error:
        st.error(plain(error))
        st.stop()
    if index is None:
        st.info("Select the index file to start, or switch on the example data.")
        st.stop()

    st.subheader("2. Data check")
    required = {f.key for f in INDEX_FIELDS if f.required}
    guess = guess_columns(index.columns, INDEX_FIELDS)
    incomplete = any(guess[key] is None for key in required) or (
        buyable is not None and guess_columns(buyable.columns, BUYABLE_FIELDS)["id"] is None)
    with st.expander("Change the columns", expanded=incomplete):
        st.markdown("**Index file**")
        index_columns = ask_columns(index, INDEX_FIELDS, required, f"i{index_mark}")
        buyable_columns = {}
        if buyable is not None:
            st.markdown("**Buyable list**")
            buyable_columns = ask_columns(buyable, BUYABLE_FIELDS, {"id"}, f"b{buyable_mark}")
    st.caption("Index file: " + used_columns(INDEX_FIELDS, index_columns))
    if buyable is not None:
        st.caption("Buyable list: " + used_columns(BUYABLE_FIELDS, buyable_columns))

    files = {"Index file": index_text, "Buyable list": buyable_text or "none"}
    key = repr((index_mark, buyable_mark, index_columns, buyable_columns))
    return Inputs(index, index_columns, buyable, buyable_columns), files, key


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
        if name in ("Nominal", "Market value", "Minimum amount", "Increment", "Bonds"):
            formats[name] = digits(0)
        elif name == "Duration":
            formats[name] = digits(3)
        elif "%" in name or name == "Dirty price" or name.endswith(" duration"):
            formats[name] = digits(4)
    st.dataframe(
        table.style.format(formats), hide_index=True, width="stretch",
        column_config={"Maturity": st.column_config.DateColumn(format="YYYY-MM-DD")}
        if pd.api.types.is_datetime64_any_dtype(table.get("Maturity")) else None, **options)


def show_checks(checks: pd.DataFrame) -> None:
    """The limits with their units, and the status first."""
    symbol = {"Met": "✓ Met", "Not met": "✗ Not met", "Off": "– Off"}
    rows = []
    for name, allowed, actual, unit, where, status in checks.itertuples(index=False):
        end = {"%": "%", "years": " years"}.get(unit, "")
        actual = round(actual, 4) + 0.0  # no "-0.0000"
        deviation = name != "Issuer overweight" and name.endswith(
            ("weight", "Duration", "duration"))
        sign = "at least " if name == "Smallest position" else "±" if deviation else "at most "
        rows.append({
            "Status": symbol[status], "Limit": name,
            "Allowed": allowed if allowed == "off" else f"{sign}{allowed:,g}{end}",
            "Largest found": (f"{actual:+.4f}{end}" if deviation else f"{actual:.4f}{end}")
            if unit else f"{actual:,.0f}",
            "Where": where})
    table = pd.DataFrame(rows)
    st.dataframe(table, hide_index=True, width="stretch", height=35 * len(table) + 38)


def show_dimension(portfolio: Portfolio, column: str, title: str, colors: dict) -> None:
    settings = portfolio.settings
    table = report.breakdown(portfolio.universe, portfolio.result, column)
    limit = getattr(settings, "maturity" if column == "bucket" else column)
    left, right = st.columns(2)
    left.markdown(f"**Weight per {title.lower()}**")
    left.altair_chart(
        charts.compare(table, "Portfolio %", "Index %", "%", colors), width="stretch")
    right.markdown("**Active weight against the limit**")
    right.altair_chart(charts.active(table, "Active %", limit, "%", colors), width="stretch")
    if column == "currency":
        left, right = st.columns(2)
        left.markdown("**Duration contribution per currency**")
        left.altair_chart(charts.compare(
            table, "Portfolio duration", "Index duration", "years", colors), width="stretch")
        right.markdown("**Active duration against the limit**")
        right.altair_chart(charts.active(
            table, "Active duration", settings.currency_duration, "years", colors),
            width="stretch")
    show_table(table)


def show_issuers(portfolio: Portfolio, figures: dict, colors: dict) -> None:
    table = report.issuer_table(portfolio.universe, portfolio.result)
    limit = portfolio.settings.issuer
    st.markdown("**How far issuers are from their index weight**")
    st.altair_chart(charts.issuer_histogram(table, limit, colors), width="stretch")
    missing = figures["Index weight of issuers that cannot be bought (%)"]
    count = figures["Issuers that can be bought"]
    if missing > 1:
        st.caption(
            f"{missing:.1f}% of the index is in issuers without a buyable bond. This weight has to "
            f"go to the {count:,} buyable issuers, which is {missing / count:.3f}% each on average.")
    show_table(table, height=480)


def show(portfolio: Portfolio) -> None:
    result, universe, settings = portfolio.result, portfolio.universe, portfolio.settings
    failed = portfolio.failed
    if failed.empty:
        st.success("All limits are met.", icon="✅")
    else:
        names = ", ".join(failed["Limit"].str.lower())
        st.error(f"Not all limits can be met. This is the closest portfolio found; it misses: "
                 f"{names}.", icon="❌")
    for text in result.reasons:
        st.markdown(f"- {plain(text)}")

    figures = report.key_figures(universe, result, settings)
    cells = st.columns(5)
    cells[0].metric("Bonds", f"{figures['Bonds']:,}")
    cells[1].metric(f"Issuers (of {figures['Issuers that can be bought']:,} buyable)",
                    f"{figures['Issuers']:,}")
    cells[2].metric(f"Duration (index {figures['Index duration']:.3f})",
                    f"{figures['Portfolio duration']:.3f}")
    cells[3].metric("Largest issuer overweight", f"{portfolio.largest_overweight:.3f}%")
    cells[4].metric("Cash", f"{figures['Cash (%)']:.4f}%")

    st.markdown("**Limits, checked again from the Excel file and the input files**")
    show_checks(portfolio.checks)
    st.download_button("Download as Excel", portfolio.excel, "portfolio.xlsx", EXCEL,
                       type="primary")

    theme = getattr(st.context, "theme", None)
    colors = charts.COLORS["dark" if getattr(theme, "type", None) == "dark" else "light"]
    dimensions = report.shown_dimensions(universe)
    tabs = st.tabs(["Holdings", "Issuers", *dimensions.values()])
    with tabs[0]:
        show_table(report.holdings_table(universe, result), height=560)
    with tabs[1]:
        show_issuers(portfolio, figures, colors)
    for tab, (column, title) in zip(tabs[2:], dimensions.items()):
        with tab:
            show_dimension(portfolio, column, title, colors)


def main() -> None:
    st.set_page_config(page_title="Index tracker", layout="wide")
    st.title("Corporate bond index tracker")
    settings = ask_settings()
    inputs, files, key = ask_inputs()
    key = f"{key}{settings}"
    try:
        try:
            universe = load_universe(inputs, settings, key)
        except WeightsUnclear as problem:
            inputs.weights_are = ask_weights(problem)
            key += inputs.weights_are
            universe = load_universe(inputs, settings, key)
    except DataError as error:
        st.error(plain(error))
        st.stop()
    show_data(universe, inputs)

    st.subheader("3. Portfolio")
    if universe.has_lots and settings.portfolio_value:
        st.caption(f"Output: nominals for a portfolio of {settings.portfolio_value:,.0f}.")
    elif universe.has_lots:
        st.caption("Output: weights. For nominals, enter the portfolio value on the left.")
    elif settings.portfolio_value:
        st.warning(f"Output: weights only, because the files have no {universe.lots_missing}.")
    else:
        st.caption("Output: weights.")
    if st.button("Build portfolio", type="primary"):
        bar = st.progress(0.0, "Starting")
        try:
            st.session_state["portfolio"] = build(
                inputs, settings, files, lambda share, text: bar.progress(share, text), universe)
            st.session_state["built_from"] = key
        except (DataError, RuntimeError) as error:
            st.session_state.pop("portfolio", None)
            st.error(plain(error))
        bar.empty()
    portfolio = st.session_state.get("portfolio")
    if portfolio is not None:
        if st.session_state["built_from"] != key:
            st.warning("Settings or files have changed since this portfolio was built. "
                       "Build it again to apply them.")
        show(portfolio)


main()
