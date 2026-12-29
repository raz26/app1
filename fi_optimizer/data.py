"""Reads the input files and turns them into one clean table of bonds.

Three rules protect the limits:

* Index weights are used exactly as they are in the file. If they do not add up
  to 100% the user has to say why; they are never rescaled silently, because an
  issuer limit measured against rescaled weights is not the limit that was set.
* Nothing disappears silently. Whatever is ignored, merged or excluded from
  buying is counted and listed in ``Universe.notices``.
* A bond without a ticker is never bought, because its issuer limit cannot be
  checked.
"""

from __future__ import annotations

import csv
import io
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from .settings import MOST_CASH, Settings


class DataError(ValueError):
    """A problem in the files that the user has to fix. The text is shown as is."""


class WeightsUnclear(DataError):
    """The index weights do not add up to 100%, and nobody has said yet why."""

    def __init__(self, total: float) -> None:
        super().__init__(
            f"The index weights add up to {total:,.6g}, not to 100%. The issuer limit is measured "
            "against these weights, so please say what the file contains.")
        self.total = total


# --------------------------------------------------------------------------
# Columns
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Field:
    key: str
    label: str
    patterns: tuple[str, ...]  # tried in this order on the lower-case header
    avoid: str = "$^"
    required: bool = False


ID = Field("id", "Bond ID", (
    r"\bisin\b", r"\bcusip\b", r"^(bond|security|instrument|asset)? ?(id|identifier)$",
    r"\bsedol\b", r"\bfigi\b", r"\bid\b"), required=True)
CHARACTERISTICS = (
    Field("ticker", "Ticker (issuer)", (
        r"^ticker$", r"\bticker\b", r"^issuer$", r"\bissuer\b"), r"name|weight", True),
    Field("duration", "Duration", (
        r"\boad\b", r"(option|opt) adj\w* dur", r"\b(mod|eff)\w* dur", r"\bdur"),
        r"bucket|band|contrib|spread|times|weight", True),
    Field("maturity", "Maturity date or years", (
        r"^maturity( date)?$", r"\bmat\w* date\b", r"years to mat|time to mat",
        r"\bmat(urity)?\b"), r"yield|type|duration", True),
    Field("currency", "Currency", (
        r"^(currency|ccy|crncy|curr)( code)?$", r"\b(currency|ccy|crncy)\b"),
        r"price|base|amount|value|hedg"),
    Field("rating", "Rating", (
        r"(index|composite|average|median)\b.*\brating", r"^rating", r"\brating",
        r"\bquality\b"), r"outlook|date|watch"),
    Field("sector", "Sector (Level 3)", (
        r"(level|lvl|class) ?3\b|\bl3\b", r"^sector$", r"sector|industry"),
        r"(level|lvl|class) ?[124]\b|\bl[124]\b|code"),
    Field("seniority", "Seniority", (
        r"senior|subordin", r"payment rank|capital struct|\brank\b", r"debt type")),
    Field("name", "Bond name", (
        r"(security|bond) (name|des)", r"^(name|description|security)$",
        r"\b(name|description)\b"), r"sector"),
)
WEIGHT = Field("weight", "Index weight", (
    r"(index|bench\w*|bmk)\b.*(weight|wgt|\bwt\b)", r"weight|wgt|\bwt\b",
    r"(mv|market value) ?%|% ?(mv|market value)", r"market value|\bmv\b"),
    r"dur|contrib|issuer|sector|target|portfolio", True)
BUYABLE = Field("buyable", "Can be bought (yes/no)", (
    r"buyable|tradab|tradeab|eligib|investab|purchas|\bavailab",))
TRADING = (
    Field("price", "Dirty price in base currency", (
        r"dirty", r"(full|invoice) price", r"\bprice\b"), r"clean|date|amount"),
    Field("min_amount", "Minimum amount", (
        r"\bmin\w*\b.*(amount|piece|denom|trade|size|nominal|lot)", r"denomination",
        r"^min(imum)?$"), r"increment|rating|duration|maturity"),
    Field("increment", "Minimum increment", (
        r"increment", r"lot size|round lot|multiple")),
)

AMOUNTS = (  # what is held of a bond; one of the three is enough
    Field("nominal", "Nominal", (
        r"^target nominal$", r"^(nominal|notional|par|face|quantity|qty)( (value|amount))?$",
        r"nominal|notional|\bpar\b|\bface\b|quantity|\bqty\b|nennwert",
        r"^(position|holding|amount|unit)s?$"), r"\bmin|incr|price|weight|trade|%"),
    Field("value", "Market value in base currency", (
        r"market value|\bmv\b|marktwert", r"^value\b|\bvalue$"),
        r"%|nominal|\bpar\b|face|local|date|trade|clean|\bmin"),
    Field("weight", "Weight", (
        r"^target %$", r"^weight ?%?$", r"weight|wgt|\bwt\b",
        r"(mv|market value) ?%|% ?(mv|market value)"),
        r"index|bench|bmk|active|trade|dur|contrib|issuer|sector|over"),
)

INDEX_FIELDS = (ID, WEIGHT, *CHARACTERISTICS, BUYABLE, *TRADING)
BUYABLE_FIELDS = (ID, BUYABLE, *TRADING, *CHARACTERISTICS)
CURRENT_FIELDS = (ID, *AMOUNTS, *TRADING, *CHARACTERISTICS)
CATEGORIES = ("currency", "rating", "sector", "seniority")
DETAILS = ["id", "name", "ticker", "duration", "maturity", "years", "bucket", *CATEGORIES]


def guess_columns(columns, fields) -> dict[str, str | None]:
    """Suggest a column for every field from the headers."""
    plain = {c: re.sub(r"[^a-z0-9%]+", " ", str(c).lower()).strip() for c in columns}
    found: dict[str, str | None] = {}
    for f in fields:
        found[f.key] = next(
            (c for pattern in f.patterns for c, text in plain.items()
             if c not in found.values()
             and re.search(pattern, text) and not re.search(f.avoid, text)),
            None)
    return found


# --------------------------------------------------------------------------
# Files
# --------------------------------------------------------------------------

def sheet_names(content: bytes, name: str) -> list[str]:
    """Sheets of a workbook that contain something. Empty for text files."""
    if _is_text(name):
        return []
    with _workbook(content, name) as book:
        return [s for s in book.names if book.rows(s, 1)]


def read_table(content: bytes, name: str, sheet: str | None = None) -> pd.DataFrame:
    """Read one table. Title lines above the header row are skipped."""
    if _is_text(name):
        rows = _text_rows(content)
    else:
        with _workbook(content, name) as book:
            filled = (s for s in book.names if book.rows(s, 1))
            rows = book.rows(sheet or next(filled, book.names[0]))
    rows = [["" if v is None else v for v in row] for row in rows]
    if not any(any(v != "" for v in row) for row in rows):
        raise DataError(f"{name} is empty.")

    head = _header_row(rows)
    width = max(len(row) for row in rows[head:])
    columns: list[str] = []
    for i in range(width):
        text = to_text_cell(rows[head][i]) if i < len(rows[head]) else ""
        text = text or f"Column {i + 1}"
        columns.append(text if text not in columns else f"{text} ({i + 1})")
    body = [list(row) + [""] * (width - len(row)) for row in rows[head + 1:]]
    body = [row for row in body if any(v != "" for v in row)]
    if not body:
        raise DataError(f"{name} has a header row but no data below it.")
    return pd.DataFrame(body, columns=columns, dtype=object)


def _is_text(name: str) -> bool:
    return name.lower().endswith((".csv", ".txt", ".tsv"))


class _workbook:
    """The same small interface on top of either Excel reader."""

    def __init__(self, content: bytes, name: str) -> None:
        self.content, self.name = content, name

    def __enter__(self):
        try:
            try:
                from python_calamine import CalamineWorkbook
                self._book = CalamineWorkbook.from_filelike(io.BytesIO(self.content))
                self.names = list(self._book.sheet_names)
                self._read = lambda s, n: self._book.get_sheet_by_name(s).to_python(
                    **({"nrows": n} if n else {}))
            except ImportError:  # slower, .xlsx and .xlsm only
                from openpyxl import load_workbook
                self._book = load_workbook(
                    io.BytesIO(self.content), read_only=True, data_only=True)
                self.names = [ws.title for ws in self._book.worksheets]
                self._read = self._openpyxl_rows
        except Exception as error:
            raise DataError(
                f"{self.name} could not be opened as an Excel file ({error}). "
                "Save it as .xlsx without a password and try again.") from error
        return self

    def __exit__(self, *_):
        self._book.close()

    def rows(self, sheet: str, limit: int | None = None) -> list[list]:
        return self._read(sheet, limit)

    def _openpyxl_rows(self, sheet: str, limit: int | None) -> list[list]:
        ws = self._book[sheet]
        ws.reset_dimensions()  # some exports store a wrong size
        return [list(r) for r in ws.iter_rows(values_only=True, max_row=limit)]


def _text_rows(content: bytes) -> list[list[str]]:
    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    top = text.splitlines()[:50]
    delimiter = max(";\t|,", key=lambda d: sum(line.count(d) for line in top))
    return list(csv.reader(io.StringIO(text), delimiter=delimiter))


def _header_row(rows: list[list]) -> int:
    """The first of the top rows that names the most known fields."""
    best, best_score = 0, 0
    for i, row in enumerate(rows[:30]):
        texts = [v for v in row if isinstance(v, str) and v.strip()]
        names = guess_columns(dict.fromkeys(texts), INDEX_FIELDS)
        score = sum(v is not None for v in names.values())
        if score > best_score:
            best, best_score = i, score
    if best_score == 0:
        best = next(i for i, row in enumerate(rows) if any(v != "" for v in row))
    return best


# --------------------------------------------------------------------------
# Cells
# --------------------------------------------------------------------------

_NO_VALUE = {"", "-", "--", "N/A", "N.A.", "#N/A", "NAN", "NAT", "NONE", "NULL"}


def to_text_cell(value) -> str:
    """Trimmed text; empty for blank cells and Excel errors."""
    if value is None or value is pd.NaT or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)):
        if value != value:
            return ""
        if float(value).is_integer():
            return str(int(value))
    text = " ".join(str(value).split())
    return "" if text.startswith("#") or text.upper() in _NO_VALUE else text


def to_text(values: pd.Series) -> pd.Series:
    return pd.Series([to_text_cell(v) for v in values], index=values.index, dtype=object)


def to_number(values: pd.Series, whole: bool = False) -> pd.Series:
    """Numbers from numeric cells or from text such as '1,234.5', '7,12' or '0.5%'.

    A single comma or point followed by three digits is ambiguous. ``whole`` says that
    it separates thousands (100,000), unless some number starts with a zero (0,125).
    """
    text = [re.sub(r"[\s'’%]", "", v) for v in values if isinstance(v, str)]
    commas = [t for t in text if "," in t]
    points = [t for t in text if "." in t]
    both = [t for t in commas if "." in t]
    whole = whole and not any(re.match(r"-?0[.,]", t) for t in text)
    if not commas:  # '7.25', but '100.000' in a column of amounts is one hundred thousand
        decimal_comma = whole and bool(points) and all(
            re.fullmatch(r"\d{1,3}(\.\d{3})+", t) for t in points)
    elif both:
        decimal_comma = both[0].rfind(",") > both[0].rfind(".")
    elif any(t.count(",") > 1 for t in commas):
        decimal_comma = False
    elif any(not re.search(r",\d{3}$", t) for t in commas):
        decimal_comma = True
    else:
        decimal_comma = not whole

    def parse(value) -> float:
        if isinstance(value, bool) or value is None:
            return np.nan
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        if not isinstance(value, str):
            return np.nan
        value = re.sub(r"[\s'’%]", "", value)
        value = (value.replace(".", "").replace(",", ".") if decimal_comma
                 else value.replace(",", ""))
        try:
            return float(value)
        except ValueError:
            return np.nan

    numbers = pd.Series([parse(v) for v in values], index=values.index, dtype=float)
    return numbers.where(np.isfinite(numbers))


def to_weight(values: pd.Series) -> pd.Series:
    """Index weights, or the market values that are sometimes given instead."""
    return to_number(values, whole=True)


def to_maturity(values: pd.Series, as_of: date) -> tuple[pd.Series, pd.Series]:
    """Maturity dates and years to maturity.

    Cells may hold dates, Excel day numbers, 20310315 or years. Blank cells and
    dates after 2200 (used for perpetuals) come back empty.
    """
    parts = [re.match(r"\s*(\d{1,2})([./-])(\d{1,2})[./-]\d{2}", v)
             for v in values if isinstance(v, str)]
    parts = [p for p in parts if p]
    day_first = any(int(p[1]) > 12 for p in parts) or (
        any(p[2] == "." for p in parts) and not any(int(p[3]) > 12 for p in parts))

    years = pd.Series(np.nan, index=values.index, dtype=float)
    days: dict = {}
    texts: dict = {}
    for i, v in values.items():
        if isinstance(v, str):
            try:
                v = float(v.strip().replace(",", "."))
            except ValueError:
                if v.strip():
                    texts[i] = v.strip()
                continue
        if isinstance(v, datetime):  # includes pandas timestamps
            if v == v:
                days[i] = v.date()
        elif isinstance(v, date):
            days[i] = v
        elif isinstance(v, (int, float, np.integer, np.floating)) and v == v:
            if 0 <= v <= 150:
                years[i] = float(v)
            elif 19_000_101 <= v <= 99_991_231:
                texts[i] = f"{int(v)}"
            elif 10_000 < v < 200_000:
                days[i] = date(1899, 12, 30) + timedelta(days=int(v))
    if texts:
        parsed = pd.to_datetime(pd.Series(texts, dtype=object), errors="coerce",
                                dayfirst=day_first, format="mixed")
        days.update({i: d.date() for i, d in parsed.items() if d == d})

    dates: dict = {}
    for i, d in days.items():
        if d.year < as_of.year - 20:  # two-digit year read as 19xx
            d = d.replace(year=d.year + 100, day=min(d.day, 28))
        if d.year < 2200:
            dates[i] = d
            years[i] = ((d.year - as_of.year) + (d.month - as_of.month) / 12
                        + (d.day - as_of.day) / 365.25)
    column = pd.Series([dates.get(i) for i in values.index], index=values.index, dtype=object)
    return column, years


# --------------------------------------------------------------------------
# Categories
# --------------------------------------------------------------------------

RATINGS = (
    "AAA", "AA+", "AA", "AA-", "A+", "A", "A-", "BBB+", "BBB", "BBB-",
    "BB+", "BB", "BB-", "B+", "B", "B-", "CCC+", "CCC", "CCC-", "CC", "C", "D")
_MOODYS = {
    "AA1": "AA+", "AA2": "AA", "AA3": "AA-", "A1": "A+", "A2": "A", "A3": "A-",
    "BAA1": "BBB+", "BAA2": "BBB", "BAA3": "BBB-", "BA1": "BB+", "BA2": "BB",
    "BA3": "BB-", "B1": "B+", "B2": "B", "B3": "B-", "CAA1": "CCC+", "CAA2": "CCC",
    "CAA3": "CCC-", "BAA": "BBB", "BA": "BB", "CAA": "CCC", "CA": "CC"}


def clean_rating(text: str) -> str:
    """'Baa1', 'BBB+ *-' and 'BBB+u' all become 'BBB+'."""
    core = re.sub(r"\*[+-]?|\(.*?\)|\s", "", text)
    core = re.sub(r"(?<=[A-Da-d1-3+-])u$", "", core).upper()
    return _MOODYS.get(core, core)


def clean_seniority(text: str) -> str:
    """Payment ranks as 'Senior' or 'Subordinated'; anything unclear stays as is."""
    low = text.lower()
    if re.search(r"(?<!un)subord|\bsub\b|junior|\bjr\b|\btier|\b[ul]?t[12]\b|\bat1\b|hybrid",
                 low):
        return "Subordinated"
    if re.search(r"senior|\bsr\b|\bsen\b|secured|unsub|bail|covered|mortgage|lien", low):
        return "Senior"
    return text


_CODES = ("USD EUR GBP JPY CAD AUD CHF NZD SEK NOK DKK CNY CNH HKD SGD KRW INR MXN "
          "BRL ZAR PLN CZK HUF").split()
_VARIANT = re.compile(
    rf"^(\S+?)(?:[ _./-]+(?:{'|'.join(_CODES)})| [A-Z]{{2}})?(?: (?:CORP|EQUITY))?$")


def issuer_of(ticker: str) -> str:
    """'BAC US', 'BAC US EQUITY' and 'BAC_EUR' all belong to issuer 'BAC'."""
    match = _VARIANT.match(ticker)
    return match[1] if match else ticker


def bucket_labels(edges: tuple[float, ...]) -> list[str]:
    names = [f"{e:g}" for e in edges]
    middle = [f"{a}-{b}y" for a, b in zip(names, names[1:])]
    return [f"<{names[0]}y", *middle, f">{names[-1]}y"]


# --------------------------------------------------------------------------
# Index weights
# --------------------------------------------------------------------------

WEIGHTS_PART = "part"      # the file holds only some bonds of the index
WEIGHTS_VALUES = "values"  # complete index, the column holds market values


def weight_factor(total: float, meaning: str | None = None) -> float | None:
    """Factor that turns the weight column into percent.

    None means the total fits no complete index, so the user has to say what
    the column holds.
    """
    if not total > 0:
        raise DataError("The index weights add up to zero. Check the weight column.")
    if meaning == WEIGHTS_VALUES:
        return 100.0 / total
    for full, factor in ((1.0, 100.0), (100.0, 1.0), (10_000.0, 0.01)):
        if abs(total / full - 1) <= 0.01:
            return factor
        if meaning == WEIGHTS_PART and total < full:
            return factor
    return None


# --------------------------------------------------------------------------
# Putting it together
# --------------------------------------------------------------------------

@dataclass
class Inputs:
    """The tables as read from the files, and which column holds what."""

    index: pd.DataFrame
    index_columns: dict[str, str | None]
    buyable: pd.DataFrame | None = None
    buyable_columns: dict[str, str | None] = field(default_factory=dict)
    weights_are: str | None = None  # WEIGHTS_PART or WEIGHTS_VALUES, if the user had to say
    current: pd.DataFrame | None = None  # the portfolio held now, only for rebalancing
    current_columns: dict[str, str | None] = field(default_factory=dict)


@dataclass(frozen=True)
class Notice:
    text: str
    warning: bool = False


@dataclass
class Current:
    """The portfolio held now, at the prices of the new files.

    The bond table has the details: ``current`` in percent of the portfolio, ``current_nominal``,
    and ``must_sell`` with the reason if a bond cannot stay.
    """

    nominal: bool        # True: trades are nominals, otherwise weights
    why_weights: str     # what is missing for nominals
    value: float | None  # with the cash to invest or pay out; None if only weights are known
    source: str          # the column that counts: "nominal", "value" or "weight"
    factor: float        # turns a weight from the file into percent, 0 for the other two
    price_per: float     # the prices in the file are for this much nominal, 100 or 1
    bonds: int


@dataclass
class Universe:
    """All index bonds (and allowed or held other bonds), one row each.

    ``index_weight`` is the weight from the file in percent. ``target_weight`` is
    the same scaled to add up to exactly 100; only the category and duration
    targets use it, never the issuer limit.
    """

    bonds: pd.DataFrame
    factor: float
    total: float
    order: dict[str, list[str]]
    available: set[str]
    has_lots: bool
    lots_missing: str
    price_per: float
    merged: dict[str, list[str]]  # issuers written with several tickers
    skipped: pd.Index             # rows of the index file that are no bonds
    notices: list[Notice] = field(default_factory=list)
    current: Current | None = None


def prepare(inputs: Inputs, settings: Settings) -> Universe:
    """Combine the index file and the optional buyable list."""
    index, index_columns = inputs.index, inputs.index_columns
    weights_are = inputs.weights_are
    notices: list[Notice] = []

    def note(text: str, warning: bool = False) -> None:
        notices.append(Notice(text, warning))

    for f in INDEX_FIELDS:
        if f.required and not index_columns.get(f.key):
            raise DataError(f"Choose the column with the {f.label.lower()} in the index file.")

    # --- index bonds ------------------------------------------------------
    bonds = _characteristics(index, index_columns, settings, note)
    bonds["index_weight"] = to_weight(index[index_columns["weight"]])

    no_bond = _no_bond(bonds)
    skipped = bonds.index[no_bond]
    if no_bond.any():
        note(f"{_count(no_bond.sum(), 'row')} without any bond details (totals or notes) "
             "ignored in the index file.")
        bonds = bonds[~no_bond]
    if (bonds["index_weight"] < 0).any():
        raise DataError(
            f"{_count((bonds['index_weight'] < 0).sum(), 'index bond')} have a negative "
            f"weight in column '{index_columns['weight']}'. Check the weight column.")
    blank = bonds["index_weight"].isna()
    if blank.any():
        note(f"{_count(blank.sum(), 'bond')} without an index weight: treated as not in the "
             "index.", True)
        bonds["index_weight"] = bonds["index_weight"].fillna(0.0)
    no_id = bonds["id"] == ""
    if no_id.any():
        note(f"{_count(no_id.sum(), 'index bond')} without an ID: counted in the index, "
             "never bought.", True)
        bonds.loc[no_id, "id"] = [f"(row {i + 2})" for i in bonds.index[no_id]]

    twice = bonds["id"].duplicated(keep=False)
    if twice.any():
        note(f"{_count(bonds.loc[twice, 'id'].nunique(), 'bond')} listed more than once in "
             "the index file: weights added together.", True)
        weight = bonds.groupby("id")["index_weight"].sum()
        bonds = bonds.drop_duplicates("id").copy()
        bonds["index_weight"] = bonds["id"].map(weight).astype(float)

    total = float(bonds["index_weight"].sum())
    factor = weight_factor(total, weights_are)
    if factor is None:
        raise WeightsUnclear(total)
    bonds["index_weight"] *= factor
    if weights_are == WEIGHTS_PART and abs(total * factor - 100) > 1:
        note(f"The file covers {total * factor:.1f}% of the index. The issuer limit uses the "
             "index weights from the file; the other targets describe the listed bonds only.",
             True)

    # --- bonds held that are not in the index --------------------------------
    bonds = bonds.reset_index(drop=True)
    bonds["listed"] = True
    held = None
    if inputs.current is not None:
        held = read_current(inputs, set(bonds["id"]), settings, note)
        _compare_tickers(held, bonds, "current portfolio", note)
        outside = held.loc[~held["id"].isin(bonds["id"]), DETAILS]
        bonds = pd.concat([bonds, outside.assign(index_weight=0.0, listed=False)],
                          ignore_index=True)

    # --- what can be bought ------------------------------------------------
    bonds["why_not"] = ""
    trading = _trading(index, index_columns)
    own_flag = index_columns.get("buyable")
    if inputs.buyable is not None:
        bonds, trading = _join_buyable(
            bonds, inputs.buyable, inputs.buyable_columns, trading, settings, note)
    else:
        trading = trading.drop_duplicates("id").set_index("id").reindex(bonds["id"])
        bonds.loc[~bonds["listed"], "why_not"] = "Not in the index"
        if own_flag:
            chosen = trading["buyable"].to_numpy()
            bonds.loc[~chosen.astype(bool), "why_not"] = "Not marked as buyable"
        else:
            note("No buyable list given: every index bond can be bought.")
    for key in ("price", "min_amount", "increment"):
        bonds[key] = trading[key].to_numpy(dtype=float)
    if not settings.allow_off_index:
        bonds.loc[(bonds["index_weight"] == 0) & (bonds["why_not"] == ""), "why_not"] = \
            "Not in the index"

    def exclude(mask: pd.Series, reason: str, text: str) -> None:
        mask = mask & (bonds["why_not"] == "")
        if mask.any():
            bonds.loc[mask, "why_not"] = reason
            note(f"{_count(mask.sum(), 'buyable bond')} {text}", True)

    exclude(bonds["id"].str.startswith("(row "), "No ID", "without an ID: not bought.")
    exclude(bonds["ticker"] == "", "No ticker",
            "without a ticker: not bought, because the issuer limit cannot be checked.")
    exclude(~(bonds["duration"] >= 0), "No duration", "without a duration: not bought.")

    # --- issuers ----------------------------------------------------------
    bonds["sector"] = _one_spelling(bonds["sector"])  # of all files
    bonds["issuer"] = bonds["ticker"]
    merged: dict[str, list[str]] = {}
    if settings.merge_tickers:
        bonds["issuer"] = bonds["ticker"].map(issuer_of)
        for issuer, tickers in bonds.groupby("issuer")["ticker"].unique().items():
            if len(tickers) > 1:
                merged[issuer] = sorted(tickers)
        if merged:
            note(f"{_count(len(merged), 'issuer')} written with several tickers, for example "
                 f"{_examples(merged)}: treated as one issuer. The issuer limit holds for "
                 "each ticker and for the issuer as a whole.")
    no_ticker = bonds["listed"] & (bonds["ticker"] == "")
    if no_ticker.any():
        note(f"{_count(no_ticker.sum(), 'index bond')} without a ticker "
             f"({bonds.loc[no_ticker, 'index_weight'].sum():.2f}% of the index).", True)
    issuers = bonds.loc[bonds["ticker"] != "", "issuer"].nunique()
    if len(bonds) > 50 and issuers > 0.9 * len(bonds):
        note(f"Almost every bond has its own ticker ({issuers:,} tickers for {len(bonds):,} "
             f"bonds). Check that column '{index_columns['ticker']}' really holds the "
             "issuer ticker, otherwise the issuer limit has no effect.", True)

    # --- targets ----------------------------------------------------------
    bonds["target_weight"] = bonds["index_weight"] * 100 / bonds["index_weight"].sum()
    no_duration = bonds["duration"].isna()
    gap = bonds["listed"] & no_duration
    if gap.any():
        known = bonds[bonds["listed"] & ~gap]
        if known["index_weight"].sum() <= 0:
            raise DataError("No index bond has a duration. Check the duration column.")
        note(f"{_count(gap.sum(), 'index bond')} without a duration "
             f"({bonds.loc[gap, 'target_weight'].sum():.2f}% of the index): the average "
             "duration of their maturity bucket is used for the target.", True)
        average = (known["duration"] * known["index_weight"]).groupby(known["bucket"]).sum() \
            / known["index_weight"].groupby(known["bucket"]).sum()
        overall = np.average(known["duration"], weights=known["index_weight"])
        bonds.loc[gap, "duration"] = bonds.loc[gap, "bucket"].map(average).astype(float).fillna(
            overall)
    bonds["duration"] = bonds["duration"].fillna(0.0)  # never bought, and not in the index

    # --- nominals ---------------------------------------------------------
    nominal = held["nominal"].notna().any() if held is not None \
        else settings.portfolio_value is not None
    price_per, has_lots, lots_missing = _lots(bonds, settings, nominal, exclude, note)
    current = None
    bonds["current"], bonds["must_sell"] = 0.0, ""
    if held is not None:
        current = value_current(bonds, held, no_duration, has_lots, lots_missing, settings, note)

    bonds["can_buy"] = bonds["why_not"] == ""
    if held is None and not bonds["can_buy"].any():
        raise DataError("No bond can be bought. " + " ".join(n.text for n in notices if n.warning))

    available = {"ticker", "duration", "maturity"} | {
        c for c in CATEGORIES if index_columns.get(c)}
    for c in CATEGORIES:
        if c not in available:
            note(f"The index file has no column for {c}: {c} is not matched.", True)
        blank = bonds[c] == ""
        concerned = blank & (bonds["listed"] | (bonds["must_sell"] == ""))
        if c in available and concerned.any():
            note(f"{_count(concerned.sum(), 'bond')} without a {c}: shown as 'Unknown'.", True)
        bonds.loc[blank, c] = "Unknown"
    present = set(bonds["bucket"])
    order = {
        "bucket": [b for b in (*bucket_labels(settings.bucket_edges), *sorted(
            present - set(bucket_labels(settings.bucket_edges)), key=_first_number))
            if b in present],
        "rating": sorted(set(bonds["rating"]), key=lambda r: (
            RATINGS.index(r) if r in RATINGS else len(RATINGS), r)),
    }
    for c in ("currency", "sector", "seniority"):
        order[c] = list(bonds.groupby(c)["index_weight"].sum()
                        .sort_values(ascending=False, kind="stable").index)
    return Universe(
        bonds=bonds, factor=factor, total=total * factor, order=order, available=available,
        has_lots=has_lots, lots_missing=lots_missing, price_per=price_per, merged=merged,
        skipped=skipped, notices=notices, current=current)


def _no_bond(rows: pd.DataFrame) -> pd.Series:
    """Totals, subtotals and notes: no details, and no real ID or no ticker."""
    return ((rows[list(CATEGORIES)] == "").all(axis=1)
            & rows["duration"].isna() & rows["years"].isna()
            & ((rows["ticker"] == "") | (rows["id"] == "")
               | rows["id"].str.contains(r"\bTOTAL\b", regex=True)))


def _characteristics(table, columns, settings, note) -> pd.DataFrame:
    """The descriptive columns of either file in a common form."""

    def text(key: str) -> pd.Series:
        column = columns.get(key)
        return to_text(table[column]) if column else pd.Series("", index=table.index, dtype=object)

    out = pd.DataFrame({"id": clean_id(text("id"))})
    out["name"] = text("name")
    out["ticker"] = text("ticker").str.upper()
    column = columns.get("duration")
    out["duration"] = to_number(table[column]) if column else np.nan
    raw = table[columns["maturity"]] if columns.get("maturity") else pd.Series("", index=table.index)
    out["maturity"], out["years"] = to_maturity(raw, settings.as_of)
    labels = bucket_labels(settings.bucket_edges)
    place = np.searchsorted(settings.bucket_edges, out["years"].fillna(0), side="right")
    out["bucket"] = np.where(out["years"].isna(), "No maturity", np.array(labels, object)[place])

    # A column with ready-made buckets ("1-3 years") is used as it is.
    given = to_text(raw)
    filled = given != ""
    if filled.any() and out.loc[filled, "years"].isna().mean() > 0.5:
        out["bucket"] = given.where(filled, "No maturity")
        note(f"Column '{columns['maturity']}' holds maturity buckets, not dates: they are "
             "used as they are.")

    out["currency"] = text("currency").str.upper()
    out["rating"] = text("rating").map(clean_rating)
    out["sector"] = _one_spelling(text("sector"))
    out["seniority"] = text("seniority").map(clean_seniority)
    ranks = sorted(set(text("seniority")) - {"", "Senior", "Subordinated"})
    if ranks:
        note(f"Seniority values grouped into {', '.join(sorted(set(out['seniority']) - {''}))}: "
             f"{', '.join(ranks[:8])}{' ...' if len(ranks) > 8 else ''}.")
    return out


def _trading(table, columns) -> pd.DataFrame:
    """Buyable flag, price and lot sizes from either file."""
    out = pd.DataFrame({"id": clean_id(to_text(table[columns["id"]]))})
    flag = columns.get("buyable")
    if flag:
        out["buyable"] = is_yes(table[flag])
    else:
        out["buyable"] = True
    for key in ("price", "min_amount", "increment"):
        column = columns.get(key)
        numbers = to_number(table[column], whole=key != "price") if column else np.nan
        out[key] = numbers
    return out


def _join_buyable(bonds, table, columns, trading, settings, note):
    if not columns.get("id"):
        raise DataError("Choose the column with the bond ID in the buyable list.")
    listed = _trading(table, columns)
    listed = listed[listed["id"] != ""]
    wanted = listed[listed["buyable"]]
    if wanted.empty:
        flag = columns.get("buyable")
        raise DataError("The buyable list has no bond that can be bought. Check the column with "
                        f"the bond ID ('{columns['id']}')" + (
                            f" and the yes/no column ('{flag}')." if flag else "."))
    repeated = wanted["id"].duplicated()
    if repeated.any():
        note(f"{_count(repeated.sum(), 'repeated line')} in the buyable list ignored.")
        wanted = wanted[~repeated]
    in_index = set(bonds.loc[bonds["index_weight"] > 0, "id"])
    known = wanted["id"].isin(in_index)
    if not known.any() and not settings.allow_off_index:
        raise DataError(
            "None of the IDs in the buyable list is in the index file. Index: "
            f"{', '.join(bonds['id'].head(3))}. Buyable list: "
            f"{', '.join(wanted['id'].head(3))}. Check that both files use the same kind of ID.")

    details = None
    if any(columns.get(f.key) for f in CHARACTERISTICS):
        details = _characteristics(table, columns, settings, lambda *_: None)
        _fill_gaps(bonds, details.loc[listed.index])
        details = details.loc[wanted.index]
        _compare_tickers(details, bonds, "buyable list", note)

    if not known.all():
        outside = _count((~known).sum(), "buyable bond")
        if settings.allow_off_index and details is not None:
            extra = details[~known.to_numpy() & ~details["id"].isin(bonds["id"]).to_numpy()]
            extra = extra.assign(index_weight=0.0, listed=False, why_not="")
            bonds = pd.concat([bonds, extra], ignore_index=True)
            note(f"{outside} not in the index: may be bought, with an index weight of 0.")
        else:
            note(f"{outside} not in the index: not bought.")
    chosen = bonds["id"].isin(set(wanted["id"]))
    if not settings.allow_off_index:
        chosen &= bonds["index_weight"] > 0
    bonds.loc[~chosen, "why_not"] = "Not in the buyable list"

    # Prices and lots of the buyable list win over those of the index file. Bonds that are listed
    # as not buyable have them too: they may be held.
    lots = listed.drop_duplicates("id").set_index("id").reindex(bonds["id"])
    own = trading.drop_duplicates("id").set_index("id").reindex(bonds["id"])
    for key in ("price", "min_amount", "increment"):
        lots[key] = lots[key].fillna(own[key]).astype(float)
    return bonds, lots


def _compare_tickers(details, bonds, name: str, note) -> None:
    """Say so if another file has other tickers than the index file, which counts."""
    in_index = bonds[bonds["index_weight"] > 0].drop_duplicates("id").set_index("id")["ticker"]
    both = details[details["id"].isin(in_index.index) & (details["ticker"] != "")]
    in_file = both["id"].map(in_index)
    differ = in_file.map(issuer_of) != both["ticker"].map(issuer_of)
    if differ.any():
        i = differ.idxmax()
        note(f"{_count(differ.sum(), 'bond')} with a different ticker in the two files, for "
             f"example {both.at[i, 'id']}: {in_file[i] or 'none'} in the index file, "
             f"{both.at[i, 'ticker']} in the {name}. The ticker of the index file is used.", True)


def _fill_gaps(bonds, details) -> None:
    """Details of held bonds outside the index that only the buyable list has."""
    more = details.drop_duplicates("id").set_index("id").reindex(bonds["id"])
    for column in DETAILS[1:]:
        gap = ~bonds["listed"] & (bonds[column].isna() | bonds[column].isin(["", "No maturity"]))
        gap &= more[column].notna().to_numpy()
        if gap.any():
            bonds.loc[gap, column] = more[column].to_numpy()[gap]


def _lots(bonds, settings, nominal, exclude, note) -> tuple[float, bool, str]:
    """Check price, minimum amount and increment; decide whether nominals are possible."""
    usable = bonds["why_not"] == ""
    missing = []
    if not (bonds.loc[usable, "price"] > 0).any():
        missing.append("dirty price")
    if not (bonds.loc[usable, ["min_amount", "increment"]] > 0).any().any():
        missing.append("minimum amount and increment")
    median = float(bonds.loc[usable & (bonds["price"] > 0), "price"].median())
    price_per = quoted_per(median, settings)
    bonds["price"] = bonds["price"] / price_per
    if missing:
        return price_per, False, " and ".join(missing)
    if not nominal:
        return price_per, True, ""

    note(f"Dirty prices are read as base currency per {price_per:g} nominal (the middle one is "
         f"{median:,.4g}).")

    # If only one of the two amounts is given it serves as both.
    bonds["min_amount"] = bonds["min_amount"].where(bonds["min_amount"] > 0)
    bonds["increment"] = bonds["increment"].where(bonds["increment"] > 0)
    bonds["min_amount"] = bonds["min_amount"].fillna(bonds["increment"])
    bonds["increment"] = bonds["increment"].fillna(bonds["min_amount"])
    exclude(~(bonds["price"] > 0), "No price", "without a price: not bought.")
    exclude(bonds["min_amount"].isna(), "No minimum amount",
            "without a minimum amount or increment: not bought.")

    if _yen_like_others(bonds.loc[usable, "price"], bonds["currency"]):
        note("The prices of JPY bonds are about as high as those of other bonds. Prices "
             "must be in the base currency of the portfolio; check the price column.", True)
    return price_per, True, ""


def _yen_like_others(price: pd.Series, currency: pd.Series) -> bool:
    """Prices of JPY bonds in base currency are far below those of other bonds."""
    price = price[price > 0]
    yen = currency.reindex(price.index) == "JPY"
    return bool(yen.any() and not yen.all()
                and price[yen].median() > 0.1 * price[~yen].median())


# --------------------------------------------------------------------------
# The portfolio held now
# --------------------------------------------------------------------------

_CASH = (r"(?<![A-Z])CASH(?![A-Z])|\b(?:CURNCY|COMDTY|INDEX)\b|\bFX\b|\bFORWARDS?\b|\bFUTURES?\b|"
         r"\bDEPOSITS?\b|\bREPO\b|\bMONEY MARKET\b")
_TOTAL = r"\bTOTAL\b|^SUMM?E?$"
_ISIN = r"[A-Z]{2}[A-Z0-9]{9}\d"


def read_current(inputs: Inputs, known: set[str], settings: Settings, note) -> pd.DataFrame:
    """One row per bond held, with its details if the file has them."""
    table, columns = inputs.current, inputs.current_columns
    if not columns.get("id"):
        raise DataError("Choose the column with the bond ID in the current portfolio.")
    given = [f for f in AMOUNTS if columns.get(f.key)]
    if not given:
        raise DataError("Choose the column with the nominal, the market value or the weight in "
                        "the current portfolio.")
    rows = _characteristics(table, columns, settings, lambda *_: None)
    rows = rows.join(_trading(table, columns)[["price", "min_amount", "increment"]])
    for f in AMOUNTS:
        rows[f.key] = to_number(table[columns[f.key]], whole=True) if f in given else np.nan

    def ignore(mask: pd.Series, text: str, warning: bool = True, hint: str = "") -> None:
        nonlocal rows
        if mask.any():
            some = rows.loc[mask].head(3)
            size = some[[f.key for f in given]].bfill(axis=1).iloc[:, 0]
            amount = ["" if v != v else f"{v:,.10g}" for v in size]
            some = "; ".join(" ".join(filter(None, texts))
                             for texts in zip(some["id"], some["name"], amount))
            note(f"{_count(mask.sum(), 'line')} in the current portfolio {text}: ignored ({some})."
                 f"{hint}", warning)
            rows = rows[~mask]

    # Positions of zero and lines without any ID or amount are nothing that is held.
    amounts = rows[[f.key for f in given]]
    rows = rows[amounts.fillna(0).ne(0).any(axis=1)
                | (amounts.isna().all(axis=1) & (rows["id"] != ""))]
    name = rows["name"].str.upper()
    unknown, no_id = ~rows["id"].isin(known), rows["id"] == ""
    ignore(unknown & (rows["id"].str.contains(_TOTAL)
                      | (no_id & ((name == "") | name.str.contains(_TOTAL)))),
           "with totals", False)
    ignore((unknown & (rows["id"].str.contains(_CASH) | (
        name.str.contains(_CASH) & ~rows["id"].str.fullmatch(_ISIN)))).reindex(rows.index),
        "with cash or other positions that are not bonds",
        hint=" Cash that is to be invested can be entered in the settings under 'Rebalancing'.")
    ignore(rows["id"] == "", "without a bond ID")
    blank = rows[given[0].key].isna()
    ignore(blank, f"without a {given[0].label.lower()}", bool(
        (rows["id"].isin(known) | rows["id"].str.fullmatch(_ISIN))[blank].any()))

    twice = rows["id"].duplicated()
    if twice.any():
        note(f"{_count(rows.loc[twice, 'id'].nunique(), 'bond')} listed more than once in the "
             "current portfolio: added together.")
        groups = rows.groupby("id")
        whole = groups[[f.key for f in given]].agg(lambda v: v.sum(skipna=False))
        known_ones = groups[["price", "min_amount", "increment"]].first()
        rows = rows[~twice].copy()
        for key, values in {**whole, **known_ones}.items():
            rows[key] = rows["id"].map(values)
    rows = rows[rows[given[0].key] != 0]
    if rows.empty:
        raise DataError("The current portfolio has no bonds. Check that the right sheet and the "
                        f"right column for the {given[0].label.lower()} are chosen.")
    short = rows.loc[rows[given[0].key] < 0, "id"]
    if len(short):
        raise DataError(f"The current portfolio has negative positions ({', '.join(short[:3])}). "
                        "Only bonds that are held can be rebalanced.")
    if not rows["id"].isin(known).any():
        raise DataError(
            "None of the bonds in the current portfolio is in the index file. Index: "
            f"{', '.join(sorted(known)[:3])}. Current portfolio: {', '.join(rows['id'].head(3))}. "
            "Check that both files use the same kind of ID.")
    return rows


def value_current(bonds, held, no_duration, has_lots, lots_missing, settings, note) -> Current:
    """What each bond held is worth, as a share of the portfolio, and which ones cannot stay."""
    mine, of = bonds["id"].isin(held["id"]), held.set_index("id")

    def own(key: str) -> pd.Series:
        values = bonds["id"].map(of[key]).astype(float)
        return values.where(values > 0)

    # --- value: nominal times price, market value, or only a weight ------------------
    amount, price = own("nominal"), bonds["price"].where(bonds["price"] > 0)
    known = amount.notna().any()
    nominal = bool(has_lots and known)
    # Bonds with a new price as well show whether the file quotes per 100 or per 1 nominal.
    ratio = (own("price") / price).dropna()
    if len(ratio):
        price_per = 100.0 if ratio.median() > 10 else 1.0
    else:
        price_per = quoted_per(held["price"].dropna().median(), settings)
    if known:
        given = (own("value") / amount).fillna(own("price") / price_per)
        price = _add_prices(price, given, mine, bonds["currency"], note)
    money = amount * price if known else own("value")
    unpriced = bonds.loc[mine & money.isna(), "id"]
    if len(unpriced):
        if nominal or own("weight")[mine].isna().any():
            raise DataError(
                f"{_count(len(unpriced), 'bond')} in the current portfolio without a price in any "
                f"of the files ({', '.join(unpriced[:5])}), so the portfolio cannot be valued. Add "
                "the dirty price or the market value in base currency to the current portfolio.")
        value, source = None, "weight"
        share, factor = _own_weights(own("weight"), settings, note)
    else:
        total = float(money.sum())
        value = total + settings.cash_flow
        if not value > 0:
            raise DataError(f"The current portfolio is worth {total:,.0f}. It is not possible to "
                            f"pay out {-settings.cash_flow:,.0f}.")
        share, source, factor = money * 100 / value, "nominal" if known else "value", 0.0
        stated = own("value")
        if known and stated[mine].notna().all() and not 0.8 < stated.sum() / total < 1.25:
            note(f"The market values in the current portfolio add up to {stated.sum():,.0f}, but "
                 f"the nominals are worth {total:,.0f} at the prices of the files. Check that the "
                 "nominals are full amounts, not thousands, and that the market values are in "
                 "base currency.", True)
    bonds["current"] = share.fillna(0.0)

    # --- what a trade needs ------------------------------------------------------------
    if nominal:
        bonds["price"], bonds["current_nominal"] = price, amount.fillna(0.0)
        size = {k: bonds[k].where(bonds[k] > 0).fillna(own(k)) for k in ("min_amount", "increment")}
        bonds["min_amount"] = size["min_amount"].fillna(size["increment"])
        bonds["increment"] = size["increment"].fillna(size["min_amount"])
        unknown = mine & bonds["increment"].isna()
        if unknown.any():
            note(f"{_count(unknown.sum(), 'held bond')} without a minimum amount and increment: "
                 "kept or sold completely.")

    # --- what cannot stay --------------------------------------------------------------
    def must_sell(mask: pd.Series, reason: str, text: str, warning: bool = True) -> None:
        mask = mask & mine & (bonds["must_sell"] == "")
        if mask.any():
            bonds.loc[mask, "must_sell"] = reason
            weight = bonds.loc[mask, "current"].sum()
            note(f"{_count(mask.sum(), 'held bond')} ({weight:.2f}% of the portfolio) {text}",
                 warning or weight > 5)

    if not settings.allow_off_index:
        must_sell(bonds["index_weight"] == 0, "Not in the index",
                  "not in the index: sold completely.", False)
    must_sell(bonds["ticker"] == "", "No ticker",
              "without a ticker: sold completely, because the issuer limit cannot be checked.")
    must_sell(~bonds["listed"] & no_duration, "No duration",
              "neither in the index nor with a duration in the other files: sold completely.")
    stuck = mine & (bonds["must_sell"] == "") & (bonds["why_not"] != "")
    if stuck.any():
        note(f"{_count(stuck.sum(), 'held bond')} that cannot be bought at the moment: kept or "
             "sold.")

    why = "" if nominal else f"no {lots_missing}" if known else \
        "no nominals in the current portfolio"
    return Current(nominal=nominal, why_weights=why, value=value, source=source, factor=factor,
                   price_per=price_per, bonds=int(mine.sum()))


def _add_prices(price, given, mine, currency, note) -> pd.Series:
    """Held bonds without a price in the new files take the one of the portfolio file."""
    use = mine & price.isna() & given.notna()
    if not use.any():
        return price
    # Bonds with both prices show whether those of the portfolio file are in base currency.
    ratio = (given / price)[mine].groupby(currency[mine]).median().dropna()
    wrong = set(ratio.index[(ratio > 1.3) | (ratio < 1 / 1.3)])
    if "JPY" not in ratio and _yen_like_others(given[mine], currency):
        wrong.add("JPY")
    if wrong & set(currency[use]) or (wrong and (currency[use] == "").any()):
        raise DataError(
            "The prices or market values in the current portfolio are not in base currency "
            f"({', '.join(sorted(wrong))}). They are needed for {_count(use.sum(), 'held bond')} "
            "without a price in the other files. Choose a column in base currency.")
    off = ratio[(ratio - 1).abs() > 0.05]
    note(f"{_count(use.sum(), 'held bond')} valued with the price of the current portfolio file, "
         "because the other files have none." + (
             " Check that it is in base currency: for the other bonds it differs from the new "
             "price by " + ", ".join(f"{100 * (r - 1):+.0f}% ({c})" for c, r in off.items()) + "."
             if len(off) else ""), len(off) > 0)
    return price.where(~use, given)


def _own_weights(weight: pd.Series, settings: Settings, note) -> tuple[pd.Series, float]:
    """Weights of the portfolio file in percent. What is missing to 100% is cash."""
    total = weight.sum()
    factor = next((f for full, f in ((1.0, 100.0), (100.0, 1.0)) if 0.5 <= total / full <= 1.01),
                  None)
    if factor is None:
        raise DataError(f"The weights in the current portfolio add up to {total:,.4g}, not to "
                        "about 100%. Check the weight column.")
    total *= factor
    if total < 100 - MOST_CASH:
        note(f"The weights in the current portfolio add up to {total:.2f}%. The other "
             f"{100 - total:.2f}% is treated as cash to invest.", True)
    if settings.cash_flow:
        note("Cash to invest or pay out is not used, because the current portfolio has only "
             "weights.", True)
    factor *= min(1.0, 100 / total)
    return weight * factor, factor


def portfolio_sheet(names: list[str]) -> str | None:
    """The sheet of a workbook that most likely holds the portfolio."""
    return next((n for word in ("target", "holding", "portfolio", "position") for n in names
                 if word in n.lower()), None)


def quoted_per(median: float, settings: Settings) -> float:
    """Prices are per 100 nominal, unless they are around 1."""
    return settings.price_per or (1.0 if median <= 5 else 100.0)


def is_yes(flags: pd.Series) -> pd.Series:
    return ~to_text(flags).str.upper().isin(["", "0", "N", "NO", "FALSE", "F", "NEIN"])


def clean_id(ids: pd.Series) -> pd.Series:
    return ids.str.upper().str.replace(r" (CORP|GOVT|MTGE)$", "", regex=True)


def _one_spelling(texts: pd.Series) -> pd.Series:
    """'BANKING' and 'Banking' become the more frequent of the two."""
    best: dict[str, str] = {}
    for spelling, _ in Counter(texts).most_common():
        best.setdefault(spelling.lower(), spelling)
    return texts.map(lambda t: best[t.lower()])


def _first_number(text: str) -> tuple[float, str]:
    numbers = re.findall(r"\d+(?:\.\d+)?", text)
    start = float(numbers[0]) if numbers else float("inf")
    return (start + 0.5 if ">" in text or "+" in text else start), text


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def _examples(merged: dict[str, list[str]]) -> str:
    return "; ".join(f"{k} ({', '.join(v[:3])})" for k, v in list(merged.items())[:3])
