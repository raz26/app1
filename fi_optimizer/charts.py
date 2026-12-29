"""The charts of the app."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

COLORS = {
    "light": {"portfolio": "#257de0", "index": "#191919", "under": "#ec4647", "text": "#666666",
              "page": "#ffffff"},
    "dark": {"portfolio": "#338ced", "index": "#efefef", "under": "#eb6263", "text": "#9c9c9c",
             "page": "#171614"},
}
ROW = 28     # pixels per category
FRAME = 105  # pixels for axis, legend and labels; Streamlit counts them as part of the height


def compare(table: pd.DataFrame, own: str, index: str, unit: str, colors: dict,
            before: str | None = None) -> alt.LayerChart:
    """The portfolio as bars, the index as a line across each bar. ``before`` is the column with
    the portfolio before the trades, shown as circles."""
    data, name = _plain(table, own=own, index=index, before=before), table.columns[0]
    title = own.split()[0]
    names = alt.Scale(domain=[title, "Index"], range=[colors["portfolio"], colors["index"]])
    color = alt.Color("series:N", scale=names, legend=alt.Legend(
        orient="top", title=None, symbolType="square"))
    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=list(data["label"]), title=None, axis=alt.Axis(labelLimit=240)),
        tooltip=[alt.Tooltip("label:N", title=name),
                 alt.Tooltip("own:Q", title=f"{title} ({unit})", format=".3f"),
                 alt.Tooltip("index:Q", title=f"Index ({unit})", format=".3f"),
                 *_before_tip(before, unit, ".3f")])
    bars = base.transform_calculate(series=f"'{title}'").mark_bar(
        size=14, cornerRadiusEnd=4).encode(color=color, x=alt.X(
            "own:Q", title=f"{'Weight' if unit == '%' else 'Duration contribution'} ({unit})"))
    marks = base.transform_calculate(series="'Index'").mark_tick(
        size=22, thickness=2.5).encode(color=color, x="index:Q")
    layers = [bars, marks, *_before(base, before, colors)]
    return alt.layer(*layers).properties(height=ROW * len(data) + FRAME)


def active(table: pd.DataFrame, own: str, column: str, limit: float | None, unit: str,
           colors: dict, before: pd.Series | None = None) -> alt.LayerChart:
    """Portfolio minus index per category, with the limit on both sides. ``before`` is the same
    before the trades, shown as circles."""
    title, old = f"{own} minus index ({unit})", None if before is None else "before"
    data = _plain(table.assign(before=before), active=column, before=old)
    # Scaled to the limit, so that deviations next to zero look like next to zero
    largest = float(data.drop(columns="label").abs().max().max())
    reach = max(1.3 * (limit or 0), 1.1 * largest, 0.01)
    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=list(data["label"]), title=None, axis=alt.Axis(labelLimit=240)),
        tooltip=[alt.Tooltip("label:N", title=table.columns[0]),
                 alt.Tooltip("active:Q", title=title, format="+.4f"),
                 *_before_tip(old, unit, "+.4f")])
    layers = [base.mark_bar(size=14, cornerRadiusEnd=4).encode(
        x=alt.X("active:Q", title=title, axis=alt.Axis(tickCount=5),
                scale=alt.Scale(domain=[-reach, reach], nice=False)),
        color=alt.condition("datum.active < 0", alt.value(colors["under"]),
                            alt.value(colors["portfolio"]))), *_before(base, old, colors)]
    if limit is not None:
        layers += _limit_lines([-limit, limit] if limit else [0.0], limit, unit, colors, reach)
    return alt.layer(*layers).properties(height=ROW * len(data) + FRAME)


def issuer_histogram(issuers: pd.DataFrame, own: str, limit: float | None,
                     colors: dict) -> alt.LayerChart:
    """How many issuers have which active weight."""
    values = issuers["Overweight %"].to_numpy(float)
    step = (limit or 0.2) / 10
    low, high = np.floor(values.min() / step - 1e-6), np.ceil(max(values.max(), step) / step - 1e-6)
    if high - low > 80:  # a few very large underweights: wider bars
        step *= np.ceil((high - low) / 80)
        low, high = np.floor(values.min() / step - 1e-6), np.ceil(values.max() / step - 1e-6)
    edges = np.arange(low, high + 1) * step
    count, _ = np.histogram(values, bins=edges)
    data = pd.DataFrame({"start": edges[:-1], "end": edges[1:], "count": count})
    data = data[data["count"] > 0]
    # No rounded corners here: with ready-made bins Vega-Lite then draws no bars at all.
    bars = alt.Chart(data).mark_bar(binSpacing=2, color=colors["portfolio"]).encode(
        x=alt.X("start:Q", bin="binned", title=f"{own} minus index per issuer (%)",
                axis=alt.Axis(tickCount=10, format=".2f")),
        x2="end:Q",
        y=alt.Y("count:Q", title="Number of issuers", axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("start:Q", title="From (%)", format="+.3f"),
                 alt.Tooltip("end:Q", title="To (%)", format="+.3f"),
                 alt.Tooltip("count:Q", title="Issuers", format=",")])
    layers = [bars]
    if len(data) <= 30:  # a few issuers near the limit are too small a bar to see
        layers.append(alt.Chart(data.assign(middle=(data["start"] + data["end"]) / 2)).mark_text(
            baseline="bottom", dy=-3, color=colors["text"], fontSize=11).encode(
                x="middle:Q", y="count:Q", text=alt.Text("count:Q", format=",")))
    if limit is not None:
        layers += _limit_lines([limit], limit, "%", colors)
    return alt.layer(*layers).properties(height=330)


def _limit_lines(places: list[float], limit: float, unit: str, colors: dict,
                 reach: float = 0.0) -> list[alt.Chart]:
    """Dashed lines with labels. ``reach`` is where the axis ends."""
    layers = []
    for place in places:
        data = pd.DataFrame({"place": [place], "text": [
            f"limit {place:+g}{'%' if unit == '%' else ''}" if place else "limit 0"]})
        base = alt.Chart(data).encode(x="place:Q")
        # Two lines close together: one label to the left, the other one to the right
        side = "center" if limit > 0.3 * reach or not place else "right" if place < 0 else "left"
        layers += [
            base.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=colors["text"]),
            base.mark_text(baseline="bottom", align=side, dy=-4, color=colors["text"],
                           fontSize=11).encode(y=alt.value(0), text="text:N")]
    return layers


def _before(base: alt.Chart, column: str | None, colors: dict) -> list[alt.Chart]:
    """Rings where the portfolio was before the trades."""
    if column is None:
        return []
    ring = alt.Shape("ring:N", scale=alt.Scale(range=["circle"]), legend=alt.Legend(
        orient="top", title=None, symbolStrokeColor=colors["text"]))
    return [  # the first one only fills the ring, so that it can be seen on top of a bar
        base.mark_circle(size=60, opacity=1, color=colors["page"]).encode(x="before:Q"),
        base.transform_calculate(ring="'Before the trades'").mark_point(
            size=60, strokeWidth=1.8, opacity=1, filled=False, color=colors["text"]).encode(
                x="before:Q", shape=ring)]


def _before_tip(column: str | None, unit: str, form: str) -> list[alt.Tooltip]:
    return [] if column is None else [
        alt.Tooltip("before:Q", title=f"Before the trades ({unit})", format=form)]


def _plain(table: pd.DataFrame, **columns: str | None) -> pd.DataFrame:
    """Simple column names, because Vega reads dots and brackets in names as paths."""
    return pd.DataFrame({"label": table.iloc[:, 0],
                         **{k: table[c] for k, c in columns.items() if c is not None}})
