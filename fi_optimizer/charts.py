"""The charts of the app."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

COLORS = {
    "light": {"portfolio": "#257de0", "index": "#191919", "under": "#ec4647", "text": "#666666"},
    "dark": {"portfolio": "#338ced", "index": "#efefef", "under": "#eb6263", "text": "#9c9c9c"},
}
ROW = 28     # pixels per category
FRAME = 105  # pixels for axis, legend and labels; Streamlit counts them as part of the height


def compare(table: pd.DataFrame, own: str, index: str, unit: str, colors: dict) -> alt.LayerChart:
    """The portfolio as bars, the index as a line across each bar."""
    data, name = _plain(table, own=own, index=index), table.columns[0]
    names = alt.Scale(domain=["Portfolio", "Index"], range=[colors["portfolio"], colors["index"]])
    color = alt.Color("series:N", scale=names, legend=alt.Legend(
        orient="top", title=None, symbolType="square"))
    base = alt.Chart(data).encode(
        y=alt.Y("label:N", sort=list(data["label"]), title=None, axis=alt.Axis(labelLimit=240)),
        tooltip=[alt.Tooltip("label:N", title=name),
                 alt.Tooltip("own:Q", title=f"Portfolio ({unit})", format=".3f"),
                 alt.Tooltip("index:Q", title=f"Index ({unit})", format=".3f")])
    bars = base.transform_calculate(series="'Portfolio'").mark_bar(
        size=14, cornerRadiusEnd=4).encode(color=color, x=alt.X(
            "own:Q", title=f"{'Weight' if unit == '%' else 'Duration contribution'} ({unit})"))
    marks = base.transform_calculate(series="'Index'").mark_tick(
        size=22, thickness=2.5).encode(color=color, x="index:Q")
    return (bars + marks).properties(height=ROW * len(data) + FRAME)


def active(table: pd.DataFrame, column: str, limit: float | None, unit: str,
           colors: dict) -> alt.LayerChart:
    """Portfolio minus index per category, with the limit on both sides."""
    data, name = _plain(table, active=column), table.columns[0]
    # Scaled to the limit, so that deviations next to zero look like next to zero
    reach = max(1.3 * (limit or 0), 1.1 * float(data["active"].abs().max()), 0.01)
    layers = [alt.Chart(data).mark_bar(size=14, cornerRadiusEnd=4).encode(
        y=alt.Y("label:N", sort=list(data["label"]), title=None, axis=alt.Axis(labelLimit=240)),
        x=alt.X("active:Q", title=f"Portfolio minus index ({unit})",
                scale=alt.Scale(domain=[-reach, reach], nice=False),
                axis=alt.Axis(tickCount=5)),
        color=alt.condition("datum.active < 0", alt.value(colors["under"]),
                            alt.value(colors["portfolio"])),
        tooltip=[alt.Tooltip("label:N", title=name),
                 alt.Tooltip("active:Q", title=f"Portfolio minus index ({unit})",
                             format="+.4f")])]
    if limit is not None:
        layers += _limit_lines([-limit, limit] if limit else [0.0], limit, unit, colors)
    return alt.layer(*layers).properties(height=ROW * len(data) + FRAME)


def issuer_histogram(issuers: pd.DataFrame, limit: float | None, colors: dict) -> alt.LayerChart:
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
        x=alt.X("start:Q", bin="binned", title="Portfolio minus index per issuer (%)",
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


def _limit_lines(places: list[float], limit: float, unit: str, colors: dict) -> list[alt.Chart]:
    data = pd.DataFrame({"place": places, "text": [
        f"limit {p:+g}{'%' if unit == '%' else ''}" if p else "limit 0" for p in places]})
    base = alt.Chart(data).encode(x="place:Q")
    return [
        base.mark_rule(strokeDash=[6, 4], strokeWidth=1.5, color=colors["text"]),
        base.mark_text(baseline="bottom", dy=-4, color=colors["text"], fontSize=11).encode(
            y=alt.value(0), text="text:N")]


def _plain(table: pd.DataFrame, **columns: str) -> pd.DataFrame:
    """Simple column names, because Vega reads dots and brackets in names as paths."""
    return pd.DataFrame({"label": table.iloc[:, 0], **{k: table[c] for k, c in columns.items()}})
