"""Apple Health–style charts: a smooth monotone line over a soft
gradient-fill area, thin borderless axes, and a hairline grid — built on
Altair (bundled with Streamlit, no extra dependency) in place of the
bare default `st.line_chart` look.
"""
from __future__ import annotations

import altair as alt
import pandas as pd

FONT = '-apple-system, BlinkMacSystemFont, "SF Pro Display", "Helvetica Neue", Arial, sans-serif'
AXIS_LABEL_COLOR = "#6E6E73"


def _rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _gradient_fill(hex_color: str) -> alt.Gradient:
    return alt.Gradient(
        gradient="linear",
        stops=[
            alt.GradientStop(color=_rgba(hex_color, 0.32), offset=0),
            alt.GradientStop(color=_rgba(hex_color, 0.01), offset=1),
        ],
        x1=1, x2=1, y1=1, y2=0,
    )


def legend_row(series: list[dict]) -> None:
    import streamlit as st

    dots = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:6px;margin-right:16px;font-size:0.8rem;color:#6E6E73;">'
        f'<span style="width:8px;height:8px;border-radius:50%;background:{s["color"]};"></span>{s["label"]}</span>'
        for s in series
    )
    st.markdown(f'<div style="margin-bottom:4px;">{dots}</div>', unsafe_allow_html=True)


def apple_area_chart(df: pd.DataFrame, x_col: str, series: list[dict], height: int = 260, temporal: bool = True):
    """`series`: list of {"col", "color", "label"} dicts, one per line."""
    x_type = "T" if temporal else "O"
    layers = []
    for s in series:
        data = df[[x_col, s["col"]]].rename(columns={s["col"]: "value"}).dropna()
        base = alt.Chart(data).encode(
            x=alt.X(
                f"{x_col}:{x_type}", title=None,
                axis=alt.Axis(grid=False, domain=False, tickCount=5, labelColor=AXIS_LABEL_COLOR, labelFontSize=11, labelFont=FONT),
            )
        )
        area = base.mark_area(interpolate="monotone", line=False, color=_gradient_fill(s["color"])).encode(
            y=alt.Y(
                "value:Q", title=None,
                axis=alt.Axis(grid=True, gridColor="rgba(0,0,0,0.06)", gridDash=[2, 3], domain=False, labelColor=AXIS_LABEL_COLOR, labelFontSize=11, labelFont=FONT),
            )
        )
        line = base.mark_line(interpolate="monotone", color=s["color"], strokeWidth=2.4).encode(y="value:Q")
        hover = base.mark_circle(color=s["color"], size=38, opacity=0).encode(
            y="value:Q",
            tooltip=[alt.Tooltip(f"{x_col}:{x_type}", title="Date"), alt.Tooltip("value:Q", title=s["label"], format=".1f")],
        )
        layers += [area, line, hover]

    chart = (
        alt.layer(*layers)
        .resolve_scale(y="shared")
        .properties(height=height)
        .configure_view(strokeWidth=0)
        .configure(font=FONT)
    )
    legend_row(series)
    return chart


def apple_forecast_chart(history: pd.Series, forecasts: dict[str, list[float]], best_method: str, height: int = 280):
    """History as a solid line; each forecast method as a dashed
    continuation, with the ensemble winner highlighted in the accent color.
    """
    hist_df = pd.DataFrame({"date": pd.DatetimeIndex(history.index), "value": history.values})

    future_idx = pd.date_range(history.index.max(), periods=len(next(iter(forecasts.values()))) + 1, freq="D")[1:]
    frames = [hist_df[["date", "value"]].assign(series="History")]
    for name, values in forecasts.items():
        label = "Forecast · " + name.replace("_", " ").title()
        frames.append(pd.DataFrame({"date": future_idx, "value": values, "series": label}))
    long_df = pd.concat(frames, ignore_index=True)

    palette = {"History": "#1D1D1F"}
    accent_cycle = ["#0066CC", "#2FA84F", "#FF9500"]
    i = 0
    for name in forecasts:
        label = "Forecast · " + name.replace("_", " ").title()
        palette[label] = "#0066CC" if name == best_method else accent_cycle[(i + 1) % len(accent_cycle)]
        i += 1

    color_scale = alt.Scale(domain=list(palette.keys()), range=list(palette.values()))
    base = alt.Chart(long_df).encode(
        x=alt.X("date:T", title=None, axis=alt.Axis(grid=False, domain=False, labelColor=AXIS_LABEL_COLOR, labelFontSize=11, labelFont=FONT)),
        y=alt.Y("value:Q", title=None, axis=alt.Axis(grid=True, gridColor="rgba(0,0,0,0.06)", domain=False, labelColor=AXIS_LABEL_COLOR, labelFontSize=11, labelFont=FONT)),
        color=alt.Color("series:N", scale=color_scale, legend=alt.Legend(title=None, orient="top", labelFontSize=11, labelFont=FONT)),
        strokeDash=alt.condition(alt.datum.series == "History", alt.value([1, 0]), alt.value([5, 4])),
    )
    line = base.mark_line(interpolate="monotone", strokeWidth=2.3)
    chart = line.properties(height=height).configure_view(strokeWidth=0).configure(font=FONT)
    return chart
