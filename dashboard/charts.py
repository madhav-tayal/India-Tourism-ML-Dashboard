"""Plotly helpers.

All the chart styling lives here so the pages stay readable and every figure
comes out looking like it belongs to the same dashboard.

Two conventions worth knowing:
  * footfall is plotted in lakh and revenue in INR crore, because those are
    the units these numbers actually get quoted in over here
  * a chart never shows more than a handful of states at once - past that the
    colours stop being distinguishable, so the tail gets folded into "Other"
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# Colour-blind safe categorical order, checked with a contrast/CVD validator.
# Don't reorder it casually, the sequence is what keeps neighbouring series
# apart for red-green and blue-yellow vision.
SERIES = [
    "#2a78d6",  # blue
    "#eb6834",  # orange
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#e87ba4",  # magenta
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
]
OTHER = "#8f8e88"
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

INK_SOFT = "#52514e"
GRID = "#e6e5e0"
SURFACE = "#fcfcfb"

LAKH = 100_000
MONTH_SHORT = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
               "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def colour_map(names):
    """Fixed colours for a set of states, assigned alphabetically."""
    return {name: SERIES[i % len(SERIES)] for i, name in enumerate(sorted(names))}


def style(fig, height=380, legend=True, y_title=None, x_title=None):
    """Shared look: no chrome, soft horizontal grid, legend on top."""
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", size=13, color=INK_SOFT),
        hoverlabel=dict(bgcolor="white", font_size=13, bordercolor=GRID),
        showlegend=legend,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, x=0,
            title_text="", bgcolor="rgba(0,0,0,0)",
        ),
    )
    fig.update_xaxes(
        showgrid=False, zeroline=False, linecolor=GRID, ticks="outside",
        tickcolor=GRID, title_text=x_title, title_font=dict(size=12),
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=GRID, gridwidth=1, zeroline=False,
        linecolor="rgba(0,0,0,0)", title_text=y_title, title_font=dict(size=12),
    )
    return fig


def _month_axis(fig):
    fig.update_xaxes(tickmode="array", tickvals=list(range(1, 13)), ticktext=MONTH_SHORT)
    return fig


def top_states_plus_other(df, states, limit=6):
    """Keep the biggest few states as themselves, bundle the rest as Other."""
    subset = df[df["state"].isin(states)].copy()
    if subset["state"].nunique() <= limit:
        return subset, []

    ranked = subset.groupby("state")["total_tourists"].sum().sort_values(ascending=False)
    keep = list(ranked.head(limit).index)
    folded = [s for s in ranked.index if s not in keep]
    subset["state"] = subset["state"].where(subset["state"].isin(keep), "Other")
    return subset, folded


def monthly_trend(df, states):
    """Footfall by month, one line per state."""
    subset, folded = top_states_plus_other(df, states)
    grouped = subset.groupby(["state", "month_num"], as_index=False)["total_tourists"].sum()
    grouped["visitors_lakh"] = grouped["total_tourists"] / LAKH

    colours = colour_map([s for s in grouped["state"].unique() if s != "Other"])
    colours["Other"] = OTHER

    fig = px.line(
        grouped.sort_values("month_num"),
        x="month_num", y="visitors_lakh", color="state",
        color_discrete_map=colours, markers=True,
    )
    fig.update_traces(
        line_width=2,
        marker=dict(size=8, line=dict(width=2, color=SURFACE)),
        hovertemplate="%{fullData.name}: %{y:.1f} lakh<extra></extra>",
    )
    fig.update_layout(hovermode="x unified")
    return style(_month_axis(fig), y_title="Visitors (lakh)"), folded


def domestic_vs_foreign(df):
    """Stacked bars - where the visitors came from, month by month."""
    grouped = (
        df.groupby("month_num", as_index=False)[["domestic_tourists", "foreign_tourists"]]
        .sum()
        .sort_values("month_num")
    )
    fig = go.Figure()
    fig.add_bar(
        x=grouped["month_num"], y=grouped["domestic_tourists"] / LAKH,
        name="Domestic", marker_color=SERIES[0],
        marker_line=dict(width=2, color=SURFACE),
        hovertemplate="Domestic: %{y:,.1f} lakh<extra></extra>",
    )
    fig.add_bar(
        x=grouped["month_num"], y=grouped["foreign_tourists"] / LAKH,
        name="Foreign", marker_color=SERIES[1],
        marker_line=dict(width=2, color=SURFACE),
        hovertemplate="Foreign: %{y:,.2f} lakh<extra></extra>",
    )
    fig.update_layout(
        barmode="stack", hovermode="x unified", bargap=0.35, legend_traceorder="normal"
    )
    return style(_month_axis(fig), y_title="Visitors (lakh)")


def revenue_by_month(df):
    grouped = (
        df.groupby("month_num", as_index=False)["tourism_revenue_inr_crore"]
        .sum()
        .sort_values("month_num")
    )
    fig = go.Figure(
        go.Bar(
            x=grouped["month_num"],
            y=grouped["tourism_revenue_inr_crore"],
            marker_color=SERIES[0],
            marker_line=dict(width=2, color=SURFACE),
            text=grouped["tourism_revenue_inr_crore"],
            texttemplate="%{text:,.0f}",
            textposition="outside",
            textfont=dict(color=INK_SOFT, size=11),
            cliponaxis=False,
            hovertemplate="Rs %{y:,.0f} crore<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.35)
    return style(_month_axis(fig), legend=False, y_title="Revenue (Rs crore)")


def purpose_split(df):
    grouped = (
        df.groupby("purpose_of_visit", as_index=False)["total_tourists"]
        .sum()
        .sort_values("total_tourists", ascending=False)
    )
    fig = go.Figure(
        go.Pie(
            labels=grouped["purpose_of_visit"],
            values=grouped["total_tourists"],
            hole=0.58,
            sort=False,
            marker=dict(colors=SERIES[: len(grouped)], line=dict(color=SURFACE, width=2)),
            textinfo="label+percent",
            textfont=dict(size=12),
            hovertemplate="%{label}<br>%{value:,.0f} visitors (%{percent})<extra></extra>",
        )
    )
    return style(fig, legend=False)


def ranking_bar(series, value_label, colour=None, fmt="{:,.1f}"):
    """Horizontal bars, biggest on top, value printed on every bar."""
    data = series.sort_values(ascending=True)
    fig = go.Figure(
        go.Bar(
            x=data.values,
            y=data.index,
            orientation="h",
            marker_color=colour or SERIES[0],
            marker_line=dict(width=2, color=SURFACE),
            text=[fmt.format(v) for v in data.values],
            textposition="outside",
            textfont=dict(color=INK_SOFT, size=11),
            cliponaxis=False,
            hovertemplate="%{y}: %{x:,.1f}<extra></extra>",
        )
    )
    fig.update_layout(bargap=0.3)
    return style(fig, height=max(300, 30 * len(data)), legend=False, x_title=value_label)


def indexed_compare(df, states):
    """Each state indexed to its own average month, so a small state and a big
    one can be read off the same axis."""
    subset = df[df["state"].isin(states)]
    grouped = subset.groupby(["state", "month_num"], as_index=False)["total_tourists"].sum()
    grouped["idx"] = (
        grouped["total_tourists"]
        / grouped.groupby("state")["total_tourists"].transform("mean")
        * 100
    )

    fig = px.line(
        grouped.sort_values("month_num"),
        x="month_num", y="idx", color="state",
        color_discrete_map=colour_map(states), markers=True,
    )
    fig.update_traces(
        line_width=2,
        marker=dict(size=8, line=dict(width=2, color=SURFACE)),
        hovertemplate="%{fullData.name}: %{y:.0f}<extra></extra>",
    )
    fig.add_hline(y=100, line_dash="dot", line_color=INK_SOFT, opacity=0.4)
    fig.update_layout(hovermode="x unified")
    return style(_month_axis(fig), y_title="Index (100 = that state's average month)")


def seasonality_heatmap(df, states):
    """The state x month grid - dark cell means a busy month."""
    subset = df[df["state"].isin(states)]
    grid = subset.pivot_table(
        index="state", columns="month_num", values="footfall_index", aggfunc="mean"
    ).sort_index(ascending=False)

    fig = go.Figure(
        go.Heatmap(
            z=grid.values,
            x=[MONTH_SHORT[m - 1] for m in grid.columns],
            y=list(grid.index),
            colorscale=[[i / (len(BLUE_RAMP) - 1), c] for i, c in enumerate(BLUE_RAMP)],
            xgap=2, ygap=2,
            colorbar=dict(title="Index", thickness=12, outlinewidth=0),
            hovertemplate="%{y}, %{x}<br>index %{z:.0f}<extra></extra>",
        )
    )
    return style(fig, height=max(320, 26 * len(grid)), legend=False)


def forecast_lines(frame, value_col, y_title, unit=""):
    """Solid line for the year we have, dashed for the projection."""
    actual = frame[frame["period"] == "Actual"]
    projected = frame[frame["period"] == "Projected"]

    fig = go.Figure()
    fig.add_scatter(
        x=actual["step"], y=actual[value_col], name="Recorded",
        mode="lines+markers", line=dict(color=SERIES[0], width=2),
        marker=dict(size=8, line=dict(width=2, color=SURFACE)),
        customdata=actual["month"],
        hovertemplate="%{customdata}: %{y:,.1f}" + unit + "<extra></extra>",
    )
    # stitch the projection onto the last real point so the line has no gap
    bridge = pd.concat([actual.tail(1), projected])
    fig.add_scatter(
        x=bridge["step"], y=bridge[value_col], name="Projected",
        mode="lines+markers", line=dict(color=SERIES[1], width=2, dash="dash"),
        marker=dict(size=8, symbol="circle-open", line=dict(width=2)),
        customdata=bridge["month"],
        hovertemplate="%{customdata}: %{y:,.1f}" + unit + " (projected)<extra></extra>",
    )

    ticks = frame["step"].tolist()[::2]
    labels = [str(frame.loc[frame["step"] == t, "month"].iloc[0])[:3] for t in ticks]
    fig.update_xaxes(tickmode="array", tickvals=ticks, ticktext=labels)
    return style(fig, y_title=y_title)
