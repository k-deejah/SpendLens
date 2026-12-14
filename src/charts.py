"""
SpendLens - Chart helpers
All Plotly figures used by the Streamlit dashboard.
"""

import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

GREEN_DARK = "#1a3a2a"
GREEN_MID  = "#2d6a4f"
GREEN_ACCENT = "#52b788"
GREEN_LIGHT = "#95d5b2"
GREEN_PALE  = "#d8f3dc"
GREY        = "#b7b7b7"
BG          = "#f4f7f4"


def cashflow_bar(cashflow: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=cashflow["week"].astype(str),
        y=cashflow["income"],
        name="Income",
        marker_color=GREEN_ACCENT,
        marker_line_width=0,
    ))
    fig.add_trace(go.Bar(
        x=cashflow["week"].astype(str),
        y=cashflow["expense"],
        name="Expense",
        marker_color=GREEN_PALE,
        marker_line_width=0,
    ))
    fig.update_layout(
        barmode="group",
        plot_bgcolor=BG,
        paper_bgcolor=BG,
        margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", x=1, xanchor="right", y=1.15,
                    font=dict(size=11)),
        xaxis=dict(showgrid=False, tickfont=dict(size=10), tickangle=-30),
        yaxis=dict(showgrid=True, gridcolor="#e0e0e0", tickprefix="$",
                   tickfont=dict(size=10)),
        height=220,
    )
    return fig


def net_worth_donut(breakdown: pd.DataFrame) -> go.Figure:
    top = breakdown.head(4)
    colors = [GREEN_DARK, GREEN_MID, GREEN_ACCENT, GREY]
    fig = go.Figure(go.Pie(
        labels=top["category"],
        values=top["total"],
        hole=0.65,
        marker=dict(colors=colors, line=dict(color=BG, width=2)),
        textinfo="none",
        hovertemplate="%{label}: $%{value:,.0f}<extra></extra>",
    ))
    total = top["total"].sum()
    fig.add_annotation(
        text=f"<b>${total:,.0f}</b>",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=13, color=GREEN_DARK),
    )
    fig.update_layout(
        showlegend=True,
        legend=dict(orientation="v", x=-0.05, y=0.5,
                    font=dict(size=10)),
        plot_bgcolor=BG,
        paper_bgcolor=BG,
        margin=dict(l=0, r=0, t=5, b=5),
        height=200,
    )
    return fig


def mini_sparkline(values: list, color=GREEN_ACCENT) -> go.Figure:
    fig = go.Figure(go.Scatter(
        y=values,
        mode="lines",
        line=dict(color=color, width=2),
        fill="tozeroy",
        fillcolor=f"rgba(82,183,136,0.15)",
    ))
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=0, t=0, b=0),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=50,
        showlegend=False,
    )
    return fig
