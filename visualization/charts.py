"""Reusable Plotly chart builders with a cohesive dark-navy / neutral SaaS palette."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

NAVY = "#1B365D"
SLATE_BLUE = "#3B6FA0"
TEAL = "#0D9488"
AMBER = "#D97706"
CORAL = "#DC2626"
MUTED = "#64748B"

PUBLICPULSE_PALETTE = [NAVY, SLATE_BLUE, TEAL, "#4F46E5", AMBER, CORAL, "#0284C7", "#475569"]
SENTIMENT_COLORS = {"Positive": TEAL, "Neutral": "#64748B", "Negative": CORAL}


def _apply_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        template="plotly_white",
        height=height,
        margin=dict(l=30, r=20, t=52, b=35),
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E293B", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    return fig


def plot_histogram(df: pd.DataFrame, column: str, bins: int = 30) -> go.Figure:
    fig = px.histogram(
        df.dropna(subset=[column]),
        x=column,
        nbins=bins,
        color_discrete_sequence=[NAVY],
        opacity=0.88,
    )
    fig.update_traces(marker_line_width=0.5, marker_line_color="#FFFFFF")
    return _apply_layout(fig, f"Distribution of {column}")


def plot_boxplot(df: pd.DataFrame, numeric_col: str, group_col: Optional[str] = None) -> go.Figure:
    if group_col and group_col in df.columns:
        fig = px.box(
            df.dropna(subset=[numeric_col, group_col]),
            x=group_col,
            y=numeric_col,
            color=group_col,
            color_discrete_sequence=PUBLICPULSE_PALETTE,
        )
        fig.update_layout(showlegend=False)
        title = f"{numeric_col} by {group_col} (Outliers & Quartiles)"
    else:
        fig = px.box(df.dropna(subset=[numeric_col]), y=numeric_col, color_discrete_sequence=[SLATE_BLUE])
        title = f"Outlier & Quartile Profile: {numeric_col}"
    return _apply_layout(fig, title)


def plot_bar_counts(df_counts: pd.DataFrame, x_col: str, y_col: str, title: str, color: str = NAVY) -> go.Figure:
    fig = px.bar(
        df_counts,
        x=x_col,
        y=y_col,
        color_discrete_sequence=[color],
        text_auto=".3s",
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _apply_layout(fig, title)


def plot_horizontal_bar(
    df_counts: pd.DataFrame,
    label_col: str,
    value_col: str,
    title: str,
    color: str = SLATE_BLUE,
) -> go.Figure:
    ordered = df_counts.sort_values(value_col, ascending=True)
    fig = px.bar(
        ordered,
        x=value_col,
        y=label_col,
        orientation="h",
        color_discrete_sequence=[color],
        text_auto=True,
    )
    return _apply_layout(fig, title, height=max(320, min(560, 32 * len(ordered) + 90)))


def plot_correlation_heatmap(corr_df: pd.DataFrame, title: str = "Correlation Matrix") -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns.tolist(),
            y=corr_df.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale=[[0.0, CORAL], [0.5, "#F8FAFC"], [1.0, NAVY]],
            text=np.round(corr_df.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=11),
            hoverongaps=False,
        )
    )
    return _apply_layout(fig, title, height=440)


def plot_missing_values(df: pd.DataFrame) -> go.Figure:
    miss = df.isna().sum()
    miss = miss[miss > 0].sort_values(ascending=True)
    if miss.empty:
        fig = go.Figure()
        fig.add_annotation(text="No missing values detected.", showarrow=False, font=dict(size=14, color=TEAL))
        return _apply_layout(fig, "Missing Values by Column", height=220)
    miss_pct = (miss / len(df) * 100).round(2)
    miss_df = pd.DataFrame({"Column": miss.index, "Missing %": miss_pct.values, "Count": miss.values})
    fig = px.bar(
        miss_df,
        x="Missing %",
        y="Column",
        orientation="h",
        hover_data=["Count"],
        color_discrete_sequence=[AMBER],
    )
    return _apply_layout(fig, "Missing Values (%) by Column", height=max(260, min(500, 28 * len(miss_df) + 80)))


def plot_time_trend(trend_df: pd.DataFrame, metric_col: Optional[str] = None) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=trend_df["Period"],
            y=trend_df["Responses"],
            name="Responses",
            marker_color="#CBD5E1",
            yaxis="y",
        )
    )
    if metric_col and metric_col in trend_df.columns:
        fig.add_trace(
            go.Scatter(
                x=trend_df["Period"],
                y=trend_df[metric_col],
                name=metric_col,
                mode="lines+markers",
                line=dict(color=NAVY, width=2.5),
                yaxis="y2",
            )
        )
        fig.update_layout(
            yaxis=dict(title="Response Volume"),
            yaxis2=dict(title=metric_col, overlaying="y", side="right", showgrid=False),
        )
    else:
        fig.update_layout(yaxis=dict(title="Response Volume"))
    fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
    return _apply_layout(fig, "Survey Response Trends Over Time")


def plot_sentiment_donut(sentiment_df: pd.DataFrame) -> go.Figure:
    vc = sentiment_df["sentiment"].value_counts().reset_index()
    vc.columns = ["Sentiment", "Count"]
    fig = px.pie(
        vc,
        names="Sentiment",
        values="Count",
        hole=0.52,
        color="Sentiment",
        color_discrete_map=SENTIMENT_COLORS,
    )
    fig.update_traces(textinfo="percent+label")
    return _apply_layout(fig, "Sentiment Distribution")


def plot_confusion_matrix(cm: List[List[int]], labels: List[str]) -> go.Figure:
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            colorscale=[[0, "#F1F5F9"], [1, NAVY]],
            text=cm,
            texttemplate="%{text}",
            showscale=True,
        )
    )
    fig.update_layout(xaxis_title="Predicted Label", yaxis_title="Actual Label")
    return _apply_layout(fig, "Confusion Matrix (Test Split)", height=390)


def plot_segment_comparison(seg_df: pd.DataFrame, group_col: str, metric_col: str) -> go.Figure:
    mean_col = f"Mean {metric_col}"
    ordered = seg_df.sort_values(mean_col, ascending=False)
    fig = px.bar(
        ordered,
        x=group_col,
        y=mean_col,
        color=mean_col,
        color_continuous_scale=[[0, "#94A3B8"], [1, NAVY]],
        text_auto=".2f",
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_layout(fig, f"Average {metric_col} by {group_col}")
