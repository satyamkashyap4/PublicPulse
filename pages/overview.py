"""1. Executive Overview Dashboard."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.descriptive import compute_correlation_matrix
from analytics.survey_analysis import compute_time_trend, segment_summary
from core.data_profiler import infer_survey_roles, profile_dataframe
from visualization.charts import (
    plot_bar_counts,
    plot_correlation_heatmap,
    plot_histogram,
    plot_segment_comparison,
    plot_sentiment_donut,
    plot_time_trend,
)
from visualization.dashboard import render_kpi_card, render_page_header


def render() -> None:
    df: pd.DataFrame | None = st.session_state.get("working_df")
    ds_name: str = st.session_state.get("active_dataset_name", "None")
    is_synth: bool = bool(st.session_state.get("is_synthetic_dataset", False))

    render_page_header(
        "Executive Survey Overview",
        f"Dynamic KPIs, demographic breakdowns, and real-time trends for active dataset: {ds_name}",
        badge="SYNTHETIC SAMPLE" if is_synth else ("CLEANED" if st.session_state.get("is_cleaned") else None),
        is_synthetic=is_synth,
    )

    if df is None or df.empty:
        st.info("No active dataset loaded. Go to **Upload Dataset** to upload a CSV/Excel file or load the bundled 10,500-row synthetic sample.")
        return

    roles = infer_survey_roles(df)
    filtered = df.copy()

    # Interactive dashboard filters
    with st.expander("Interactive Dashboard Filters", expanded=False):
        f_cols = st.columns(3)
        reg_col = roles.get("region")
        gen_col = roles.get("gender")
        edu_col = roles.get("education")

        if reg_col and reg_col in filtered.columns and filtered[reg_col].nunique() <= 30:
            opts = sorted(filtered[reg_col].dropna().astype(str).unique().tolist())
            sel = f_cols[0].multiselect(f"Filter by {reg_col}", opts, default=opts)
            if sel:
                filtered = filtered[filtered[reg_col].astype(str).isin(sel)]
        if gen_col and gen_col in filtered.columns and filtered[gen_col].nunique() <= 15:
            opts = sorted(filtered[gen_col].dropna().astype(str).unique().tolist())
            sel = f_cols[1].multiselect(f"Filter by {gen_col}", opts, default=opts)
            if sel:
                filtered = filtered[filtered[gen_col].astype(str).isin(sel)]
        if edu_col and edu_col in filtered.columns and filtered[edu_col].nunique() <= 20:
            opts = sorted(filtered[edu_col].dropna().astype(str).unique().tolist())
            sel = f_cols[2].multiselect(f"Filter by {edu_col}", opts, default=opts)
            if sel:
                filtered = filtered[filtered[edu_col].astype(str).isin(sel)]

    if filtered.empty:
        st.warning("Current filters return 0 rows. Adjust your filter selections.")
        return

    profile = profile_dataframe(filtered)
    sat_col = roles.get("satisfaction")
    sentiment_df = st.session_state.get("sentiment_df")

    # Dynamic KPI row
    kpi_cols = st.columns(4)
    with kpi_cols[0]:
        render_kpi_card("Total Respondents", f"{len(filtered):,}", f"{profile['column_count']} columns tracked")
    with kpi_cols[1]:
        render_kpi_card(
            "Dataset Completeness",
            f"{profile['completeness_pct']:.1f}%",
            f"{profile['duplicate_rows']:,} exact duplicates",
            accent="#0D9488",
        )
    with kpi_cols[2]:
        if sat_col and sat_col in filtered.columns and pd.api.types.is_numeric_dtype(filtered[sat_col]):
            avg_sat = filtered[sat_col].mean()
            render_kpi_card(
                f"Avg {sat_col}",
                f"{avg_sat:.2f}",
                f"Median: {filtered[sat_col].median():.2f} (n={filtered[sat_col].notna().sum():,})",
                accent="#3B6FA0",
            )
        else:
            render_kpi_card("Numeric Fields", f"{len(profile['numeric_columns'])}", "Map a score column in Survey Insights", accent="#3B6FA0")
    with kpi_cols[3]:
        if sentiment_df is not None and not sentiment_df.empty:
            pos_pct = (sentiment_df["sentiment"] == "Positive").mean() * 100
            render_kpi_card("Positive Sentiment", f"{pos_pct:.1f}%", "From latest Sentiment run (model prediction)", accent="#0D9488")
        else:
            q_count = len([c for c in filtered.columns if c not in (roles.get("respondent_id"), roles.get("timestamp"))])
            render_kpi_card("Analyzable Variables", f"{q_count}", "Run Sentiment tab for polarity %", accent="#D97706")

    st.write("")
    c1, c2 = st.columns(2)

    with c1:
        if sat_col and sat_col in filtered.columns and pd.api.types.is_numeric_dtype(filtered[sat_col]):
            st.plotly_chart(plot_histogram(filtered, sat_col, bins=20), use_container_width=True)
        elif profile["numeric_columns"]:
            st.plotly_chart(plot_histogram(filtered, profile["numeric_columns"][0], bins=20), use_container_width=True)
        else:
            st.info("Upload a dataset with numeric columns to see score distributions.")

    with c2:
        reg_col = roles.get("region") or (profile["categorical_columns"][0] if profile["categorical_columns"] else None)
        if reg_col and sat_col and pd.api.types.is_numeric_dtype(filtered[sat_col]):
            seg = segment_summary(filtered, reg_col, metric_col=sat_col)
            st.plotly_chart(plot_segment_comparison(seg, reg_col, sat_col), use_container_width=True)
        elif reg_col:
            vc = filtered[reg_col].fillna("(Missing)").value_counts().head(10).reset_index()
            vc.columns = [reg_col, "Count"]
            st.plotly_chart(plot_bar_counts(vc, reg_col, "Count", f"Responses by {reg_col}"), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        ts_col = roles.get("timestamp")
        if ts_col and ts_col in filtered.columns:
            trend = compute_time_trend(filtered, ts_col, metric_col=sat_col, freq="ME")
            if not trend.empty:
                m_col = f"Mean {sat_col}" if sat_col and f"Mean {sat_col}" in trend.columns else None
                st.plotly_chart(plot_time_trend(trend, metric_col=m_col), use_container_width=True)
            else:
                st.info("Timestamp column could not be parsed into time buckets.")
        else:
            corr = compute_correlation_matrix(filtered)
            if not corr.empty:
                st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)

    with c4:
        if sentiment_df is not None and not sentiment_df.empty:
            st.plotly_chart(plot_sentiment_donut(sentiment_df), use_container_width=True)
        else:
            corr = compute_correlation_matrix(filtered)
            if not corr.empty:
                st.plotly_chart(plot_correlation_heatmap(corr), use_container_width=True)
            else:
                st.info("At least two numeric columns are required for a correlation heatmap.")
