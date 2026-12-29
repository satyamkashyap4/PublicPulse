"""6. Survey-Specific Analytics with Flexible Column Mapping."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.descriptive import compute_crosstab
from analytics.survey_analysis import (
    analyze_likert_column,
    compute_age_group_comparison,
    compute_multiselect_distribution,
    compute_time_trend,
    segment_summary,
)
from core.data_profiler import infer_survey_roles, profile_dataframe
from visualization.charts import (
    plot_bar_counts,
    plot_horizontal_bar,
    plot_segment_comparison,
    plot_time_trend,
)
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "Survey-Specific Analytics",
        "Demographic segmentation, Likert scale distributions, multi-select priorities, and longitudinal response trends.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to explore survey-specific analytics.")
        return

    profile = profile_dataframe(df)
    inferred = infer_survey_roles(df)
    all_cols = ["(None)"] + list(df.columns)
    num_opts = ["(None)"] + profile["numeric_columns"]

    with st.expander("Flexible Column Role Mapping", expanded=False):
        c1, c2, c3 = st.columns(3)
        metric_col = c1.selectbox(
            "Primary satisfaction / score column",
            num_opts,
            index=num_opts.index(inferred["satisfaction"]) if inferred.get("satisfaction") in num_opts else 0,
        )
        age_col = c2.selectbox(
            "Age column",
            all_cols,
            index=all_cols.index(inferred["age"]) if inferred.get("age") in all_cols else 0,
        )
        time_col = c3.selectbox(
            "Timestamp column",
            all_cols,
            index=all_cols.index(inferred["timestamp"]) if inferred.get("timestamp") in all_cols else 0,
        )

    metric = None if metric_col == "(None)" else metric_col
    cat_cols = profile["categorical_columns"] + profile["boolean_columns"]

    t_seg, t_age, t_likert, t_multi, t_time = st.tabs(
        ["Demographic Segmentation", "Age-Group Comparison", "Likert Analysis", "Multi-Select Responses", "Trends Over Time"]
    )

    with t_seg:
        if not cat_cols:
            st.info("No categorical demographic columns detected.")
        else:
            default_grp = inferred.get("region") if inferred.get("region") in cat_cols else cat_cols[0]
            grp_col = st.selectbox("Segment respondents by", cat_cols, index=cat_cols.index(default_grp))
            seg_df = segment_summary(df, grp_col, metric_col=metric)
            st.dataframe(seg_df, use_container_width=True, hide_index=True)
            if metric and f"Mean {metric}" in seg_df.columns:
                st.plotly_chart(plot_segment_comparison(seg_df, grp_col, metric), use_container_width=True)
            else:
                st.plotly_chart(plot_bar_counts(seg_df, grp_col, "Respondents", f"Respondents by {grp_col}"), use_container_width=True)

            if len(cat_cols) >= 2:
                st.markdown("#### Quick Demographic Cross-Tabulation (%)")
                second = st.selectbox("Cross-tabulate with", [c for c in cat_cols if c != grp_col])
                st.dataframe(compute_crosstab(df, grp_col, second, normalize="index"), use_container_width=True)

    with t_age:
        if age_col == "(None)":
            st.info("Map an Age column above to compare results across age groups (18-24, 25-34, ...).")
        else:
            age_df = compute_age_group_comparison(df, age_col, metric_col=metric)
            if age_df.empty:
                st.warning("Could not parse numeric age values from the selected column.")
            else:
                st.dataframe(age_df, use_container_width=True, hide_index=True)
                if metric and f"Mean {metric}" in age_df.columns:
                    st.plotly_chart(plot_segment_comparison(age_df, "Age Group", metric), use_container_width=True)
                else:
                    st.plotly_chart(plot_bar_counts(age_df, "Age Group", "Respondents", "Respondents by Age Group"), use_container_width=True)

    with t_likert:
        if not cat_cols:
            st.info("No categorical / Likert columns available.")
        else:
            likert_guess = next((c for c in cat_cols if "likert" in c.lower() or "opinion" in c.lower()), cat_cols[0])
            l_col = st.selectbox("Select Likert / opinion question", cat_cols, index=cat_cols.index(likert_guess))
            l_df = analyze_likert_column(df, l_col)
            c1, c2 = st.columns([1, 1.4])
            c1.dataframe(l_df, use_container_width=True, hide_index=True)
            if not l_df.empty:
                c2.plotly_chart(plot_bar_counts(l_df, "Response", "Percentage (%)", f"Response Distribution: {l_col}"), use_container_width=True)

    with t_multi:
        ms_candidates = [c for c in df.columns if df[c].dropna().astype(str).str.contains(";").any()]
        sel_opts = ms_candidates if ms_candidates else list(df.columns)
        ms_col = st.selectbox("Multi-select column", sel_opts)
        delim = st.text_input("Delimiter", value=";", max_chars=3)
        ms_df = compute_multiselect_distribution(df, ms_col, delimiter=delim or ";")
        if ms_df.empty:
            st.info("No delimited multi-select options found.")
        else:
            st.dataframe(ms_df, use_container_width=True, hide_index=True)
            st.plotly_chart(plot_horizontal_bar(ms_df.head(15), "Option", "% of Respondents", f"Multi-Select Share: {ms_col}"), use_container_width=True)

    with t_time:
        if time_col == "(None)":
            st.info("Map a Timestamp column above to view response trends over time.")
        else:
            freq_lbl = st.selectbox("Time aggregation", ["Monthly", "Weekly", "Quarterly"])
            freq_map = {"Monthly": "ME", "Weekly": "W", "Quarterly": "QE"}
            trend = compute_time_trend(df, time_col, metric_col=metric, freq=freq_map[freq_lbl])
            if trend.empty:
                st.warning("Could not parse valid dates from the selected timestamp column.")
            else:
                m_col = f"Mean {metric}" if metric and f"Mean {metric}" in trend.columns else None
                st.plotly_chart(plot_time_trend(trend, metric_col=m_col), use_container_width=True)
                st.dataframe(trend, use_container_width=True, hide_index=True)
