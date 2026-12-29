"""4. Dynamic Exploratory Data Analysis (EDA)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.descriptive import (
    compute_categorical_frequency,
    compute_correlation_matrix,
    compute_crosstab,
    compute_numeric_summary,
)
from core.data_profiler import profile_dataframe
from visualization.charts import (
    plot_bar_counts,
    plot_boxplot,
    plot_correlation_heatmap,
    plot_histogram,
    plot_missing_values,
)
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "Exploratory Data Analysis",
        "Automated descriptive statistics, distributions, outliers, missingness, correlations, and cross-tabulations.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to begin exploratory analysis.")
        return

    profile = profile_dataframe(df)
    num_cols = profile["numeric_columns"]
    cat_cols = profile["categorical_columns"] + profile["boolean_columns"]

    tab_num, tab_cat, tab_corr, tab_miss, tab_ct = st.tabs(
        ["Numeric Summary", "Categorical Analysis", "Correlations", "Missing Values", "Cross-Tabulation"]
    )

    with tab_num:
        if not num_cols:
            st.info("No numeric columns detected in this dataset.")
        else:
            st.dataframe(compute_numeric_summary(df, num_cols), use_container_width=True, hide_index=True)
            c1, c2 = st.columns([2, 1])
            sel_num = c1.selectbox("Inspect distribution & outliers for:", num_cols)
            bins = c2.slider("Histogram bins", 10, 60, 25)
            p1, p2 = st.columns(2)
            p1.plotly_chart(plot_histogram(df, sel_num, bins=bins), use_container_width=True)
            grp_opt = st.selectbox("Optional grouping variable for boxplot", ["(None)"] + cat_cols)
            p2.plotly_chart(
                plot_boxplot(df, sel_num, None if grp_opt == "(None)" else grp_opt),
                use_container_width=True,
            )

    with tab_cat:
        if not cat_cols:
            st.info("No categorical columns detected in this dataset.")
        else:
            sel_cat = st.selectbox("Select categorical variable", cat_cols)
            top_n = st.slider("Top categories to display", 5, 30, 12)
            freq_df = compute_categorical_frequency(df, sel_cat, top_n=top_n)
            c1, c2 = st.columns([1.1, 1.3])
            c1.dataframe(freq_df, use_container_width=True, hide_index=True)
            c2.plotly_chart(plot_bar_counts(freq_df, "Category", "Count", f"Frequency of {sel_cat}"), use_container_width=True)

    with tab_corr:
        method = st.radio("Correlation method", ["pearson", "spearman"], horizontal=True)
        corr_df = compute_correlation_matrix(df, method=method)
        if corr_df.empty:
            st.info("Need at least two non-constant numeric columns for correlation analysis.")
        else:
            st.plotly_chart(plot_correlation_heatmap(corr_df, f"{method.title()} Correlation Matrix"), use_container_width=True)
            st.dataframe(corr_df, use_container_width=True)

    with tab_miss:
        st.plotly_chart(plot_missing_values(df), use_container_width=True)
        miss_tbl = profile["column_table"][["Column", "Detected Type", "Non-Null", "Missing", "Missing %"]].sort_values(
            "Missing %", ascending=False
        )
        st.dataframe(miss_tbl, use_container_width=True, hide_index=True)

    with tab_ct:
        if len(cat_cols) < 2:
            st.info("Need at least two categorical columns for cross-tabulation.")
        else:
            c1, c2, c3 = st.columns(3)
            r_col = c1.selectbox("Row variable", cat_cols, index=0)
            c_col = c2.selectbox("Column variable", [c for c in cat_cols if c != r_col], index=0)
            norm = c3.selectbox("Normalization", ["None (Counts)", "Row % (index)", "Column % (columns)", "Total % (all)"])
            norm_map = {"None (Counts)": None, "Row % (index)": "index", "Column % (columns)": "columns", "Total % (all)": "all"}
            ct = compute_crosstab(df, r_col, c_col, normalize=norm_map[norm])
            st.dataframe(ct, use_container_width=True)
