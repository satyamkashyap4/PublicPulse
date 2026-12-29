"""3. Automated Data Cleaning (Immutable Raw Copy)."""

from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from core.data_cleaner import CleaningConfig, clean_dataset
from core.data_loader import dataframe_to_csv_bytes
from database.repository import list_cleaning_operations, log_cleaning_operation
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "Automated Data Cleaning",
        "Configure cleaning rules on a working copy. Your original uploaded dataset is never modified.",
    )

    raw_df: pd.DataFrame | None = st.session_state.get("raw_df")
    if raw_df is None or raw_df.empty:
        st.info("Upload or load a dataset first in **Upload Dataset**.")
        return

    num_cols = [c for c in raw_df.columns if pd.api.types.is_numeric_dtype(raw_df[c]) and not pd.api.types.is_bool_dtype(raw_df[c])]
    age_candidates = [c for c in num_cols if "age" in c.lower()]

    with st.form("cleaning_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Structure & Duplicates")
            drop_dups = st.checkbox("Remove exact duplicate rows", value=True)
            drop_empty_cols = st.checkbox("Drop completely empty columns", value=False)
            replace_inf = st.checkbox("Replace infinite numeric values with NaN", value=True)
            text_case = st.selectbox(
                "Normalize text whitespace & case (short categorical fields)",
                ["none", "strip", "title", "lower"],
                index=1,
            )

        with c2:
            st.markdown("##### Missing-Value Treatment")
            miss_num = st.selectbox(
                "Numeric columns strategy",
                ["none", "median", "mean", "zero", "drop_rows"],
                index=1,
            )
            miss_cat = st.selectbox(
                "Categorical / text columns strategy",
                ["none", "mode", "constant", "drop_rows"],
                index=2,
            )
            const_val = st.text_input("Constant fill value (when strategy = constant)", value="Unknown")

        st.markdown("##### Outliers & Range Validation")
        o1, o2, o3, o4 = st.columns(4)
        outlier_method = o1.selectbox("Outlier method", ["none", "iqr", "zscore"], index=1)
        outlier_action = o2.selectbox("Outlier action", ["flag", "cap", "remove"], index=0)
        outlier_thresh = o3.number_input("Threshold (1.5 IQR / 3.0 Z)", value=1.5 if outlier_method == "iqr" else 3.0, min_value=0.5, step=0.5)
        outlier_cols = o4.multiselect("Numeric columns for outliers", num_cols, default=num_cols[:2])

        age_col_sel = None
        if age_candidates:
            if st.checkbox(f"Validate realistic age range on '{age_candidates[0]}' (13–110)", value=True):
                age_col_sel = age_candidates[0]

        submitted = st.form_submit_button("Preview & Apply Cleaning", type="primary")

    if submitted:
        cfg = CleaningConfig(
            drop_duplicates=drop_dups,
            drop_empty_columns=drop_empty_cols,
            missing_numeric_strategy=miss_num,
            missing_categorical_strategy=miss_cat,
            missing_constant_value=const_val,
            normalize_text_case=text_case,
            outlier_method=outlier_method,
            outlier_action=outlier_action,
            outlier_threshold=float(outlier_thresh),
            outlier_columns=outlier_cols,
            replace_inf_with_nan=replace_inf,
            age_bounds_column=age_col_sel,
        )
        with st.spinner("Cleaning working copy..."):
            cleaned_df, summary = clean_dataset(raw_df, cfg)
            st.session_state["working_df"] = cleaned_df
            st.session_state["is_cleaned"] = True
            st.session_state["cleaning_summary"] = summary

            ds_id = st.session_state.get("active_dataset_id")
            if ds_id is not None:
                log_cleaning_operation(
                    dataset_id=ds_id,
                    config_dict=asdict(cfg),
                    summary_dict=asdict(summary),
                    rows_before=summary.rows_before,
                    rows_after=summary.rows_after,
                    completeness_before=summary.completeness_before,
                    completeness_after=summary.completeness_after,
                )
        st.success("Cleaning complete! Working dataset updated while original remains untouched.")

    col_reset, col_dl = st.columns([1, 3])
    if col_reset.button("Revert to Original Raw Dataset"):
        st.session_state["working_df"] = raw_df.copy(deep=True)
        st.session_state["is_cleaned"] = False
        st.session_state["cleaning_summary"] = None
        st.info("Reverted working dataset to the unmodified original upload.")

    summary = st.session_state.get("cleaning_summary")
    working_df: pd.DataFrame = st.session_state.get("working_df", raw_df)
    if summary is not None:
        st.subheader("Before vs. After Data Quality Comparison")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{summary.rows_after:,}", delta=f"{summary.rows_after - summary.rows_before:+,}")
        m2.metric("Missing Cells", f"{summary.missing_after:,}", delta=f"{summary.missing_after - summary.missing_before:+,}", delta_color="inverse")
        m3.metric("Completeness", f"{summary.completeness_after:.2f}%", delta=f"{summary.completeness_after - summary.completeness_before:+.2f}%")
        m4.metric("Duplicates", f"{summary.duplicates_after:,}", delta=f"{summary.duplicates_after - summary.duplicates_before:+,}", delta_color="inverse")

        st.markdown("#### Operations Applied")
        for op in summary.operations_applied:
            st.markdown(f"- {op}")

    st.download_button(
        "Download Cleaned Dataset (CSV)",
        data=dataframe_to_csv_bytes(working_df),
        file_name=f"cleaned_{st.session_state.get('active_dataset_name', 'dataset').replace(' ', '_')}.csv",
        mime="text/csv",
    )

    st.subheader("Working Dataset Preview (First 20 Rows)")
    st.dataframe(working_df.head(20), use_container_width=True)

    ds_id = st.session_state.get("active_dataset_id")
    if ds_id is not None:
        history = list_cleaning_operations(ds_id, limit=5)
        if history:
            with st.expander("Recent Cleaning Audit Log (Database)"):
                for h in history:
                    st.caption(
                        f"{h.created_at.strftime('%Y-%m-%d %H:%M')} — Rows: {h.rows_before:,} → {h.rows_after:,} | "
                        f"Completeness: {h.completeness_before:.2f}% → {h.completeness_after:.2f}%"
                    )
