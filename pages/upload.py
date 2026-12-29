"""2. Data Upload, Validation, Profiling & Dataset Management."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.data_loader import (
    dataframe_to_csv_bytes,
    list_excel_sheets,
    load_dataframe_from_path,
    load_sample_dataset,
    load_uploaded_dataset,
)
from core.data_profiler import infer_survey_roles, profile_dataframe
from core.data_validator import validate_dataset
from database.repository import delete_dataset, list_datasets, register_dataset
from utils.helpers import format_bytes
from visualization.dashboard import render_page_header


def _activate_dataset(df: pd.DataFrame, name: str, dataset_id: int | None, is_synthetic: bool = False) -> None:
    st.session_state["raw_df"] = df.copy(deep=True)
    st.session_state["working_df"] = df.copy(deep=True)
    st.session_state["active_dataset_name"] = name
    st.session_state["active_dataset_id"] = dataset_id
    st.session_state["is_synthetic_dataset"] = is_synthetic
    st.session_state["is_cleaned"] = False
    st.session_state["cleaning_summary"] = None
    st.session_state["sentiment_df"] = None
    st.session_state["sentiment_meta"] = None
    st.session_state["survey_roles"] = infer_survey_roles(df)


def render() -> None:
    render_page_header(
        "Upload & Dataset Management",
        "Upload CSV or Excel surveys, validate data quality, inspect profiles, and switch active datasets.",
    )

    tab_upload, tab_sample, tab_history = st.tabs(["Upload File", "Sample Dataset (Synthetic)", "Upload History & Switcher"])

    with tab_upload:
        uploaded = st.file_uploader(
            "Upload CSV or Excel (.xlsx / .xls) survey file",
            type=["csv", "xlsx", "xls"],
            help="Original uploaded files are stored safely and never modified by cleaning operations.",
        )
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            sheet_name = None
            if uploaded.name.lower().endswith((".xlsx", ".xls")):
                try:
                    sheets = list_excel_sheets(raw_bytes)
                    if len(sheets) > 1:
                        sheet_name = st.selectbox("Select Excel Sheet", sheets)
                    else:
                        sheet_name = sheets[0]
                except Exception as exc:
                    st.error(f"Could not inspect Excel sheets: {exc}")

            if st.button("Load & Validate Dataset", type="primary"):
                with st.spinner("Validating, loading, and profiling dataset..."):
                    try:
                        df, meta = load_uploaded_dataset(uploaded.name, raw_bytes, sheet_name=sheet_name)
                        report = validate_dataset(df)
                        roles = infer_survey_roles(df)
                        col_schema = {c.name: c.detected_type for c in report.columns}
                        ds_rec = register_dataset(
                            name=uploaded.name,
                            original_filename=meta.original_filename,
                            stored_path=meta.stored_path,
                            file_extension=meta.file_extension,
                            file_size_bytes=meta.file_size_bytes,
                            content_hash=meta.content_hash,
                            row_count=meta.row_count,
                            column_count=meta.column_count,
                            completeness_pct=report.completeness_pct,
                            duplicate_row_count=report.duplicate_row_count,
                            column_schema=col_schema,
                            survey_role_mapping=roles,
                            is_synthetic=False,
                        )
                        _activate_dataset(df, uploaded.name, ds_rec.id, is_synthetic=False)
                        msg = f"Loaded **{meta.row_count:,} rows × {meta.column_count} columns** ({meta.file_size_human})."
                        if meta.chunked_load:
                            msg += " Processed using chunked CSV reader."
                        st.success(msg)
                    except Exception as exc:
                        st.error(f"Upload failed: {exc}")

    with tab_sample:
        st.markdown(
            "PublicPulse includes a **synthetic** public opinion survey dataset with **10,500+ respondents**, "
            "realistic regional/income/education correlations, free-text feedback, timestamps, and controlled "
            "data quality noise (missing values, duplicates, and outliers) to demonstrate the full workflow."
        )
        c1, c2 = st.columns([1, 2])
        with c1:
            if st.button("Load Synthetic Sample Dataset", type="primary"):
                with st.spinner("Loading synthetic sample dataset..."):
                    df, meta = load_sample_dataset()
                    report = validate_dataset(df)
                    roles = infer_survey_roles(df)
                    ds_rec = register_dataset(
                        name="PublicPulse Synthetic Survey (10.5K)",
                        original_filename=meta.original_filename,
                        stored_path=meta.stored_path,
                        file_extension=meta.file_extension,
                        file_size_bytes=meta.file_size_bytes,
                        content_hash=meta.content_hash,
                        row_count=meta.row_count,
                        column_count=meta.column_count,
                        completeness_pct=report.completeness_pct,
                        duplicate_row_count=report.duplicate_row_count,
                        column_schema={c.name: c.detected_type for c in report.columns},
                        survey_role_mapping=roles,
                        is_synthetic=True,
                    )
                    _activate_dataset(df, "PublicPulse Synthetic Survey (10.5K)", ds_rec.id, is_synthetic=True)
                    st.success(f"Activated synthetic dataset ({meta.row_count:,} rows × {meta.column_count} columns).")
        with c2:
            df_s, _ = load_sample_dataset()
            st.download_button(
                "Download Sample CSV",
                data=dataframe_to_csv_bytes(df_s),
                file_name="publicpulse_sample_survey_synthetic.csv",
                mime="text/csv",
            )

    with tab_history:
        datasets = list_datasets(limit=30)
        if not datasets:
            st.info("No datasets registered in the database yet.")
        else:
            for ds in datasets:
                with st.container(border=True):
                    c1, c2, c3, c4 = st.columns([3, 1.5, 1, 1])
                    c1.markdown(f"**{ds.name}**  \n`{ds.original_filename}` • {format_bytes(ds.file_size_bytes)}")
                    c2.caption(f"{ds.row_count:,} rows × {ds.column_count} cols  \nUploaded: {ds.uploaded_at.strftime('%Y-%m-%d %H:%M')}")
                    if c3.button("Activate", key=f"act_{ds.id}"):
                        try:
                            df_loaded, _ = load_dataframe_from_path(ds.stored_path)
                            _activate_dataset(df_loaded, ds.name, ds.id, is_synthetic=ds.is_synthetic)
                            st.success(f"Activated '{ds.name}'.")
                            st.rerun()
                        except Exception as exc:
                            st.error(f"Could not reload file: {exc}")
                    if c4.button("Delete", key=f"del_{ds.id}"):
                        delete_dataset(ds.id)
                        st.rerun()

    # Active Dataset Preview & Validation Profile
    active_df: pd.DataFrame | None = st.session_state.get("raw_df")
    if active_df is not None and not active_df.empty:
        st.divider()
        st.subheader(f"Active Dataset Validation & Profile: {st.session_state.get('active_dataset_name')}")
        report = validate_dataset(active_df)
        profile = profile_dataframe(active_df)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Rows", f"{report.row_count:,}")
        m2.metric("Columns", f"{report.column_count}")
        m3.metric("Completeness", f"{report.completeness_pct:.2f}%")
        m4.metric("Duplicates", f"{report.duplicate_row_count:,}")

        if report.issues:
            st.markdown("#### Validation Findings")
            for issue in report.issues:
                if issue.severity == "error":
                    st.error(f"**[{issue.category}]** {issue.message}")
                elif issue.severity == "warning":
                    st.warning(f"**[{issue.category}]** {issue.message}")
                else:
                    st.info(f"**[{issue.category}]** {issue.message}")

        st.markdown("#### Column Type Detection & Data Profile")
        st.dataframe(profile["column_table"], use_container_width=True, hide_index=True)

        st.markdown("#### Dataset Preview (First 25 Rows)")
        st.dataframe(active_df.head(25), use_container_width=True)
