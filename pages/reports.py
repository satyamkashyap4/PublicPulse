"""10. Automated PDF Report Generation & Data Exports."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import settings
from core.data_loader import dataframe_to_csv_bytes
from database.repository import list_generated_reports, record_generated_report
from reporting.pdf_generator import generate_pdf_report
from utils.helpers import format_bytes, timestamp_slug
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "Reports & Exports",
        "Generate executive-ready ReportLab PDF reports and export cleaned datasets or analytical summaries.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to generate reports.")
        return

    ds_name = st.session_state.get("active_dataset_name", "Survey Dataset")
    report_title = st.text_input("Report Title", value=f"PublicPulse Report — {ds_name}")

    if st.button("Generate PDF Report", type="primary"):
        with st.spinner("Building PDF report with tables and charts..."):
            filename = f"publicpulse_report_{timestamp_slug()}.pdf"
            out_path = settings.reports_dir / filename
            pdf_bytes, sections = generate_pdf_report(
                df=df,
                dataset_name=ds_name,
                report_title=report_title,
                output_path=out_path,
                cleaning_summary=st.session_state.get("cleaning_summary"),
                sentiment_meta=st.session_state.get("sentiment_meta"),
                stat_notes=st.session_state.get("stat_notes"),
                custom_insights=st.session_state.get("ai_insights_text"),
            )
            st.session_state["last_pdf_bytes"] = pdf_bytes
            st.session_state["last_pdf_name"] = filename

            ds_id = st.session_state.get("active_dataset_id")
            if ds_id is not None:
                record_generated_report(
                    dataset_id=ds_id,
                    report_title=report_title,
                    file_path=str(out_path),
                    file_size_bytes=len(pdf_bytes),
                    sections_included=sections,
                )
            st.success(f"Generated **{filename}** ({format_bytes(len(pdf_bytes))}) with {len(sections)} sections.")

    if st.session_state.get("last_pdf_bytes"):
        st.download_button(
            "Download Generated PDF Report",
            data=st.session_state["last_pdf_bytes"],
            file_name=st.session_state.get("last_pdf_name", "publicpulse_report.pdf"),
            mime="application/pdf",
        )

    st.divider()
    st.subheader("Data Exports")
    c1, c2 = st.columns(2)
    c1.download_button(
        "Export Working Dataset (CSV)",
        data=dataframe_to_csv_bytes(df),
        file_name=f"publicpulse_data_{timestamp_slug()}.csv",
        mime="text/csv",
    )
    sent_df = st.session_state.get("sentiment_df")
    if sent_df is not None and not sent_df.empty:
        c2.download_button(
            "Export Sentiment Results (CSV)",
            data=dataframe_to_csv_bytes(sent_df),
            file_name=f"publicpulse_sentiment_{timestamp_slug()}.csv",
            mime="text/csv",
        )

    reports = list_generated_reports(limit=15)
    if reports:
        st.subheader("Recent Report History")
        for r in reports:
            st.caption(
                f"{r.created_at.strftime('%Y-%m-%d %H:%M')} — **{r.report_title}** "
                f"({format_bytes(r.file_size_bytes)})"
            )
