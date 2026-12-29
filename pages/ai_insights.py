"""9. AI-Assisted Analytical Insights (PII-Free Aggregate Only)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.insights import generate_ai_insights
from config import settings
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "AI-Assisted Insights",
        "Plain-English interpretation grounded strictly in calculated aggregate statistics. Zero raw respondent data or PII leaves the app.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to generate analytical insights.")
        return

    if settings.llm_api_key:
        st.success(f"External LLM API configured (`{settings.llm_model}`). Only aggregate statistics will be sent.")
    else:
        st.info(
            "No `OPENAI_API_KEY` is configured in `.env`. PublicPulse will use its built-in "
            "**deterministic statistical summary engine** (100% local, zero invented numbers)."
        )

    focus = st.text_area(
        "Optional analyst focus prompt",
        placeholder="e.g., Highlight regional satisfaction gaps, executive risks, and follow-up survey questions.",
        height=85,
    )

    if st.button("Generate Insights", type="primary"):
        with st.spinner("Computing aggregate statistical digest and generating narrative..."):
            narrative, source_label, digest = generate_ai_insights(df, focus_prompt=focus)
            st.session_state["ai_insights_text"] = narrative
            st.session_state["ai_insights_source"] = source_label
            st.session_state["ai_insights_digest"] = digest

    narrative = st.session_state.get("ai_insights_text")
    if narrative:
        st.caption(f"**Source:** {st.session_state.get('ai_insights_source')}")
        st.markdown(narrative)

        with st.expander("View Exact Aggregate JSON Sent / Used (Privacy Verification)"):
            st.json(st.session_state.get("ai_insights_digest", {}))
