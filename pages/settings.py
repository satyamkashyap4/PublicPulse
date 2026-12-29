"""11. Settings, Database Status, Security & Environment Overview."""

from __future__ import annotations

import streamlit as st

from config import settings
from database.connection import get_db_status
from database.repository import list_analyses, list_datasets
from visualization.dashboard import render_page_header


def render() -> None:
    render_page_header(
        "Settings & System Status",
        "Inspect database connectivity, environment configuration, security guardrails, and audit activity.",
    )

    db_status = get_db_status()
    c1, c2, c3 = st.columns(3)
    c1.metric("Active DB Backend", db_status["backend"].upper())
    c2.metric("Registered Datasets", str(len(list_datasets(limit=500))))
    c3.metric("Logged Analyses", str(len(list_analyses(limit=500))))

    if db_status["fallback_active"]:
        st.warning(
            "Configured primary database (e.g., PostgreSQL) was unreachable, so PublicPulse automatically "
            "fell back to local SQLite for uninterrupted development."
        )

    st.subheader("Runtime Configuration (Non-Secret)")
    cfg_rows = [
        {"Setting": "Environment", "Value": settings.environment},
        {"Setting": "Max Upload Size", "Value": f"{settings.max_upload_size_mb} MB"},
        {"Setting": "CSV Chunk Size", "Value": f"{settings.chunk_size_rows:,} rows"},
        {"Setting": "Sentiment Model", "Value": settings.sentiment_model_name},
        {"Setting": "LLM API Configured", "Value": "Yes" if settings.llm_api_key else "No (deterministic fallback active)"},
        {"Setting": "Optional Auth Gate", "Value": "Enabled" if settings.auth_enabled else "Disabled"},
    ]
    st.dataframe(cfg_rows, use_container_width=True, hide_index=True)

    st.subheader("Security & Privacy Controls")
    st.markdown(
        "- **No hardcoded secrets:** All API keys and database URLs load from `.env`.\n"
        "- **Raw data immutability:** Cleaning operations always create a deep working copy.\n"
        "- **Parameterized ORM queries:** All database access goes through SQLAlchemy.\n"
        "- **AI privacy guardrail:** External LLM calls receive aggregate statistics only — never raw respondent rows or PII."
    )
