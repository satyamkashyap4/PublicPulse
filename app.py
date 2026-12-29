"""PublicPulse — Public Opinion & Survey Intelligence Platform (Main Entry Point)."""

from __future__ import annotations

import streamlit as st

from config import settings
from core.data_loader import load_sample_dataset
from core.data_profiler import infer_survey_roles
from database.connection import init_database
from pages import (
    ai_insights,
    cleaning,
    eda,
    overview,
    predictive_analytics,
    reports,
    sentiment,
    settings as settings_page,
    statistics,
    survey_analysis,
    upload,
)
from visualization.dashboard import inject_custom_css

st.set_page_config(
    page_title=f"{settings.app_name} — Survey Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS = {
    "Overview": overview.render,
    "Upload Dataset": upload.render,
    "Data Cleaning": cleaning.render,
    "Exploratory Analysis": eda.render,
    "Statistical Analysis": statistics.render,
    "Survey Insights": survey_analysis.render,
    "Sentiment Analysis": sentiment.render,
    "Predictive Analytics": predictive_analytics.render,
    "AI Insights": ai_insights.render,
    "Reports": reports.render,
    "Settings": settings_page.render,
}


def _bootstrap_session() -> None:
    """Initialize DB and preload synthetic sample dataset on first launch for instant exploration."""
    if not st.session_state.get("db_initialized"):
        init_database()
        st.session_state["db_initialized"] = True

    if "working_df" not in st.session_state:
        try:
            df, _ = load_sample_dataset()
            st.session_state["raw_df"] = df.copy(deep=True)
            st.session_state["working_df"] = df.copy(deep=True)
            st.session_state["active_dataset_name"] = "PublicPulse Synthetic Survey (10.5K)"
            st.session_state["active_dataset_id"] = None
            st.session_state["is_synthetic_dataset"] = True
            st.session_state["is_cleaned"] = False
            st.session_state["survey_roles"] = infer_survey_roles(df)
        except Exception:
            st.session_state["working_df"] = None


def main() -> None:
    inject_custom_css()
    _bootstrap_session()

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 0.8rem 0; border-bottom: 1px solid rgba(255,255,255,0.12); margin-bottom: 0.8rem;">
                <div style="font-size: 1.35rem; font-weight: 700; letter-spacing: -0.02em; color: #FFFFFF;">PublicPulse</div>
                <div style="font-size: 0.78rem; color: #94A3B8;">Survey Intelligence Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        selected_page = st.radio(
            "Navigation",
            list(NAV_ITEMS.keys()),
            label_visibility="collapsed",
        )

        st.markdown("---")
        ds_name = st.session_state.get("active_dataset_name", "No dataset")
        df = st.session_state.get("working_df")
        row_info = f"{len(df):,} rows × {len(df.columns)} cols" if df is not None else "Empty"
        st.caption(f"**Active Dataset**\n{ds_name}\n\n{row_info}")
        if st.session_state.get("is_synthetic_dataset"):
            st.caption("Dataset labeled **SYNTHETIC**.")

    NAV_ITEMS[selected_page]()


if __name__ == "__main__":
    main()
