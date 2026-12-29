"""7. Sentiment Analysis for Free-Text Survey Feedback."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from analytics.sentiment_analysis import (
    analyze_sentiment_series,
    extract_theme_sentiment,
    extract_top_keywords,
)
from core.data_profiler import infer_survey_roles, profile_dataframe
from visualization.charts import plot_horizontal_bar, plot_sentiment_donut
from visualization.dashboard import render_kpi_card, render_page_header


def render() -> None:
    render_page_header(
        "Sentiment Analysis (NLP)",
        "Classify open-ended survey feedback into Positive, Neutral, and Negative with themes, keywords, and demographic splits.",
    )

    df: pd.DataFrame | None = st.session_state.get("working_df")
    if df is None or df.empty:
        st.info("Load a dataset in **Upload Dataset** to analyze open-ended feedback.")
        return

    profile = profile_dataframe(df)
    roles = infer_survey_roles(df)
    text_candidates = profile["text_columns"]
    if not text_candidates:
        st.info(
            "No free-text feedback column was detected in this dataset. "
            "Upload a survey containing open-ended comment or review responses to use Sentiment Analysis."
        )
        return

    c1, c2, c3 = st.columns([2, 1, 1])
    default_txt = roles.get("feedback_text") if roles.get("feedback_text") in text_candidates else text_candidates[0]
    text_col = c1.selectbox("Free-text response column", text_candidates, index=text_candidates.index(default_txt))
    max_rows = c2.number_input("Max responses to score", min_value=50, max_value=10000, value=1000, step=100)
    use_hf = c3.checkbox("Prefer Hugging Face Transformer", value=True, help="Uses configured pretrained model when installed; otherwise falls back cleanly to a deterministic lexicon scorer.")

    if st.button("Run Sentiment Analysis", type="primary"):
        with st.spinner("Scoring text responses in batches..."):
            sent_df, meta = analyze_sentiment_series(df[text_col], use_transformer=use_hf, max_rows=int(max_rows))
            st.session_state["sentiment_df"] = sent_df
            st.session_state["sentiment_meta"] = meta
            st.session_state["sentiment_col"] = text_col

    sent_df: pd.DataFrame | None = st.session_state.get("sentiment_df")
    meta: dict | None = st.session_state.get("sentiment_meta")

    if sent_df is None or sent_df.empty or not meta:
        st.caption("Click **Run Sentiment Analysis** to classify responses and compute topic/demographic breakdowns.")
        return

    if meta.get("warning"):
        st.warning(meta["warning"])
    st.caption(f"**Engine:** {meta['engine']}  |  **Notice:** {meta['disclaimer']}")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Responses Scored", f"{meta['processed_count']:,}", f"of {meta['total_available']:,} non-empty")
    with k2:
        render_kpi_card("Positive", f"{meta['positive_pct']:.1f}%", "Model-predicted share", accent="#0D9488")
    with k3:
        render_kpi_card("Neutral", f"{meta['neutral_pct']:.1f}%", "Model-predicted share", accent="#64748B")
    with k4:
        render_kpi_card("Negative", f"{meta['negative_pct']:.1f}%", "Model-predicted share", accent="#DC2626")

    st.write("")
    p1, p2 = st.columns(2)
    p1.plotly_chart(plot_sentiment_donut(sent_df), use_container_width=True)
    kw_df = extract_top_keywords(sent_df["text"], top_n=15)
    if not kw_df.empty:
        p2.plotly_chart(plot_horizontal_bar(kw_df, "Keyword", "Frequency", "Top Mentioned Keywords"), use_container_width=True)

    themes_df = extract_theme_sentiment(sent_df)
    if not themes_df.empty:
        st.subheader("Topic / Theme-Level Sentiment")
        st.dataframe(themes_df, use_container_width=True, hide_index=True)

    # Demographic sentiment breakdown
    cat_cols = profile["categorical_columns"]
    if cat_cols:
        st.subheader("Sentiment Across Demographic Groups")
        seg_col = st.selectbox("Compare sentiment by", cat_cols, index=0)
        joined = df.loc[sent_df.index, [seg_col]].copy()
        joined["sentiment"] = sent_df["sentiment"].values
        ct = pd.crosstab(joined[seg_col].fillna("(Missing)"), joined["sentiment"], normalize="index") * 100
        st.dataframe(ct.round(2), use_container_width=True)

    with st.expander("Sample Classified Responses"):
        st.dataframe(sent_df.head(40), use_container_width=True, hide_index=True)
