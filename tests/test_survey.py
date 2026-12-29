"""Unit tests for survey analytics and sentiment fallback."""

from __future__ import annotations

import pandas as pd

from analytics.sentiment_analysis import (
    analyze_sentiment_series,
    extract_theme_sentiment,
    extract_top_keywords,
)
from analytics.survey_analysis import (
    analyze_likert_column,
    compute_age_group_comparison,
    compute_multiselect_distribution,
    compute_time_trend,
    segment_summary,
)


def test_survey_analytics_functions():
    df = pd.DataFrame(
        {
            "age": [21, 29, 39, 52, 68],
            "region": ["North", "North", "South", "South", "West"],
            "satisfaction": [4.0, 3.5, 4.8, 4.2, 3.0],
            "likert": ["Strongly Agree", "Agree", "Neutral", "Disagree", "Strongly Disagree"],
            "priorities": ["Healthcare; Education", "Healthcare", "Jobs; Education", "Environment", "Jobs"],
            "timestamp": [
                "2025-01-10",
                "2025-01-20",
                "2025-02-15",
                "2025-02-18",
                "2025-03-05",
            ],
        }
    )

    seg = segment_summary(df, "region", metric_col="satisfaction")
    assert len(seg) == 3
    assert "Mean satisfaction" in seg.columns

    lik = analyze_likert_column(df, "likert")
    assert lik["Response"].iloc[0] == "Strongly Disagree"
    assert lik["Response"].iloc[-1] == "Strongly Agree"

    age_cmp = compute_age_group_comparison(df, "age", metric_col="satisfaction")
    assert not age_cmp.empty

    ms = compute_multiselect_distribution(df, "priorities", delimiter=";")
    assert "Healthcare" in ms["Option"].values

    trend = compute_time_trend(df, "timestamp", metric_col="satisfaction", freq="ME")
    assert len(trend) == 3


def test_sentiment_lexicon_keywords_and_themes():
    texts = pd.Series(
        [
            "Local clinics are better stocked and healthcare staff are very helpful and positive.",
            "Traffic congestion and poor road conditions make commuting frustrating and unsafe.",
            "Overall municipal portal works adequately during regular hours.",
            None,
        ]
    )
    sent_df, meta = analyze_sentiment_series(texts, use_transformer=False)
    assert meta["processed_count"] == 3
    assert "Positive" in sent_df["sentiment"].values
    assert "Negative" in sent_df["sentiment"].values

    kw = extract_top_keywords(sent_df["text"], top_n=5)
    assert not kw.empty

    themes = extract_theme_sentiment(sent_df)
    assert not themes.empty
