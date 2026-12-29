"""Sentiment analysis engine supporting Hugging Face Transformers with batching & honest fallback."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import settings
from core.preprocessing import clean_text_basic

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "are", "was", "were", "have", "has", "had",
    "not", "but", "our", "your", "from", "into", "about", "they", "them", "their", "been",
    "very", "much", "more", "some", "still", "can", "could", "would", "should", "will",
    "than", "then", "also", "just", "only", "most", "many", "too", "over", "under", "make",
    "made", "makes", "area", "local", "really", "feel", "feels", "there", "here", "what",
    "when", "where", "which", "while", "who", "whom", "how", "all", "any", "each", "few",
    "out", "off", "per", "its", "it's", "may", "might", "must", "being", "having", "doing",
}

POS_WORDS = {
    "improved", "improvement", "great", "good", "better", "fast", "transparent", "helpful",
    "courteous", "positive", "satisfied", "satisfactory", "cleaner", "progress", "reliable",
    "reliability", "smoother", "effective", "effectively", "strong", "trust", "upgrades",
    "quickly", "saved", "best", "excellent", "happy", "love", "recommend", "safe", "safety",
}

NEG_WORDS = {
    "rising", "inflation", "hurting", "inadequate", "poor", "congestion", "frustrating",
    "unsafe", "delays", "delay", "shortage", "serious", "concerns", "interruptions",
    "issues", "persist", "slow", "lack", "accountability", "limited", "declining", "urgent",
    "bad", "worse", "worst", "terrible", "awful", "unhappy", "disappointed", "problem",
    "problems", "difficult", "expensive", "corrupt", "broken", "failed", "failure", "dirty",
}

THEME_KEYWORDS: Dict[str, List[str]] = {
    "Healthcare": ["clinic", "clinics", "hospital", "hospitals", "healthcare", "doctor", "medical", "specialists"],
    "Transport & Roads": ["transit", "commuting", "traffic", "road", "roads", "street", "congestion", "lighting"],
    "Economy & Jobs": ["living", "costs", "inflation", "budget", "budgets", "prices", "job", "jobs", "graduates"],
    "Education": ["education", "school", "schools", "scholarships", "students", "college"],
    "Digital Services": ["digital", "online", "portal", "applications", "downtime", "grievance"],
    "Environment & Utilities": ["renewable", "energy", "parks", "water", "drainage", "waste", "air", "quality", "cleaner"],
    "Governance & Safety": ["safety", "policing", "trust", "bureaucratic", "accountability", "approvals", "policy"],
}

_hf_pipeline = None
_hf_attempted = False
_hf_error: Optional[str] = None


def _get_hf_pipeline():
    """Lazily initialize Hugging Face sentiment pipeline if transformers/torch are installed."""
    global _hf_pipeline, _hf_attempted, _hf_error
    if _hf_attempted:
        return _hf_pipeline
    _hf_attempted = True
    try:
        from transformers import pipeline

        _hf_pipeline = pipeline(
            "sentiment-analysis",
            model=settings.sentiment_model_name,
            truncation=True,
            max_length=256,
        )
        _hf_error = None
    except Exception as exc:
        _hf_pipeline = None
        _hf_error = str(exc)
    return _hf_pipeline


def _normalize_hf_label(raw_label: str) -> str:
    low = raw_label.lower()
    if "pos" in low or low in ("label_2", "5 stars", "4 stars"):
        return "Positive"
    if "neg" in low or low in ("label_0", "1 star", "2 stars"):
        return "Negative"
    return "Neutral"


def _lexicon_score_text(text: str) -> Tuple[str, float]:
    """Deterministic lexicon fallback when Hugging Face model weights are unavailable."""
    tokens = re.findall(r"[a-zA-Z']+", text.lower())
    if not tokens:
        return "Neutral", 0.5
    pos = sum(1 for t in tokens if t in POS_WORDS)
    neg = sum(1 for t in tokens if t in NEG_WORDS)
    diff = pos - neg
    if diff > 0:
        conf = min(0.60 + 0.12 * diff, 0.96)
        return "Positive", round(conf, 4)
    if diff < 0:
        conf = min(0.60 + 0.12 * abs(diff), 0.96)
        return "Negative", round(conf, 4)
    return "Neutral", 0.55


def analyze_sentiment_series(
    texts: pd.Series,
    use_transformer: bool = True,
    batch_size: Optional[int] = None,
    max_rows: Optional[int] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Classify a text Series into Positive/Negative/Neutral with batching and metadata."""
    batch_size = batch_size or settings.sentiment_batch_size
    max_rows = max_rows or settings.sentiment_max_rows

    non_null = texts.dropna().astype(str).map(clean_text_basic)
    non_null = non_null[non_null.str.len() > 0]
    total_available = len(non_null)

    if total_available == 0:
        return pd.DataFrame(columns=["text", "sentiment", "confidence"]), {
            "engine": "none",
            "processed_count": 0,
            "total_available": 0,
            "warning": "No non-empty text responses found.",
        }

    if total_available > max_rows:
        non_null = non_null.head(max_rows)

    text_list = non_null.tolist()
    labels: List[str] = []
    scores: List[float] = []
    engine_name = "Lexicon Heuristic Fallback (model-free)"
    warning: Optional[str] = None

    pipe = _get_hf_pipeline() if use_transformer else None
    if pipe is not None:
        engine_name = f"Hugging Face Transformers ({settings.sentiment_model_name})"
        for i in range(0, len(text_list), batch_size):
            batch = text_list[i : i + batch_size]
            preds = pipe(batch)
            for pred in preds:
                labels.append(_normalize_hf_label(str(pred.get("label", "neutral"))))
                scores.append(round(float(pred.get("score", 0.5)), 4))
    else:
        if use_transformer and _hf_error:
            warning = (
                "Pretrained Hugging Face model unavailable in this runtime; used deterministic "
                "lexicon heuristic fallback. Install `transformers` and `torch` with network access "
                "for transformer inference."
            )
        for txt in text_list:
            lbl, conf = _lexicon_score_text(txt)
            labels.append(lbl)
            scores.append(conf)

    result_df = pd.DataFrame(
        {
            "text": text_list,
            "sentiment": labels,
            "confidence": scores,
        },
        index=non_null.index,
    )

    counts = result_df["sentiment"].value_counts().to_dict()
    total = len(result_df)
    meta = {
        "engine": engine_name,
        "processed_count": total,
        "total_available": total_available,
        "truncated": total_available > max_rows,
        "positive_pct": round((counts.get("Positive", 0) / total) * 100.0, 2),
        "neutral_pct": round((counts.get("Neutral", 0) / total) * 100.0, 2),
        "negative_pct": round((counts.get("Negative", 0) / total) * 100.0, 2),
        "avg_confidence": round(float(result_df["confidence"].mean()), 4),
        "warning": warning,
        "disclaimer": (
            "Sentiment labels are automated model predictions, not verified human opinions."
        ),
    }
    return result_df, meta


def extract_top_keywords(texts: pd.Series, top_n: int = 20) -> pd.DataFrame:
    """Extract most frequent meaningful keywords after stopword filtering."""
    counter: Counter[str] = Counter()
    for val in texts.dropna().astype(str):
        cleaned = clean_text_basic(val).lower()
        tokens = re.findall(r"[a-z]{3,}", cleaned)
        counter.update(t for t in tokens if t not in STOPWORDS)

    if not counter:
        return pd.DataFrame(columns=["Keyword", "Frequency"])
    most_common = counter.most_common(top_n)
    return pd.DataFrame(most_common, columns=["Keyword", "Frequency"])


def extract_theme_sentiment(sentiment_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate detected sentiment across common public-opinion themes."""
    if sentiment_df is None or sentiment_df.empty:
        return pd.DataFrame()

    rows = []
    lower_texts = sentiment_df["text"].astype(str).str.lower()
    for theme, kw_list in THEME_KEYWORDS.items():
        pattern = "|".join(re.escape(k) for k in kw_list)
        mask = lower_texts.str.contains(rf"\b(?:{pattern})\b", regex=True, na=False)
        subset = sentiment_df[mask]
        if subset.empty:
            continue
        vc = subset["sentiment"].value_counts()
        n = len(subset)
        rows.append(
            {
                "Theme": theme,
                "Mentions": n,
                "Positive %": round((vc.get("Positive", 0) / n) * 100.0, 1),
                "Neutral %": round((vc.get("Neutral", 0) / n) * 100.0, 1),
                "Negative %": round((vc.get("Negative", 0) / n) * 100.0, 1),
            }
        )
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Mentions", ascending=False).reset_index(drop=True)
