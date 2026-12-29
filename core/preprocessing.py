"""Preprocessing helpers for survey segmentation and ML pipelines."""

from __future__ import annotations

import re
from typing import List

import pandas as pd


AGE_BINS = [0, 24, 34, 44, 54, 64, 150]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]


def add_age_group(df: pd.DataFrame, age_col: str, new_col: str = "Age Group") -> pd.DataFrame:
    """Return a copy with binned age groups without mutating the original DataFrame."""
    out = df.copy()
    ages = pd.to_numeric(out[age_col], errors="coerce")
    out[new_col] = pd.cut(ages, bins=AGE_BINS, labels=AGE_LABELS, right=True, include_lowest=True)
    return out


def clean_text_basic(text: str) -> str:
    """Lightweight text normalization for NLP keyword extraction and sentiment."""
    if not isinstance(text, str):
        return ""
    cleaned = text.strip()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned


def split_multiselect_values(series: pd.Series, delimiter: str = ";") -> pd.Series:
    """Explode delimited multi-select survey responses into individual counted options."""
    tokens: List[str] = []
    for val in series.dropna().astype(str):
        parts = [p.strip() for p in val.split(delimiter) if p.strip()]
        tokens.extend(parts)
    if not tokens:
        return pd.Series(dtype="int64")
    return pd.Series(tokens).value_counts()
