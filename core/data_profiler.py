"""Automated dataset profiling and flexible survey column-role inference."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from core.data_validator import detect_semantic_type


def profile_dataframe(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a structured profile summary for a DataFrame."""
    if df is None or df.empty:
        return {
            "row_count": 0,
            "column_count": 0,
            "memory_mb": 0.0,
            "missing_cells": 0,
            "completeness_pct": 0.0,
            "duplicate_rows": 0,
            "numeric_columns": [],
            "categorical_columns": [],
            "datetime_columns": [],
            "text_columns": [],
            "boolean_columns": [],
            "column_table": pd.DataFrame(),
        }

    row_count, col_count = df.shape
    total_cells = row_count * col_count
    missing_cells = int(df.isna().sum().sum())
    completeness_pct = round(((total_cells - missing_cells) / total_cells) * 100.0, 2) if total_cells else 0.0
    duplicate_rows = int(df.duplicated().sum())
    memory_mb = round(df.memory_usage(deep=True).sum() / (1024 * 1024), 2)

    type_buckets: Dict[str, List[str]] = {
        "numeric": [],
        "categorical": [],
        "datetime": [],
        "text": [],
        "boolean": [],
        "identifier": [],
        "empty": [],
    }

    records: List[Dict[str, Any]] = []
    for col in df.columns:
        s = df[col]
        sem_type = detect_semantic_type(s, col)
        type_buckets.setdefault(sem_type, []).append(col)
        missing = int(s.isna().sum())
        miss_pct = round((missing / row_count) * 100.0, 2)
        unique_cnt = int(s.nunique(dropna=True))
        sample_val = s.dropna().iloc[0] if s.notna().any() else None
        records.append(
            {
                "Column": col,
                "Detected Type": sem_type,
                "Raw Dtype": str(s.dtype),
                "Non-Null": row_count - missing,
                "Missing": missing,
                "Missing %": miss_pct,
                "Unique Values": unique_cnt,
                "Sample Value": str(sample_val)[:60] if sample_val is not None else "—",
            }
        )

    return {
        "row_count": row_count,
        "column_count": col_count,
        "memory_mb": memory_mb,
        "missing_cells": missing_cells,
        "completeness_pct": completeness_pct,
        "duplicate_rows": duplicate_rows,
        "numeric_columns": type_buckets["numeric"],
        "categorical_columns": type_buckets["categorical"],
        "datetime_columns": type_buckets["datetime"],
        "text_columns": type_buckets["text"],
        "boolean_columns": type_buckets["boolean"],
        "identifier_columns": type_buckets["identifier"],
        "column_table": pd.DataFrame(records),
    }


def infer_survey_roles(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Best-effort mapping of dataset columns to common survey roles (user can override)."""
    roles: Dict[str, Optional[str]] = {
        "respondent_id": None,
        "age": None,
        "gender": None,
        "region": None,
        "state": None,
        "education": None,
        "income": None,
        "satisfaction": None,
        "timestamp": None,
        "feedback_text": None,
    }
    if df is None or df.empty:
        return roles

    patterns = {
        "respondent_id": ("respondent_id", "resp_id", "user_id", "participant_id", "id"),
        "age": ("age",),
        "gender": ("gender", "sex"),
        "region": ("region", "zone", "division"),
        "state": ("state", "province", "territory"),
        "education": ("education", "degree", "qualification"),
        "income": ("income", "salary", "bracket"),
        "satisfaction": ("satisfaction", "rating", "score", "nps", "csat"),
        "timestamp": ("timestamp", "submitted_at", "response_date", "survey_date", "date"),
        "feedback_text": ("feedback", "comment", "open_ended", "review", "remarks", "opinion_text"),
    }

    cols_lower = {c: c.strip().lower() for c in df.columns}
    for role, tokens in patterns.items():
        # Exact match first
        for col, low in cols_lower.items():
            if low in tokens:
                roles[role] = col
                break
        if roles[role]:
            continue
        # Substring match fallback
        for col, low in cols_lower.items():
            if any(tok in low for tok in tokens):
                roles[role] = col
                break

    # Validate text column actually looks like free-text
    if roles["feedback_text"] and detect_semantic_type(df[roles["feedback_text"]], roles["feedback_text"]) not in ("text", "categorical"):
        roles["feedback_text"] = None
    if not roles["feedback_text"]:
        for col in df.columns:
            if detect_semantic_type(df[col], col) == "text":
                roles["feedback_text"] = col
                break

    return roles
