"""Survey-specific analytics: demographics, Likert scales, multi-select, and trends."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from core.preprocessing import add_age_group, split_multiselect_values

LIKERT_ORDER = [
    "strongly disagree",
    "disagree",
    "neutral",
    "agree",
    "strongly agree",
]


def segment_summary(
    df: pd.DataFrame,
    group_col: str,
    metric_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compute respondent count, share %, and optional metric stats per demographic segment."""
    if df is None or df.empty or group_col not in df.columns:
        return pd.DataFrame()

    total = len(df)
    grp = df.groupby(df[group_col].fillna("(Missing)").astype(str), observed=False)
    if metric_col and metric_col in df.columns and pd.api.types.is_numeric_dtype(df[metric_col]):
        out = grp[metric_col].agg(
            Respondents="size",
            Valid_Scores="count",
            Mean="mean",
            Median="median",
            Std_Dev="std",
        ).reset_index()
        out.columns = [group_col, "Respondents", "Valid Scores", f"Mean {metric_col}", f"Median {metric_col}", "Std Dev"]
        out[f"Mean {metric_col}"] = out[f"Mean {metric_col}"].round(3)
        out[f"Median {metric_col}"] = out[f"Median {metric_col}"].round(3)
        out["Std Dev"] = out["Std Dev"].round(3)
    else:
        out = grp.size().reset_index(name="Respondents")

    out["Share (%)"] = np.round((out["Respondents"] / max(total, 1)) * 100.0, 2)
    return out.sort_values("Respondents", ascending=False).reset_index(drop=True)


def analyze_likert_column(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Analyze Likert-scale categorical responses in logical agreement order when recognized."""
    if df is None or df.empty or column not in df.columns:
        return pd.DataFrame()

    s = df[column].dropna().astype(str).str.strip()
    if s.empty:
        return pd.DataFrame()

    counts = s.value_counts()
    total = int(counts.sum())

    def _sort_key(label: str) -> int:
        low = label.lower()
        for idx, tok in enumerate(LIKERT_ORDER):
            if low == tok:
                return idx
        return 99

    ordered_labels = sorted(counts.index.tolist(), key=_sort_key)
    rows = []
    for lbl in ordered_labels:
        cnt = int(counts[lbl])
        rows.append(
            {
                "Response": lbl,
                "Count": cnt,
                "Percentage (%)": round((cnt / total) * 100.0, 2),
            }
        )
    return pd.DataFrame(rows)


def compute_age_group_comparison(
    df: pd.DataFrame,
    age_col: str,
    metric_col: Optional[str] = None,
) -> pd.DataFrame:
    """Compare survey counts and optional metric score across standard age brackets."""
    if df is None or df.empty or age_col not in df.columns:
        return pd.DataFrame()
    temp = add_age_group(df, age_col, new_col="Age Group")
    temp = temp.dropna(subset=["Age Group"])
    if temp.empty:
        return pd.DataFrame()
    out = segment_summary(temp, "Age Group", metric_col=metric_col)
    return out


def compute_multiselect_distribution(
    df: pd.DataFrame,
    column: str,
    delimiter: str = ";",
) -> pd.DataFrame:
    """Count frequency and % of respondents selecting each option in a multi-select column."""
    if df is None or df.empty or column not in df.columns:
        return pd.DataFrame()

    vc = split_multiselect_values(df[column], delimiter=delimiter)
    if vc.empty:
        return pd.DataFrame()
    n_respondents = int(df[column].notna().sum())
    return pd.DataFrame(
        {
            "Option": vc.index.tolist(),
            "Selections": vc.values.tolist(),
            "% of Respondents": np.round((vc.values / max(n_respondents, 1)) * 100.0, 2),
        }
    )


def compute_time_trend(
    df: pd.DataFrame,
    time_col: str,
    metric_col: Optional[str] = None,
    freq: str = "ME",
) -> pd.DataFrame:
    """Aggregate response counts and optional mean metric over time."""
    if df is None or df.empty or time_col not in df.columns:
        return pd.DataFrame()

    temp = df.copy()
    temp["_ts"] = pd.to_datetime(temp[time_col], errors="coerce", format="mixed")
    temp = temp.dropna(subset=["_ts"])
    if temp.empty:
        return pd.DataFrame()

    temp = temp.set_index("_ts").sort_index()
    resampled = temp.resample(freq)
    out = pd.DataFrame({"Period": resampled.size().index, "Responses": resampled.size().values})
    if metric_col and metric_col in temp.columns and pd.api.types.is_numeric_dtype(temp[metric_col]):
        out[f"Mean {metric_col}"] = resampled[metric_col].mean().round(3).values
    out = out[out["Responses"] > 0].reset_index(drop=True)
    return out
