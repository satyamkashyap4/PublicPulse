"""Descriptive statistics, frequency tables, cross-tabulations, and correlations."""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def compute_numeric_summary(df: pd.DataFrame, columns: Optional[List[str]] = None) -> pd.DataFrame:
    """Compute comprehensive descriptive statistics for numeric columns."""
    if df is None or df.empty:
        return pd.DataFrame()

    num_cols = columns if columns is not None else [
        c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    num_cols = [c for c in num_cols if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not num_cols:
        return pd.DataFrame()

    rows: List[Dict] = []
    for col in num_cols:
        s = df[col].dropna()
        if s.empty:
            continue
        mode_vals = s.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        q1 = float(s.quantile(0.25))
        q3 = float(s.quantile(0.75))
        rows.append(
            {
                "Column": col,
                "Count": int(s.count()),
                "Missing": int(df[col].isna().sum()),
                "Mean": round(float(s.mean()), 4),
                "Median": round(float(s.median()), 4),
                "Mode": round(mode_val, 4) if not np.isnan(mode_val) else None,
                "Std Dev": round(float(s.std(ddof=1)), 4) if len(s) > 1 else 0.0,
                "Variance": round(float(s.var(ddof=1)), 4) if len(s) > 1 else 0.0,
                "Min": round(float(s.min()), 4),
                "Q1 (25%)": round(q1, 4),
                "Q3 (75%)": round(q3, 4),
                "IQR": round(q3 - q1, 4),
                "Max": round(float(s.max()), 4),
                "Skewness": round(float(s.skew()), 4) if len(s) > 2 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_categorical_frequency(df: pd.DataFrame, column: str, top_n: int = 20) -> pd.DataFrame:
    """Frequency and percentage distribution for a categorical column."""
    if df is None or df.empty or column not in df.columns:
        return pd.DataFrame()

    s = df[column].fillna("(Missing)").astype(str)
    counts = s.value_counts().head(top_n)
    total = len(s)
    return pd.DataFrame(
        {
            "Category": counts.index.tolist(),
            "Count": counts.values.tolist(),
            "Percentage (%)": np.round((counts.values / total) * 100.0, 2),
        }
    )


def compute_correlation_matrix(df: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Compute Pearson or Spearman correlation matrix across numeric columns."""
    if df is None or df.empty:
        return pd.DataFrame()

    num_df = df.select_dtypes(include=[np.number]).copy()
    bool_cols = [c for c in num_df.columns if pd.api.types.is_bool_dtype(num_df[c])]
    num_df = num_df.drop(columns=bool_cols, errors="ignore")
    # Drop constant columns to prevent NaN-only rows
    num_df = num_df.loc[:, num_df.nunique(dropna=True) > 1]
    if num_df.shape[1] < 2:
        return pd.DataFrame()

    return num_df.corr(method=method).round(4)


def compute_crosstab(
    df: pd.DataFrame,
    row_col: str,
    col_col: str,
    normalize: Optional[str] = None,
) -> pd.DataFrame:
    """Cross-tabulation between two categorical variables."""
    if df is None or df.empty or row_col not in df.columns or col_col not in df.columns:
        return pd.DataFrame()

    norm_arg: bool | str = False
    if normalize in ("index", "columns", "all"):
        norm_arg = normalize
    ct = pd.crosstab(df[row_col].fillna("(Missing)"), df[col_col].fillna("(Missing)"), normalize=norm_arg)
    if norm_arg:
        ct = (ct * 100.0).round(2)
    return ct
