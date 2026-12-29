"""Dataset validation engine powered by Pydantic models."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from utils.validators import is_likely_pii_column


class ValidationIssue(BaseModel):
    """Single validation finding with severity and remediation hint."""

    severity: str  # "error", "warning", "info"
    category: str
    column: str = "dataset"
    message: str
    count: int = 0


class ColumnSummary(BaseModel):
    """Detected type and basic quality metrics for one column."""

    name: str
    detected_type: str  # numeric, categorical, datetime, text, boolean, identifier
    raw_dtype: str
    non_null_count: int
    missing_count: int
    missing_pct: float
    unique_count: int
    likely_pii: bool = False


class ValidationReport(BaseModel):
    """Complete dataset validation output."""

    is_valid: bool
    row_count: int
    column_count: int
    completeness_pct: float
    duplicate_row_count: int
    duplicate_row_pct: float
    empty_column_count: int
    constant_column_count: int
    issues: List[ValidationIssue] = Field(default_factory=list)
    columns: List[ColumnSummary] = Field(default_factory=list)


def detect_semantic_type(series: pd.Series, col_name: str = "") -> str:
    """Infer a practical analytics type for a pandas Series."""
    non_null = series.dropna()
    if non_null.empty:
        return "empty"

    name_lower = col_name.strip().lower()
    if pd.api.types.is_bool_dtype(series):
        return "boolean"

    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"

    if pd.api.types.is_numeric_dtype(series):
        unique_vals = set(non_null.unique().tolist())
        if len(unique_vals) <= 2 and unique_vals.issubset({0, 1, 0.0, 1.0}):
            return "boolean"
        if ("id" == name_lower or name_lower.endswith("_id")) and non_null.nunique() >= len(non_null) * 0.9:
            return "identifier"
        return "numeric"

    # Object/string series checks
    sample = non_null.astype(str).head(500)
    # Check if parseable as datetime when column name suggests a date/time
    if any(k in name_lower for k in ("date", "time", "timestamp", "created", "submitted", "updated")):
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        if parsed.notna().mean() >= 0.8:
            return "datetime"

    # Check identifier
    if ("id" == name_lower or name_lower.endswith("_id")) and non_null.nunique() >= len(non_null) * 0.9:
        return "identifier"

    # Check free-text vs categorical
    avg_len = sample.str.len().mean()
    unique_ratio = non_null.nunique() / max(len(non_null), 1)
    if avg_len >= 28 or (avg_len >= 18 and unique_ratio > 0.35):
        return "text"

    if non_null.nunique() <= 50 or unique_ratio < 0.2:
        return "categorical"

    return "text" if avg_len >= 15 else "categorical"


def validate_dataset(df: pd.DataFrame) -> ValidationReport:
    """Validate dataset structure, missing values, duplicates, invalid values, and PII."""
    issues: List[ValidationIssue] = []
    col_summaries: List[ColumnSummary] = []

    if df is None or df.empty:
        issues.append(
            ValidationIssue(
                severity="error",
                category="empty_dataset",
                message="The dataset contains zero rows.",
            )
        )
        return ValidationReport(
            is_valid=False,
            row_count=0,
            column_count=0 if df is None else len(df.columns),
            completeness_pct=0.0,
            duplicate_row_count=0,
            duplicate_row_pct=0.0,
            empty_column_count=0,
            constant_column_count=0,
            issues=issues,
            columns=[],
        )

    row_count, col_count = df.shape
    total_cells = row_count * col_count
    total_missing = int(df.isna().sum().sum())
    completeness_pct = round(((total_cells - total_missing) / total_cells) * 100.0, 2) if total_cells else 0.0

    dup_count = int(df.duplicated().sum())
    dup_pct = round((dup_count / row_count) * 100.0, 2) if row_count else 0.0
    if dup_count > 0:
        issues.append(
            ValidationIssue(
                severity="warning",
                category="duplicates",
                message=f"Found {dup_count:,} exact duplicate rows ({dup_pct:.2f}%).",
                count=dup_count,
            )
        )

    empty_cols = 0
    constant_cols = 0

    for col in df.columns:
        s = df[col]
        missing = int(s.isna().sum())
        non_null = row_count - missing
        missing_pct = round((missing / row_count) * 100.0, 2)
        unique_cnt = int(s.nunique(dropna=True))
        sem_type = detect_semantic_type(s, col)
        pii = is_likely_pii_column(col)

        col_summaries.append(
            ColumnSummary(
                name=col,
                detected_type=sem_type,
                raw_dtype=str(s.dtype),
                non_null_count=non_null,
                missing_count=missing,
                missing_pct=missing_pct,
                unique_count=unique_cnt,
                likely_pii=pii,
            )
        )

        if non_null == 0:
            empty_cols += 1
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="empty_column",
                    column=col,
                    message=f"Column '{col}' is completely empty.",
                    count=row_count,
                )
            )
        elif unique_cnt == 1:
            constant_cols += 1
            issues.append(
                ValidationIssue(
                    severity="info",
                    category="constant_column",
                    column=col,
                    message=f"Column '{col}' has only a single unique value.",
                    count=non_null,
                )
            )

        if missing_pct >= 20.0 and non_null > 0:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="high_missing",
                    column=col,
                    message=f"Column '{col}' is missing {missing_pct:.1f}% of values ({missing:,} rows).",
                    count=missing,
                )
            )

        if pii:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    category="privacy_pii",
                    column=col,
                    message=(
                        f"Column '{col}' may contain personally identifiable information (PII). "
                        "It will never be sent to external AI APIs."
                    ),
                    count=non_null,
                )
            )

        # Invalid numeric checks (inf/-inf)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            inf_count = int(np.isinf(s.to_numpy(dtype="float64", na_value=np.nan)).sum())
            if inf_count > 0:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        category="infinite_values",
                        column=col,
                        message=f"Column '{col}' contains {inf_count:,} infinite values.",
                        count=inf_count,
                    )
                )
            # Flag suspicious negative ages
            if "age" in col.lower() and not s.dropna().empty:
                invalid_age = int(((s < 0) | (s > 120)).sum())
                if invalid_age > 0:
                    issues.append(
                        ValidationIssue(
                            severity="warning",
                            category="invalid_range",
                            column=col,
                            message=f"Column '{col}' has {invalid_age:,} out-of-range age values (<0 or >120).",
                            count=invalid_age,
                        )
                    )

    if col_count == 0:
        is_valid = False
    else:
        is_valid = not any(i.severity == "error" for i in issues)

    return ValidationReport(
        is_valid=is_valid,
        row_count=row_count,
        column_count=col_count,
        completeness_pct=completeness_pct,
        duplicate_row_count=dup_count,
        duplicate_row_pct=dup_pct,
        empty_column_count=empty_cols,
        constant_column_count=constant_cols,
        issues=issues,
        columns=col_summaries,
    )
