"""Immutable automated data cleaning engine with before/after quality tracking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class CleaningConfig:
    """User-configurable cleaning operations."""

    drop_duplicates: bool = True
    drop_empty_columns: bool = False
    missing_numeric_strategy: str = "none"  # none, mean, median, zero, drop_rows
    missing_categorical_strategy: str = "none"  # none, mode, constant, drop_rows
    missing_constant_value: str = "Unknown"
    normalize_text_case: str = "none"  # none, strip, title, lower
    parse_datetime_columns: List[str] = field(default_factory=list)
    convert_types: Dict[str, str] = field(default_factory=dict)  # col -> numeric|string|datetime|category
    rename_columns: Dict[str, str] = field(default_factory=dict)
    outlier_method: str = "none"  # none, iqr, zscore
    outlier_action: str = "flag"  # flag, cap, remove
    outlier_threshold: float = 1.5  # 1.5 for IQR, 3.0 for Z-score
    outlier_columns: List[str] = field(default_factory=list)
    replace_inf_with_nan: bool = True
    age_bounds_column: Optional[str] = None
    age_min: int = 13
    age_max: int = 110


@dataclass
class CleaningSummary:
    """Audit summary comparing dataset before and after cleaning."""

    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    missing_before: int
    missing_after: int
    completeness_before: float
    completeness_after: float
    duplicates_before: int
    duplicates_after: int
    outliers_detected: int
    operations_applied: List[str] = field(default_factory=list)


def _quality_snapshot(df: pd.DataFrame) -> Dict[str, Any]:
    rows, cols = df.shape
    total_cells = rows * cols
    missing = int(df.isna().sum().sum()) if total_cells else 0
    completeness = round(((total_cells - missing) / total_cells) * 100.0, 2) if total_cells else 0.0
    dups = int(df.duplicated().sum()) if rows else 0
    return {
        "rows": rows,
        "cols": cols,
        "missing": missing,
        "completeness": completeness,
        "duplicates": dups,
    }


def detect_outliers_mask(
    series: pd.Series,
    method: str = "iqr",
    threshold: float = 1.5,
) -> pd.Series:
    """Return boolean mask of outliers using IQR or Z-score."""
    mask = pd.Series(False, index=series.index)
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if len(valid) < 4:
        return mask

    if method == "iqr":
        q1 = valid.quantile(0.25)
        q3 = valid.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return mask
        low = q1 - threshold * iqr
        high = q3 + threshold * iqr
        mask = (numeric < low) | (numeric > high)
    elif method == "zscore":
        std = valid.std(ddof=0)
        if std == 0 or np.isnan(std):
            return mask
        z = (numeric - valid.mean()).abs() / std
        mask = z > threshold
    return mask.fillna(False)


def clean_dataset(df: pd.DataFrame, config: CleaningConfig) -> tuple[pd.DataFrame, CleaningSummary]:
    """Apply configured cleaning operations on a deep copy without mutating input df."""
    if df is None:
        raise ValueError("Input DataFrame cannot be None.")

    before = _quality_snapshot(df)
    cleaned = df.copy(deep=True)
    ops: List[str] = []
    outliers_detected = 0

    if cleaned.empty:
        summary = CleaningSummary(
            rows_before=before["rows"],
            rows_after=0,
            cols_before=before["cols"],
            cols_after=before["cols"],
            missing_before=before["missing"],
            missing_after=0,
            completeness_before=before["completeness"],
            completeness_after=0.0,
            duplicates_before=before["duplicates"],
            duplicates_after=0,
            outliers_detected=0,
            operations_applied=["Dataset is empty; no cleaning operations executed."],
        )
        return cleaned, summary

    # 1. Replace inf/-inf
    if config.replace_inf_with_nan:
        num_cols = cleaned.select_dtypes(include=[np.number]).columns
        inf_replaced = 0
        for col in num_cols:
            arr = cleaned[col].to_numpy(dtype="float64", na_value=np.nan)
            cnt = int(np.isinf(arr).sum())
            if cnt > 0:
                cleaned[col] = cleaned[col].replace([np.inf, -np.inf], np.nan)
                inf_replaced += cnt
        if inf_replaced:
            ops.append(f"Replaced {inf_replaced:,} infinite numeric values with NaN.")

    # 2. Drop completely empty columns
    if config.drop_empty_columns:
        empty_cols = [c for c in cleaned.columns if cleaned[c].isna().all()]
        if empty_cols:
            cleaned = cleaned.drop(columns=empty_cols)
            ops.append(f"Dropped {len(empty_cols)} empty column(s): {', '.join(empty_cols)}.")

    # 3. Type conversions
    for col, target_type in config.convert_types.items():
        if col not in cleaned.columns:
            continue
        if target_type == "numeric":
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            ops.append(f"Converted '{col}' to numeric.")
        elif target_type == "datetime":
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
            ops.append(f"Converted '{col}' to datetime.")
        elif target_type == "string":
            cleaned[col] = cleaned[col].astype("string")
            ops.append(f"Converted '{col}' to string.")
        elif target_type == "category":
            cleaned[col] = cleaned[col].astype("category")
            ops.append(f"Converted '{col}' to category.")

    # 4. Datetime parsing
    for col in config.parse_datetime_columns:
        if col in cleaned.columns:
            cleaned[col] = pd.to_datetime(cleaned[col], errors="coerce", format="mixed")
            ops.append(f"Parsed datetime column '{col}'.")

    # 5. Normalize categorical/text whitespace and case
    if config.normalize_text_case != "none":
        obj_cols = [
            c for c in cleaned.columns
            if pd.api.types.is_object_dtype(cleaned[c]) or pd.api.types.is_string_dtype(cleaned[c])
        ]
        normalized_count = 0
        for col in obj_cols:
            # Avoid title-casing long free-text columns
            sample = cleaned[col].dropna().astype(str).head(200)
            avg_len = sample.str.len().mean() if not sample.empty else 0
            s = cleaned[col].astype("string").str.strip()
            if config.normalize_text_case == "title" and avg_len < 30:
                s = s.str.title()
            elif config.normalize_text_case == "lower" and avg_len < 30:
                s = s.str.lower()
            cleaned[col] = s.where(cleaned[col].notna(), np.nan)
            normalized_count += 1
        if normalized_count:
            ops.append(f"Normalized text ({config.normalize_text_case}) across {normalized_count} text/categorical column(s).")

    # 6. Duplicate removal
    if config.drop_duplicates:
        dup_before = int(cleaned.duplicated().sum())
        if dup_before > 0:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            ops.append(f"Removed {dup_before:,} exact duplicate row(s).")

    # 7. Invalid age bounds filtering
    if config.age_bounds_column and config.age_bounds_column in cleaned.columns:
        age_s = pd.to_numeric(cleaned[config.age_bounds_column], errors="coerce")
        invalid_mask = age_s.notna() & ((age_s < config.age_min) | (age_s > config.age_max))
        invalid_cnt = int(invalid_mask.sum())
        if invalid_cnt > 0:
            cleaned.loc[invalid_mask, config.age_bounds_column] = np.nan
            ops.append(
                f"Set {invalid_cnt:,} out-of-range values in '{config.age_bounds_column}' "
                f"(outside {config.age_min}–{config.age_max}) to NaN."
            )

    # 8. Missing-value handling
    num_cols = [c for c in cleaned.columns if pd.api.types.is_numeric_dtype(cleaned[c]) and not pd.api.types.is_bool_dtype(cleaned[c])]
    cat_cols = [c for c in cleaned.columns if c not in num_cols and not pd.api.types.is_datetime64_any_dtype(cleaned[c])]

    if config.missing_numeric_strategy == "mean":
        filled = 0
        for col in num_cols:
            cnt = int(cleaned[col].isna().sum())
            if cnt > 0 and cleaned[col].notna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].mean())
                filled += cnt
        if filled:
            ops.append(f"Imputed {filled:,} missing numeric value(s) with column mean.")
    elif config.missing_numeric_strategy == "median":
        filled = 0
        for col in num_cols:
            cnt = int(cleaned[col].isna().sum())
            if cnt > 0 and cleaned[col].notna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())
                filled += cnt
        if filled:
            ops.append(f"Imputed {filled:,} missing numeric value(s) with column median.")
    elif config.missing_numeric_strategy == "zero":
        filled = 0
        for col in num_cols:
            cnt = int(cleaned[col].isna().sum())
            if cnt > 0:
                cleaned[col] = cleaned[col].fillna(0)
                filled += cnt
        if filled:
            ops.append(f"Filled {filled:,} missing numeric value(s) with 0.")
    elif config.missing_numeric_strategy == "drop_rows" and num_cols:
        r_before = len(cleaned)
        cleaned = cleaned.dropna(subset=num_cols).reset_index(drop=True)
        dropped = r_before - len(cleaned)
        if dropped:
            ops.append(f"Dropped {dropped:,} row(s) with missing numeric values.")

    if config.missing_categorical_strategy == "mode":
        filled = 0
        for col in cat_cols:
            cnt = int(cleaned[col].isna().sum())
            if cnt > 0:
                mode_vals = cleaned[col].mode(dropna=True)
                if not mode_vals.empty:
                    cleaned[col] = cleaned[col].fillna(mode_vals.iloc[0])
                    filled += cnt
        if filled:
            ops.append(f"Imputed {filled:,} missing categorical value(s) with column mode.")
    elif config.missing_categorical_strategy == "constant":
        filled = 0
        for col in cat_cols:
            cnt = int(cleaned[col].isna().sum())
            if cnt > 0:
                if isinstance(cleaned[col].dtype, pd.CategoricalDtype):
                    if config.missing_constant_value not in cleaned[col].cat.categories:
                        cleaned[col] = cleaned[col].cat.add_categories([config.missing_constant_value])
                cleaned[col] = cleaned[col].fillna(config.missing_constant_value)
                filled += cnt
        if filled:
            ops.append(
                f"Filled {filled:,} missing categorical value(s) with '{config.missing_constant_value}'."
            )
    elif config.missing_categorical_strategy == "drop_rows" and cat_cols:
        r_before = len(cleaned)
        cleaned = cleaned.dropna(subset=cat_cols).reset_index(drop=True)
        dropped = r_before - len(cleaned)
        if dropped:
            ops.append(f"Dropped {dropped:,} row(s) with missing categorical values.")

    # 9. Outlier detection / treatment
    if config.outlier_method in ("iqr", "zscore"):
        target_cols = [c for c in (config.outlier_columns or num_cols) if c in cleaned.columns and pd.api.types.is_numeric_dtype(cleaned[c])]
        if target_cols:
            combined_mask = pd.Series(False, index=cleaned.index)
            for col in target_cols:
                col_mask = detect_outliers_mask(cleaned[col], method=config.outlier_method, threshold=config.outlier_threshold)
                col_cnt = int(col_mask.sum())
                outliers_detected += col_cnt
                combined_mask = combined_mask | col_mask

                if col_cnt > 0 and config.outlier_action == "cap":
                    valid = cleaned[col].dropna()
                    if config.outlier_method == "iqr":
                        q1, q3 = valid.quantile(0.25), valid.quantile(0.75)
                        iqr = q3 - q1
                        low, high = q1 - config.outlier_threshold * iqr, q3 + config.outlier_threshold * iqr
                    else:
                        mean, std = valid.mean(), valid.std(ddof=0)
                        low, high = mean - config.outlier_threshold * std, mean + config.outlier_threshold * std
                    cleaned[col] = cleaned[col].clip(lower=low, upper=high)

            if config.outlier_action == "flag":
                cleaned["is_outlier_flag"] = combined_mask
                ops.append(f"Flagged {int(combined_mask.sum()):,} row(s) with outliers ({config.outlier_method.upper()}).")
            elif config.outlier_action == "cap" and outliers_detected > 0:
                ops.append(f"Winsorized/capped {outliers_detected:,} outlier cell(s) ({config.outlier_method.upper()}).")
            elif config.outlier_action == "remove" and combined_mask.any():
                removed = int(combined_mask.sum())
                cleaned = cleaned.loc[~combined_mask].reset_index(drop=True)
                ops.append(f"Removed {removed:,} row(s) containing outliers ({config.outlier_method.upper()}).")

    # 10. Column renaming
    if config.rename_columns:
        valid_renames = {k: v.strip() for k, v in config.rename_columns.items() if k in cleaned.columns and v and v.strip() and k != v.strip()}
        if valid_renames:
            cleaned = cleaned.rename(columns=valid_renames)
            ops.append(f"Renamed {len(valid_renames)} column(s).")

    if not ops:
        ops.append("No modifications applied.")

    after = _quality_snapshot(cleaned)
    summary = CleaningSummary(
        rows_before=before["rows"],
        rows_after=after["rows"],
        cols_before=before["cols"],
        cols_after=after["cols"],
        missing_before=before["missing"],
        missing_after=after["missing"],
        completeness_before=before["completeness"],
        completeness_after=after["completeness"],
        duplicates_before=before["duplicates"],
        duplicates_after=after["duplicates"],
        outliers_detected=outliers_detected,
        operations_applied=ops,
    )
    return cleaned, summary
