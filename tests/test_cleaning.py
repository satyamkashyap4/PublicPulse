"""Unit tests for data validation and immutable cleaning engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.data_cleaner import CleaningConfig, clean_dataset, detect_outliers_mask
from core.data_validator import validate_dataset


def test_empty_dataset_validation():
    df = pd.DataFrame()
    report = validate_dataset(df)
    assert report.is_valid is False
    assert report.row_count == 0
    assert any(i.category == "empty_dataset" for i in report.issues)


def test_cleaning_preserves_original_dataframe():
    raw = pd.DataFrame(
        {
            "age": [25, 30, 30, np.nan, 150],
            "region": [" north ", "South", "South", None, "East"],
            "score": [4.0, 3.0, 3.0, 5.0, 2.0],
        }
    )
    raw_snapshot = raw.copy(deep=True)

    cfg = CleaningConfig(
        drop_duplicates=True,
        missing_numeric_strategy="median",
        missing_categorical_strategy="constant",
        missing_constant_value="Unknown",
        normalize_text_case="title",
        age_bounds_column="age",
        age_min=13,
        age_max=110,
    )
    cleaned, summary = clean_dataset(raw, cfg)

    # Original must remain completely untouched
    pd.testing.assert_frame_equal(raw, raw_snapshot)

    assert summary.duplicates_before == 1
    assert summary.duplicates_after == 0
    assert summary.missing_after == 0
    assert cleaned["region"].iloc[0] == "North"
    assert "Unknown" in cleaned["region"].values


def test_outlier_detection_iqr_and_zscore():
    s = pd.Series([10, 11, 12, 10, 11, 12, 10, 11, 200])
    iqr_mask = detect_outliers_mask(s, method="iqr", threshold=1.5)
    assert bool(iqr_mask.iloc[-1]) is True

    z_mask = detect_outliers_mask(s, method="zscore", threshold=2.0)
    assert bool(z_mask.iloc[-1]) is True


def test_cleaning_empty_df_safe():
    df = pd.DataFrame(columns=["a", "b"])
    cleaned, summary = clean_dataset(df, CleaningConfig())
    assert cleaned.empty
    assert summary.rows_after == 0
