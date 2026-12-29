"""Integration tests for ReportLab PDF generation."""

from __future__ import annotations

import pandas as pd

from core.data_cleaner import CleaningSummary
from reporting.pdf_generator import generate_pdf_report


def test_pdf_report_generation(tmp_path):
    df = pd.DataFrame(
        {
            "respondent_id": ["R1", "R2", "R3", "R4", "R5"],
            "age": [25, 32, 41, 50, 29],
            "region": ["North", "South", "South", "West", "North"],
            "satisfaction_score": [3.5, 4.6, 4.2, 2.8, 3.9],
            "feedback_text": [
                "Great public transit upgrade.",
                "Clinics are clean and helpful.",
                "Roads are fine overall.",
                "Inflation is hurting families.",
                "Portal is fast and reliable.",
            ],
        }
    )
    clean_sum = CleaningSummary(
        rows_before=6,
        rows_after=5,
        cols_before=5,
        cols_after=5,
        missing_before=1,
        missing_after=0,
        completeness_before=96.0,
        completeness_after=100.0,
        duplicates_before=1,
        duplicates_after=0,
        outliers_detected=0,
        operations_applied=["Removed 1 exact duplicate row."],
    )
    out_file = tmp_path / "test_report.pdf"
    pdf_bytes, sections = generate_pdf_report(
        df=df,
        dataset_name="Test Survey",
        cleaning_summary=clean_sum,
        sentiment_meta={"engine": "Test", "processed_count": 5, "positive_pct": 60.0, "neutral_pct": 20.0, "negative_pct": 20.0},
        stat_notes=["ANOVA F=4.2, p=0.02"],
        output_path=out_file,
    )
    assert out_file.exists()
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 5000
    assert "Executive Summary" in sections
