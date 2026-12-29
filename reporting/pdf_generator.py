"""ReportLab PDF report generator producing executive-ready PublicPulse survey reports."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from analytics.descriptive import compute_numeric_summary
from analytics.insights import build_safe_analytical_digest, generate_deterministic_insights
from analytics.survey_analysis import segment_summary
from core.data_cleaner import CleaningSummary
from core.data_profiler import infer_survey_roles, profile_dataframe
from core.data_validator import validate_dataset

NAVY_HEX = "#1B365D"
SLATE_HEX = "#475569"
TEAL_HEX = "#0D9488"


def _fig_to_image(fig: plt.Figure, width_in: float = 6.3, height_in: float = 2.9) -> Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return Image(buf, width=width_in * inch, height=height_in * inch)


def _make_distribution_chart(df: pd.DataFrame, col: str) -> Optional[Image]:
    s = pd.to_numeric(df[col], errors="coerce").dropna()
    if s.empty:
        return None
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.hist(s, bins=25, color=NAVY_HEX, edgecolor="white", alpha=0.9)
    ax.set_title(f"Distribution of {col}", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_xlabel(col, fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _fig_to_image(fig)


def _make_segment_chart(df: pd.DataFrame, group_col: str, metric_col: str) -> Optional[Image]:
    seg = segment_summary(df, group_col, metric_col=metric_col)
    mean_col = f"Mean {metric_col}"
    if seg.empty or mean_col not in seg.columns:
        return None
    seg = seg.head(8).sort_values(mean_col, ascending=True)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.barh(seg[group_col].astype(str), seg[mean_col], color=TEAL_HEX, alpha=0.9)
    ax.set_title(f"Average {metric_col} by {group_col}", fontsize=11, fontweight="bold", color="#0F172A")
    ax.set_xlabel(mean_col, fontsize=9)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return _fig_to_image(fig)


def _styled_table(data: List[List[Any]], col_widths: Optional[List[float]] = None) -> Table:
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(NAVY_HEX)),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    df: pd.DataFrame,
    dataset_name: str,
    report_title: str = "PublicPulse Analytical Report",
    output_path: Optional[Path] = None,
    cleaning_summary: Optional[CleaningSummary] = None,
    sentiment_meta: Optional[Dict[str, Any]] = None,
    stat_notes: Optional[List[str]] = None,
    custom_insights: Optional[str] = None,
) -> tuple[bytes, List[str]]:
    """Generate a formatted, multi-section PDF analytical report strictly from real dataset values."""
    if df is None:
        raise ValueError("Dataset cannot be None.")

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=report_title,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "PPTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        textColor=colors.HexColor(NAVY_HEX),
        spaceAfter=4,
    )
    sub_style = ParagraphStyle(
        "PPSub",
        parent=styles["Normal"],
        fontSize=10,
        textColor=colors.HexColor(SLATE_HEX),
        spaceAfter=14,
    )
    h2_style = ParagraphStyle(
        "PPH2",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=12.5,
        textColor=colors.HexColor(NAVY_HEX),
        spaceBefore=12,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "PPBody",
        parent=styles["Normal"],
        fontSize=9.2,
        leading=13,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=5,
    )

    story: List[Any] = []
    sections: List[str] = []

    profile = profile_dataframe(df)
    validation = validate_dataset(df)
    roles = infer_survey_roles(df)

    # Title banner
    story.append(Paragraph(report_title, title_style))
    story.append(
        Paragraph(
            f"Dataset: <b>{dataset_name}</b> &nbsp;|&nbsp; Generated: {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')} "
            "&nbsp;|&nbsp; Platform: PublicPulse",
            sub_style,
        )
    )
    sections.append("Project & Dataset Information")

    # 1. Executive Summary
    story.append(Paragraph("1. Executive Summary", h2_style))
    sections.append("Executive Summary")
    digest = build_safe_analytical_digest(df)
    story.append(
        Paragraph(
            f"This report summarizes actual computed findings from <b>{profile['row_count']:,}</b> survey records "
            f"across <b>{profile['column_count']}</b> columns. Overall cell completeness is "
            f"<b>{profile['completeness_pct']:.2f}%</b>, with <b>{profile['duplicate_rows']:,}</b> exact duplicate rows detected.",
            body_style,
        )
    )
    if custom_insights:
        clean_md = custom_insights.replace("###", "").replace("**", "").replace("\n", "<br/>")
        story.append(Paragraph(clean_md[:2200], body_style))
    else:
        auto_summary = generate_deterministic_insights(digest).replace("###", "").replace("**", "").replace("\n", "<br/>")
        story.append(Paragraph(auto_summary[:1800], body_style))

    # 2. Data Quality Report
    story.append(Paragraph("2. Dataset Quality Profile", h2_style))
    sections.append("Dataset Quality Report")
    q_data = [
        ["Metric", "Value"],
        ["Total Rows", f"{validation.row_count:,}"],
        ["Total Columns", f"{validation.column_count}"],
        ["Completeness", f"{validation.completeness_pct:.2f}%"],
        ["Duplicate Rows", f"{validation.duplicate_row_count:,} ({validation.duplicate_row_pct:.2f}%)"],
        ["Empty Columns", f"{validation.empty_column_count}"],
        ["Constant Columns", f"{validation.constant_column_count}"],
        ["Estimated Memory", f"{profile['memory_mb']:.2f} MB"],
    ]
    story.append(_styled_table(q_data, col_widths=[2.6 * inch, 3.8 * inch]))

    # 3. Cleaning Summary
    if cleaning_summary is not None:
        story.append(Paragraph("3. Data Cleaning Summary", h2_style))
        sections.append("Data Cleaning Summary")
        c_data = [
            ["Metric", "Before", "After"],
            ["Rows", f"{cleaning_summary.rows_before:,}", f"{cleaning_summary.rows_after:,}"],
            ["Missing Cells", f"{cleaning_summary.missing_before:,}", f"{cleaning_summary.missing_after:,}"],
            ["Completeness", f"{cleaning_summary.completeness_before:.2f}%", f"{cleaning_summary.completeness_after:.2f}%"],
            ["Duplicate Rows", f"{cleaning_summary.duplicates_before:,}", f"{cleaning_summary.duplicates_after:,}"],
        ]
        story.append(_styled_table(c_data, col_widths=[2.4 * inch, 2.0 * inch, 2.0 * inch]))
        for op in cleaning_summary.operations_applied[:8]:
            story.append(Paragraph(f"• {op}", body_style))

    # 4. Descriptive Statistics
    story.append(Paragraph("4. Descriptive Statistics", h2_style))
    sections.append("Descriptive Statistics")
    num_sum = compute_numeric_summary(df)
    if not num_sum.empty:
        disp_cols = ["Column", "Count", "Mean", "Median", "Std Dev", "Min", "Max"]
        tbl_rows = [disp_cols]
        for _, r in num_sum.head(10).iterrows():
            tbl_rows.append([str(r[c])[:24] for c in disp_cols])
        story.append(_styled_table(tbl_rows, col_widths=[1.7 * inch, 0.7 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch]))
    else:
        story.append(Paragraph("No numeric columns available for descriptive summary.", body_style))

    # 5. Visualizations
    sat_col = roles.get("satisfaction") or (profile["numeric_columns"][0] if profile["numeric_columns"] else None)
    if sat_col and sat_col in df.columns and pd.api.types.is_numeric_dtype(df[sat_col]):
        story.append(Paragraph("5. Key Visualisations", h2_style))
        sections.append("Visualisations")
        dist_img = _make_distribution_chart(df, sat_col)
        if dist_img:
            story.append(dist_img)
            story.append(Spacer(1, 0.1 * inch))
        reg_col = roles.get("region")
        if reg_col and reg_col in df.columns:
            seg_img = _make_segment_chart(df, reg_col, sat_col)
            if seg_img:
                story.append(seg_img)

    # 6. Statistical Notes
    if stat_notes:
        story.append(Paragraph("6. Statistical Findings Log", h2_style))
        sections.append("Statistical Findings")
        for note in stat_notes[:12]:
            story.append(Paragraph(f"• {note}", body_style))

    # 7. Sentiment Summary
    if sentiment_meta and sentiment_meta.get("processed_count", 0) > 0:
        story.append(Paragraph("7. Sentiment Analysis Summary", h2_style))
        sections.append("Sentiment Analysis")
        s_data = [
            ["Metric", "Value"],
            ["Engine", str(sentiment_meta.get("engine", "N/A"))],
            ["Responses Processed", f"{sentiment_meta.get('processed_count', 0):,}"],
            ["Positive %", f"{sentiment_meta.get('positive_pct', 0):.2f}%"],
            ["Neutral %", f"{sentiment_meta.get('neutral_pct', 0):.2f}%"],
            ["Negative %", f"{sentiment_meta.get('negative_pct', 0):.2f}%"],
        ]
        story.append(_styled_table(s_data, col_widths=[2.5 * inch, 3.9 * inch]))
        story.append(
            Paragraph(
                "<i>Disclaimer: Sentiment labels are automated model predictions and not verified human opinions.</i>",
                body_style,
            )
        )

    # 8. Analytical Limitations
    story.append(Paragraph("Analytical Limitations & Caveats", h2_style))
    sections.append("Analytical Limitations")
    limitations = [
        "All findings reflect the uploaded dataset only; representativeness depends on sampling methodology.",
        "Correlations, cross-tabulations, and regression coefficients show statistical association, not causation.",
        "Synthetic sample datasets (when used) are labeled explicitly and must not be cited as real public opinion.",
        "Automated sentiment predictions carry classification error, particularly for sarcasm or mixed opinions.",
    ]
    for lim in limitations:
        story.append(Paragraph(f"• {lim}", body_style))

    doc.build(story)
    pdf_bytes = buf.getvalue()
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(pdf_bytes)
    return pdf_bytes, sections
