"""AI-assisted insights with strict PII exclusion and deterministic fallback."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

import pandas as pd

from analytics.descriptive import compute_correlation_matrix, compute_numeric_summary
from config import settings
from core.data_profiler import infer_survey_roles, profile_dataframe


def build_safe_analytical_digest(df: pd.DataFrame, max_groups: int = 8) -> Dict[str, Any]:
    """Construct an aggregate-only statistical digest (ZERO raw respondent rows or PII)."""
    profile = profile_dataframe(df)
    roles = infer_survey_roles(df)

    digest: Dict[str, Any] = {
        "row_count": profile["row_count"],
        "column_count": profile["column_count"],
        "completeness_pct": profile["completeness_pct"],
        "duplicate_rows": profile["duplicate_rows"],
        "numeric_summary": [],
        "top_correlations": [],
        "segment_highlights": {},
    }

    num_sum = compute_numeric_summary(df)
    if not num_sum.empty:
        digest["numeric_summary"] = num_sum.head(10).to_dict(orient="records")

    corr = compute_correlation_matrix(df)
    if not corr.empty:
        pairs = []
        cols = list(corr.columns)
        for i in range(len(cols)):
            for j in range(i + 1, len(cols)):
                val = corr.iloc[i, j]
                if pd.notna(val):
                    pairs.append({"pair": f"{cols[i]} vs {cols[j]}", "pearson_r": round(float(val), 4)})
        pairs.sort(key=lambda x: abs(x["pearson_r"]), reverse=True)
        digest["top_correlations"] = pairs[:8]

    sat_col = roles.get("satisfaction")
    if sat_col and sat_col in df.columns and pd.api.types.is_numeric_dtype(df[sat_col]):
        for role_key in ("region", "gender", "education", "income"):
            seg_col = roles.get(role_key)
            if seg_col and seg_col in df.columns and df[seg_col].nunique(dropna=True) <= 20:
                grp = (
                    df.groupby(seg_col, dropna=True)[sat_col]
                    .agg(["count", "mean"])
                    .round(3)
                    .sort_values("mean", ascending=False)
                    .head(max_groups)
                )
                digest["segment_highlights"][seg_col] = grp.reset_index().to_dict(orient="records")

    return digest


def generate_deterministic_insights(digest: Dict[str, Any]) -> str:
    """Fact-grounded plain-English narrative computed purely from the aggregate digest."""
    lines: List[str] = []
    lines.append("### Executive Statistical Summary (Deterministic Engine)")
    lines.append(
        f"- The active dataset contains **{digest['row_count']:,} records** across "
        f"**{digest['column_count']} columns**, with **{digest['completeness_pct']:.2f}%** overall "
        f"cell completeness and **{digest['duplicate_rows']:,}** exact duplicate rows."
    )

    if digest.get("numeric_summary"):
        lines.append("\n### Key Numeric Indicators")
        for row in digest["numeric_summary"][:6]:
            lines.append(
                f"- **{row['Column']}**: mean = {row['Mean']}, median = {row['Median']}, "
                f"std = {row['Std Dev']}, range = [{row['Min']}, {row['Max']}], missing = {row['Missing']:,}."
            )

    if digest.get("top_correlations"):
        lines.append("\n### Strongest Observed Linear Correlations")
        for pair in digest["top_correlations"][:5]:
            r = pair["pearson_r"]
            strength = "strong" if abs(r) >= 0.5 else "moderate" if abs(r) >= 0.3 else "weak"
            direction = "positive" if r > 0 else "negative"
            lines.append(f"- **{pair['pair']}**: r = {r:.4f} ({strength} {direction}).")

    if digest.get("segment_highlights"):
        lines.append("\n### Notable Group Differences (Mean Score)")
        for seg_col, records in digest["segment_highlights"].items():
            if len(records) >= 2:
                high = records[0]
                low = records[-1]
                gap = round(float(high["mean"]) - float(low["mean"]), 3)
                lines.append(
                    f"- By **{seg_col}**: highest average is **{high[seg_col]}** ({high['mean']}, n={high['count']:,}); "
                    f"lowest is **{low[seg_col]}** ({low['mean']}, n={low['count']:,}); gap = **{gap}**."
                )

    lines.append("\n### Suggested Next Analytical Questions")
    lines.append("- Run ANOVA or Welch's t-test to confirm whether observed group gaps are statistically significant.")
    lines.append("- Inspect free-text sentiment across the lowest-scoring segments to diagnose root causes.")
    lines.append("- Build a leakage-safe predictive model to quantify which demographic factors best predict outcomes.")
    lines.append(
        "\n> *Note: Generated locally from aggregate calculated statistics. No external API or respondent PII was used.*"
    )
    return "\n".join(lines)


def generate_ai_insights(df: pd.DataFrame, focus_prompt: str = "") -> Tuple[str, str, Dict[str, Any]]:
    """Generate insights via configured OpenAI-compatible API, falling back gracefully if unconfigured."""
    digest = build_safe_analytical_digest(df)
    if not settings.llm_api_key:
        return (
            generate_deterministic_insights(digest),
            "Deterministic Statistical Fallback (no OPENAI_API_KEY configured)",
            digest,
        )

    try:
        from openai import OpenAI

        client_kwargs: Dict[str, Any] = {"api_key": settings.llm_api_key}
        if settings.llm_base_url:
            client_kwargs["base_url"] = settings.llm_base_url
        client = OpenAI(**client_kwargs)

        system_msg = (
            "You are a senior public-opinion data analyst. Interpret ONLY the provided aggregate "
            "statistics. Never invent numbers, p-values, sample sizes, or causal claims. "
            "Clearly separate observed statistics from interpretation and include caveats."
        )
        user_msg = (
            f"Aggregate survey digest (JSON):\n{json.dumps(digest, indent=2)}\n\n"
            f"Analyst focus: {focus_prompt or 'Executive summary, notable group differences, implications, and follow-up questions.'}"
        )

        resp = client.chat.completions.create(
            model=settings.llm_model,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            temperature=0.2,
            max_tokens=900,
        )
        text = resp.choices[0].message.content or generate_deterministic_insights(digest)
        return text, f"AI Interpretation ({settings.llm_model}) — aggregate stats only, zero PII sent", digest
    except Exception as exc:
        fallback = generate_deterministic_insights(digest)
        return (
            fallback + f"\n\n> *LLM request failed ({exc}); displayed deterministic statistical summary instead.*",
            "Deterministic Statistical Fallback (API error)",
            digest,
        )
