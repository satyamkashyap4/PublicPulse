"""UI styling and KPI card helpers for Streamlit dashboard views."""

from __future__ import annotations

import streamlit as st


def inject_custom_css() -> None:
    """Apply clean SaaS-style navy/neutral styling with zero clutter."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        [data-testid="stSidebar"] {
            background-color: #0F2342;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0 !important;
        }
        [data-testid="stSidebar"] .stRadio label {
            padding: 0.28rem 0.35rem;
            border-radius: 6px;
        }
        [data-testid="stSidebar"] .stRadio label:hover {
            background-color: rgba(255,255,255,0.08);
        }
        .pp-header {
            border-bottom: 1px solid #E2E8F0;
            padding-bottom: 0.75rem;
            margin-bottom: 1.25rem;
        }
        .pp-title {
            font-size: 1.75rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .pp-subtitle {
            color: #475569;
            font-size: 0.95rem;
            margin-top: 0.2rem;
        }
        .pp-kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #1B365D;
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 2px rgba(15,23,42,0.04);
        }
        .pp-kpi-label {
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            font-weight: 600;
        }
        .pp-kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0F172A;
            margin-top: 0.15rem;
        }
        .pp-kpi-note {
            font-size: 0.78rem;
            color: #64748B;
            margin-top: 0.12rem;
        }
        .pp-badge {
            display: inline-block;
            background: #E2E8F0;
            color: #1E293B;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }
        .pp-badge-synth {
            background: #FEF3C7;
            color: #92400E;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str, badge: str | None = None, is_synthetic: bool = False) -> None:
    badge_html = ""
    if badge:
        cls = "pp-badge pp-badge-synth" if is_synthetic else "pp-badge"
        badge_html = f' <span class="{cls}">{badge}</span>'
    st.markdown(
        f"""
        <div class="pp-header">
            <div class="pp-title">{title}{badge_html}</div>
            <div class="pp-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "", accent: str = "#1B365D") -> None:
    st.markdown(
        f"""
        <div class="pp-kpi-card" style="border-left-color:{accent};">
            <div class="pp-kpi-label">{label}</div>
            <div class="pp-kpi-value">{value}</div>
            <div class="pp-kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
