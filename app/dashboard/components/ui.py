"""Shared styling, KPI cards, and layout helpers for the Streamlit dashboard."""

import streamlit as st

COLOR_PRIMARY = "#1d4ed8"
COLOR_APPROVE = "#059669"
COLOR_REVIEW = "#d97706"
COLOR_REJECT = "#dc2626"
COLOR_SLATE = "#334155"


def inject_dashboard_styles() -> None:
    """Apply clean financial-analytics typography and card styling."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        .safety-banner {
            background-color: #fef3c7;
            border-left: 4px solid #d97706;
            color: #78350f;
            padding: 0.75rem 1rem;
            border-radius: 6px;
            margin-bottom: 1.1rem;
            font-size: 0.92rem;
        }
        .kpi-card {
            background-color: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 8px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.5rem;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 600;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .kpi-value {
            font-size: 1.55rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 0.2rem;
        }
        .kpi-help {
            font-size: 0.76rem;
            color: #64748b;
            margin-top: 0.15rem;
        }
        .outcome-badge {
            display: inline-block;
            padding: 0.35rem 0.85rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.95rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_safety_banner(extra_text: str = "") -> None:
    """Display persistent simulated decision-support educational disclaimer."""
    base = (
        "<strong>Simulated Decision-Support Demonstration:</strong> All probabilities, "
        "abstention recommendations, hypothetical costs, and diagnostics come from the "
        "historical UCI Statlog German Credit benchmark and do <strong>not</strong> make "
        "real lending or compliance decisions."
    )
    text = f"{base} {extra_text}".strip()
    st.markdown(f'<div class="safety-banner">{text}</div>', unsafe_allow_html=True)


def render_kpi_row(items: list[tuple[str, str, str]]) -> None:
    """Render responsive KPI cards from a list of ``(label, value, help_text)``."""
    cols = st.columns(len(items))
    for col, (label, value, help_text) in zip(cols, items, strict=True):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{value}</div>
                    <div class="kpi-help">{help_text}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_decision_badge(decision: str) -> None:
    """Render a color-coded badge for APPROVE / REJECT / HUMAN_REVIEW."""
    styles = {
        "APPROVE_RECOMMENDATION": ("#dcfce7", "#166534"),
        "REJECT_RECOMMENDATION": ("#fee2e2", "#991b1b"),
        "HUMAN_REVIEW": ("#fef3c7", "#92400e"),
    }
    bg, fg = styles.get(decision, ("#e2e8f0", "#1e293b"))
    st.markdown(
        f'<span class="outcome-badge" style="background:{bg};color:{fg};">{decision}</span>',
        unsafe_allow_html=True,
    )
