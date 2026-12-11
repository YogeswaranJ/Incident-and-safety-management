"""Clean light-mode Streamlit styling inspired by the sample UI (FraudDetect AI look)."""

from __future__ import annotations

import streamlit as st


def apply_clean_theme() -> None:
    """Inject clean modern light CSS matching the sample UI with hidden sidebar and crisp cards."""
    st.markdown(
        """
        <style>
        /* Soft light slate-blue background matching sample UI */
        .stApp {
            background: linear-gradient(180deg, #eef2f7 0%, #f8fafc 45%, #f1f5f9 100%);
            color: #1e293b;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        /* Hide default Streamlit chrome & sidebar for clean top-nav experience */
        section[data-testid="stSidebar"] { display: none !important; }
        button[kind="header"] { display: none !important; }
        #MainMenu { visibility: hidden; }
        footer { visibility: hidden; }
        header[data-testid="stHeader"] { background: transparent; height: 0.5rem; }

        .block-container {
            max-width: 1220px;
            padding-top: 1.0rem !important;
            padding-bottom: 2.5rem !important;
        }

        /* Top Brand Navbar */
        .sg-navbar {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 12px 20px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 12px;
        }
        .sg-brand {
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .sg-logo-box {
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: linear-gradient(135deg, #3b4cca 0%, #5b5bd6 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #ffffff;
            font-size: 20px;
            font-weight: 700;
            box-shadow: 0 2px 6px rgba(59, 76, 202, 0.35);
        }
        .sg-title {
            font-size: 1.28rem;
            font-weight: 700;
            color: #1e293b;
            letter-spacing: -0.02em;
        }
        .sg-badge {
            background: #4f46e5;
            color: #ffffff;
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 6px;
            letter-spacing: 0.03em;
        }
        .sg-subtitle {
            color: #64748b;
            font-size: 0.85rem;
            margin-left: 8px;
        }

        .sg-section-hdr {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-bottom: 2px solid #4f46e5;
            border-radius: 10px 10px 4px 4px;
            padding: 10px 16px;
            font-weight: 600;
            font-size: 0.96rem;
            color: #1e293b;
            margin-bottom: 6px;
        }

        /* Info callout box matching light blue box in sample UI */
        .sg-info-box {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-left: 4px solid #0284c7;
            border-radius: 8px;
            padding: 12px 16px;
            margin-bottom: 14px;
            color: #1e3a5f;
            font-size: 0.90rem;
        }
        .sg-info-box strong {
            color: #0c4a6e;
        }

        /* KPI metric cards */
        .sg-kpi {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 16px;
            box-shadow: 0 1px 6px rgba(15, 23, 42, 0.04);
        }
        .sg-kpi-label {
            font-size: 0.80rem;
            font-weight: 600;
            color: #64748b;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }
        .sg-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0f172a;
            margin-top: 4px;
        }
        .sg-kpi-delta {
            font-size: 0.80rem;
            font-weight: 600;
            color: #059669;
            margin-top: 2px;
        }

        /* Pill buttons in Streamlit */
        div.stButton > button[kind="primary"] {
            background: linear-gradient(135deg, #4f46e5 0%, #6366f1 100%);
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 0.45rem 1.05rem;
            box-shadow: 0 2px 6px rgba(79, 70, 229, 0.25);
        }
        div.stButton > button[kind="secondary"] {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            color: #334155;
            border-radius: 8px;
            font-weight: 500;
        }
        div.stButton > button[kind="secondary"]:hover {
            border-color: #4f46e5;
            color: #4f46e5;
            background: #eef2ff;
        }

        /* Clean dataframes and metrics */
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            padding: 12px 14px;
            border-radius: 10px;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.03);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_top_brand_bar(role: str, active_tab: str) -> None:
    """Render the clean top header bar matching the sample UI."""
    st.markdown(
        f"""
        <div class="sg-navbar">
          <div class="sg-brand">
            <div class="sg-logo-box">🛡️</div>
            <span class="sg-title">SafetyGuard</span>
            <span class="sg-badge">AI</span>
            <span class="sg-subtitle">Incident &amp; Safety Management System • Active View: <strong>{active_tab}</strong></span>
          </div>
          <div style="font-size: 0.85rem; color: #475569;">
            Role: <span style="background:#eef2ff;color:#3730a3;padding:3px 10px;border-radius:999px;font-weight:600;">{role}</span>
            &nbsp;|&nbsp; OSHA &amp; ISO 45001 Compliant
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_box(title: str, bullets: list[str]) -> None:
    """Render a clean light-blue info box matching the sample UI."""
    items_html = "".join(f"<li>{b}</li>" for b in bullets)
    st.markdown(
        f"""
        <div class="sg-info-box">
          <strong>ℹ️ {title}</strong>
          <ul style="margin: 6px 0 0 18px; padding: 0;">{items_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

