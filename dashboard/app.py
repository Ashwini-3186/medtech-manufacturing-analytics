"""Interactive Streamlit Dashboard for MedTech Manufacturing Quality & Production Analytics.

All metrics, charts, alerts, and ML insights are calculated live from the
SQLite warehouse (`database/medtech_manufacturing.db`). No hardcoded KPIs.
"""

from __future__ import annotations

import json
import sys
import threading
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analytics.production_metrics import (
    compute_daily_trends,
    compute_inspection_distribution,
    compute_machine_performance,
    compute_monthly_trends,
    compute_overview_kpis,
    compute_product_performance,
    compute_unit_performance,
    generate_rule_based_alerts,
)
from database.database import MedTechDatabase
from ml.anomaly_detection import MODEL_EXPLANATION_TEXT, run_and_persist_anomaly_detection
from pipelines.etl_pipeline import run_etl_pipeline
from pipelines.generate_data import generate_incremental_batch, generate_initial_dataset
from utils.config import (
    DEFAULT_DB_PATH,
    DEFAULT_DEFECT_RATE_THRESHOLD_PCT,
    DEFAULT_DOWNTIME_THRESHOLD_MIN,
    DEFAULT_DQ_REPORT_JSON,
    DEFAULT_EFFICIENCY_THRESHOLD_PCT,
    DEFAULT_RAW_CSV,
    RAW_DATA_DIR,
)

# ---------------------------------------------------------------------------
# Page Config & Minimal Editorial Design System (Off-White / Charcoal / Muted Lavender)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="MedTech Manufacturing Analytics",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Core neutral palette
BG_CANVAS = "#F7F7F8"
BG_SIDEBAR = "#FAFAFB"
BG_SURFACE = "#FFFFFF"
BORDER_SUBTLE = "#E6E6EA"
BORDER_STRONG = "#D1D1D8"
DIVIDER_COLOR = "#ECECEF"

INK_PRIMARY = "#18181B"
INK_BODY = "#27272A"
INK_SECONDARY = "#52525B"
INK_MUTED = "#71717A"

# Restrained lavender / purple accents (used sparingly)
ACCENT_PURPLE = "#6E5D9A"
ACCENT_LAVENDER = "#A99CC7"
LAVENDER_TINT = "#F2EFF7"
LAVENDER_BORDER = "#DFD8EB"

# Desaturated semantic tones
STATUS_GOOD = "#4A7862"
STATUS_GOOD_TINT = "#EFF4F1"
STATUS_WARN = "#9A7442"
STATUS_WARN_TINT = "#F8F3EC"
STATUS_ALERT = "#9E4E58"
STATUS_ALERT_TINT = "#F7EFF0"

# Sophisticated muted chart palettes
CHART_COLORWAY = [INK_BODY, ACCENT_PURPLE, "#8E8E98", ACCENT_LAVENDER, "#52525B", "#C8C8D0"]
SCALE_NEUTRAL_TO_LAVENDER = ["#EFEFF2", "#C9C0DC", "#8F7FB8", "#4E436E"]
SCALE_DEFECT_MUTED = ["#ECECEF", "#C3B6D4", "#A46B72", "#833E47"]

# Minimal 14px monochrome stroke SVG icons for KPI cards
ICONS = {
    "layers": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "alert_circle": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>',
    "activity": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "clock": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/></svg>',
    "gauge": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 14l4-4"/><path d="M3.34 19a10 10 0 1 1 17.32 0"/></svg>',
    "dollar": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="2" x2="12" y2="22"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "box": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M21 16V8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16z"/></svg>',
    "shield": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    "check": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"/></svg>',
    "bell": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/></svg>',
    "radar": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><line x1="12" y1="12" x2="18.3" y2="5.7"/></svg>',
}

st.markdown(
    f"""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        /* Global canvas & typography */
        .stApp {{
            background-color: {BG_CANVAS};
            color: {INK_BODY};
            font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            -webkit-font-smoothing: antialiased;
        }}
        .block-container {{
            padding-top: 1.75rem;
            padding-bottom: 2.5rem;
            max-width: 1420px;
        }}
        header[data-testid="stHeader"] {{
            background-color: transparent;
        }}
        p, li, span, label {{
            color: {INK_BODY};
        }}
        hr {{
            border-color: {DIVIDER_COLOR};
            margin: 1rem 0;
        }}

        /* Sidebar: quiet Linear-inspired rail */
        section[data-testid="stSidebar"] {{
            background-color: {BG_SIDEBAR};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        section[data-testid="stSidebar"] > div {{
            padding-top: 1.25rem;
        }}
        section[data-testid="stSidebar"] .stRadio > label {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {INK_MUTED};
            margin-bottom: 0.4rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.2rem;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background-color: transparent;
            border: 1px solid transparent;
            border-radius: 6px;
            padding: 0.42rem 0.65rem;
            margin: 0;
            cursor: pointer;
            transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background-color: #EFEFF2;
        }}
        /* Hide default circular radio dot for clean nav links */
        section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {{
            display: none;
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            font-size: 0.87rem;
            font-weight: 500;
            color: {INK_SECONDARY};
        }}
        /* Highlight selected nav item with subtle lavender tint */
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background-color: {LAVENDER_TINT};
            border-color: {LAVENDER_BORDER};
        }}
        section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"] p,
        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {ACCENT_PURPLE};
            font-weight: 600;
        }}
        .sidebar-eyebrow {{
            font-size: 0.7rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {INK_MUTED};
            margin: 0.2rem 0 0.55rem 0;
        }}
        .sidebar-footer {{
            font-size: 0.77rem;
            color: {INK_MUTED};
            line-height: 1.5;
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.65rem 0.75rem;
        }}
        .status-dot {{
            display: inline-block;
            width: 6px;
            height: 6px;
            border-radius: 999px;
            background-color: {STATUS_GOOD};
            margin-right: 0.4rem;
            vertical-align: middle;
        }}

        /* Brand header inside sidebar */
        .brand-mark {{
            display: flex;
            align-items: center;
            gap: 0.65rem;
            padding-bottom: 1rem;
            margin-bottom: 1rem;
            border-bottom: 1px solid {DIVIDER_COLOR};
        }}
        .brand-icon {{
            width: 30px;
            height: 30px;
            border-radius: 7px;
            background-color: {INK_PRIMARY};
            color: #FFFFFF;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .brand-title {{
            font-weight: 600;
            font-size: 0.9rem;
            color: {INK_PRIMARY};
            letter-spacing: -0.015em;
            line-height: 1.2;
        }}
        .brand-sub {{
            font-size: 0.72rem;
            color: {INK_MUTED};
        }}

        /* Minimal editorial page header (no gradients, no banner box) */
        .page-header {{
            padding-bottom: 1rem;
            margin-bottom: 1.5rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
            display: flex;
            flex-wrap: wrap;
            align-items: flex-end;
            justify-content: space-between;
            gap: 0.75rem;
        }}
        .page-eyebrow {{
            font-size: 0.71rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.07em;
            color: {ACCENT_PURPLE};
            margin-bottom: 0.3rem;
        }}
        .page-header h1 {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 650;
            letter-spacing: -0.025em;
            color: {INK_PRIMARY};
            line-height: 1.2;
        }}
        .page-meta {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 6px;
            padding: 0.35rem 0.7rem;
            font-size: 0.79rem;
            color: {INK_SECONDARY};
            font-variant-numeric: tabular-nums;
        }}
        .page-meta strong {{
            color: {INK_PRIMARY};
            font-weight: 600;
        }}
        .meta-sep {{
            color: #C4C4CC;
        }}

        /* Minimal KPI cards with subtle hover elevation and small icon */
        .kpi-card {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 1rem 1.1rem;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
            transition: border-color 150ms ease, box-shadow 150ms ease, transform 150ms ease;
            height: 100%;
            margin-bottom: 0.5rem;
        }}
        .kpi-card:hover {{
            border-color: {BORDER_STRONG};
            box-shadow: 0 4px 12px rgba(24, 24, 27, 0.05);
            transform: translateY(-1px);
        }}
        .kpi-top {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem;
            margin-bottom: 0.65rem;
        }}
        .kpi-label {{
            font-size: 0.76rem;
            font-weight: 500;
            color: {INK_MUTED};
            letter-spacing: 0.01em;
        }}
        .kpi-icon {{
            width: 26px;
            height: 26px;
            border-radius: 6px;
            background-color: #F4F4F6;
            color: {INK_SECONDARY};
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }}
        .kpi-card.accent .kpi-icon {{
            background-color: {LAVENDER_TINT};
            color: {ACCENT_PURPLE};
        }}
        .kpi-card.success .kpi-icon {{
            background-color: {STATUS_GOOD_TINT};
            color: {STATUS_GOOD};
        }}
        .kpi-card.warning .kpi-icon {{
            background-color: {STATUS_WARN_TINT};
            color: {STATUS_WARN};
        }}
        .kpi-card.danger .kpi-icon {{
            background-color: {STATUS_ALERT_TINT};
            color: {STATUS_ALERT};
        }}
        .kpi-value {{
            font-size: 1.55rem;
            font-weight: 600;
            color: {INK_PRIMARY};
            letter-spacing: -0.025em;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
        }}
        .kpi-sub {{
            font-size: 0.76rem;
            color: {INK_MUTED};
            margin-top: 0.35rem;
        }}
        .kpi-card.danger .kpi-sub {{ color: {STATUS_ALERT}; }}
        .kpi-card.warning .kpi-sub {{ color: {STATUS_WARN}; }}
        .kpi-card.success .kpi-sub {{ color: {STATUS_GOOD}; }}

        /* Subtle section titles */
        .section-title {{
            font-size: 0.94rem;
            font-weight: 600;
            color: {INK_PRIMARY};
            letter-spacing: -0.01em;
            margin: 1.4rem 0 0.7rem 0;
            padding-bottom: 0.45rem;
            border-bottom: 1px solid {DIVIDER_COLOR};
        }}

        /* Quiet callout / info panels */
        .info-panel {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 3px solid {ACCENT_PURPLE};
            border-radius: 8px;
            padding: 0.95rem 1.15rem;
            margin-bottom: 1.15rem;
            font-size: 0.87rem;
            line-height: 1.6;
            color: {INK_SECONDARY};
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.025);
        }}
        .info-panel strong, .info-panel b {{
            color: {INK_PRIMARY};
            font-weight: 600;
        }}
        .info-panel code {{
            background-color: {LAVENDER_TINT};
            color: {ACCENT_PURPLE};
            padding: 0.08rem 0.35rem;
            border-radius: 4px;
            font-size: 0.82rem;
        }}

        /* Wrap Plotly charts cleanly as crisp white cards */
        div[data-testid="stPlotlyChart"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 0.35rem 0.35rem 0.15rem 0.35rem;
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
            transition: border-color 150ms ease, box-shadow 150ms ease;
            margin-bottom: 0.85rem;
        }}
        div[data-testid="stPlotlyChart"]:hover {{
            border-color: {BORDER_STRONG};
            box-shadow: 0 3px 10px rgba(24, 24, 27, 0.045);
        }}

        /* Dataframes, expanders, and metric widgets */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            overflow: hidden;
            background-color: {BG_SURFACE};
        }}
        div[data-testid="stMetric"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            padding: 0.7rem 0.95rem;
        }}
        div[data-testid="stExpander"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 8px;
            margin-top: 0.5rem;
        }}
        div[data-testid="stExpander"] summary {{
            font-size: 0.85rem;
            font-weight: 500;
            color: {INK_BODY};
        }}

        /* Buttons: understated charcoal primary, crisp bordered secondary */
        .stButton > button, .stDownloadButton > button {{
            border-radius: 6px;
            font-size: 0.83rem;
            font-weight: 500;
            padding: 0.45rem 0.9rem;
            border: 1px solid {BORDER_STRONG};
            background-color: {BG_SURFACE};
            color: {INK_PRIMARY};
            box-shadow: 0 1px 2px rgba(24, 24, 27, 0.03);
            transition: background-color 140ms ease, border-color 140ms ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            background-color: #F4F4F6;
            border-color: #B4B4BE;
            color: {INK_PRIMARY};
        }}
        .stButton > button[kind="primary"] {{
            background-color: {INK_PRIMARY};
            border-color: {INK_PRIMARY};
            color: #FFFFFF;
        }}
        .stButton > button[kind="primary"]:hover {{
            background-color: #2E2E34;
            border-color: #2E2E34;
            color: #FFFFFF;
        }}

        /* Tabs: clean hairline underline with muted purple active indicator */
        button[data-baseweb="tab"] {{
            font-size: 0.84rem;
            font-weight: 500;
            color: {INK_MUTED};
            padding: 0.55rem 0.85rem;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {INK_PRIMARY};
            font-weight: 600;
        }}
        div[data-baseweb="tab-highlight"] {{
            background-color: {ACCENT_PURPLE} !important;
        }}

        /* Subtle multiselect chip styling */
        span[data-baseweb="tag"] {{
            background-color: {LAVENDER_TINT} !important;
            color: {ACCENT_PURPLE} !important;
            border: 1px solid {LAVENDER_BORDER} !important;
            border-radius: 5px !important;
        }}
        span[data-baseweb="tag"] svg {{
            fill: {ACCENT_PURPLE} !important;
        }}
        div[data-testid="stAlert"] {{
            border-radius: 8px;
            border: 1px solid {BORDER_SUBTLE};
            font-size: 0.86rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_plotly_style(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent minimal charcoal, grey, and muted lavender styling to Plotly charts."""
    fig.update_layout(
        height=height,
        template="plotly_white",
        colorway=CHART_COLORWAY,
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif", color=INK_SECONDARY, size=11.5),
        title=dict(
            font=dict(size=13, color=INK_PRIMARY, family="Inter, sans-serif"),
            x=0.02,
            xanchor="left",
            y=0.96,
        ),
        margin=dict(l=44, r=24, t=54, b=42),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=INK_SECONDARY),
            title_text="",
        ),
        hoverlabel=dict(
            bgcolor=INK_PRIMARY,
            bordercolor=INK_PRIMARY,
            font=dict(family="Inter, sans-serif", size=11.5, color="#FAFAFA"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=BORDER_SUBTLE,
        tickfont=dict(size=10.5, color=INK_MUTED),
        title_font=dict(size=11, color=INK_MUTED),
    )
    fig.update_yaxes(
        gridcolor=DIVIDER_COLOR,
        gridwidth=1,
        linecolor="rgba(0,0,0,0)",
        tickfont=dict(size=10.5, color=INK_MUTED),
        title_font=dict(size=11, color=INK_MUTED),
        zeroline=False,
    )
    return fig


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str = "",
    variant: str = "default",
    icon: str = "activity",
) -> None:
    """Render a minimal KPI card with subtle border, small icon, and tabular figures."""
    cls = f"kpi-card {variant}" if variant != "default" else "kpi-card"
    svg = ICONS.get(icon, ICONS["activity"])
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="kpi-top">
                <div class="kpi-label">{label}</div>
                <div class="kpi-icon">{svg}</div>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def get_database() -> MedTechDatabase:
    """Return initialized database handle."""
    return MedTechDatabase(DEFAULT_DB_PATH)


@st.cache_data(ttl=60, show_spinner=False)
def load_filtered_data(
    db_path_str: str,
    start_date: str | None,
    end_date: str | None,
    products: tuple[str, ...],
    units: tuple[str, ...],
    machines: tuple[str, ...],
    cache_buster: int = 0,
) -> pd.DataFrame:
    """Query SQLite with active sidebar filters (cached briefly for responsiveness)."""
    _ = cache_buster
    db = MedTechDatabase(db_path_str)
    return db.fetch_production_records(
        start_date=start_date,
        end_date=end_date,
        products=list(products) if products else None,
        units=list(units) if units else None,
        machines=list(machines) if machines else None,
    )


def clear_data_cache() -> None:
    """Invalidate Streamlit cache and bump version token after ETL/ML updates."""
    st.cache_data.clear()
    st.session_state["cache_version"] = st.session_state.get("cache_version", 0) + 1


# Process-level lock so concurrent first-time Cloud visitors don't double-bootstrap SQLite
_INIT_LOCK = threading.Lock()


def ensure_warehouse_initialized(db: MedTechDatabase) -> tuple[bool, str]:
    """Automatically generate data, run ETL, and score anomalies if DB is empty.

    Uses a threading lock and checks live row counts so initialization runs once
    and persists in SQLite for all subsequent sessions and reruns.
    """
    try:
        opts = db.fetch_filter_options()
        if opts["row_count"] and opts["row_count"] > 0:
            return True, ""

        with _INIT_LOCK:
            # Re-check inside lock in case another session finished initializing
            opts = db.fetch_filter_options()
            if opts["row_count"] and opts["row_count"] > 0:
                return True, ""

            if not DEFAULT_RAW_CSV.exists():
                generate_initial_dataset(num_records=5500, output_path=DEFAULT_RAW_CSV)

            run_etl_pipeline(
                file_paths=[DEFAULT_RAW_CSV],
                db_path=db.db_path,
                save_processed_csv=True,
                dq_report_path=DEFAULT_DQ_REPORT_JSON,
            )
            run_and_persist_anomaly_detection(db_path=db.db_path, contamination=0.03)
            clear_data_cache()
        return True, ""
    except Exception as exc:
        return False, str(exc)


def render_init_error_ui(db: MedTechDatabase, error_message: str) -> None:
    """Display a clean fallback screen with retry action if auto-init fails."""
    st.markdown(
        """
        <div class="page-header">
            <div>
                <div class="page-eyebrow">MedTech Operations · Workspace Setup</div>
                <h1>Manufacturing Quality &amp; Production Analytics</h1>
            </div>
            <div class="page-meta">Initialization required</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.error(f"Could not initialize the SQLite warehouse automatically: {error_message}")
    if st.button("Retry Workspace Initialization", type="primary"):
        with st.spinner("Generating dataset, running ETL pipeline, and scoring anomalies..."):
            ok, retry_err = ensure_warehouse_initialized(db)
        if ok:
            st.success("Platform initialized successfully. Reloading dashboard...")
            st.rerun()
        else:
            st.error(f"Retry failed: {retry_err}")


def main() -> None:
    if "cache_version" not in st.session_state:
        st.session_state["cache_version"] = 0

    try:
        db = get_database()
        filter_opts = db.fetch_filter_options()
    except Exception as exc:
        st.error(f"Unable to connect to the SQLite database: {exc}")
        return

    # Auto-initialize warehouse on fresh deploys (e.g., Streamlit Community Cloud)
    if not filter_opts["row_count"]:
        with st.spinner(
            "Initializing MedTech warehouse (generating 5,500+ records, running ETL & anomaly detection)..."
        ):
            ok, err_msg = ensure_warehouse_initialized(db)
        if not ok:
            render_init_error_ui(db, err_msg)
            return
        filter_opts = db.fetch_filter_options()

    # -----------------------------------------------------------------------
    # Sidebar Navigation & Filters
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.markdown(
            """
            <div class="brand-mark">
                <div class="brand-icon">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                        <rect x="3" y="3" width="7" height="7" rx="1"/>
                        <rect x="14" y="3" width="7" height="7" rx="1" stroke="#C9C0DC"/>
                        <rect x="14" y="14" width="7" height="7" rx="1"/>
                        <rect x="3" y="14" width="7" height="7" rx="1"/>
                    </svg>
                </div>
                <div>
                    <div class="brand-title">MedTech Analytics</div>
                    <div class="brand-sub">Quality &amp; Production</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Workspace",
            [
                "Executive Overview",
                "Production Trends",
                "Quality & Machine Analytics",
                "Anomaly Detection (ML)",
                "Alert Center",
                "ETL & Data Quality",
            ],
            index=0,
        )

        st.markdown("---")
        st.markdown('<div class="sidebar-eyebrow">Filters</div>', unsafe_allow_html=True)

        min_dt = datetime.strptime(filter_opts["min_date"], "%Y-%m-%d").date()
        max_dt = datetime.strptime(filter_opts["max_date"], "%Y-%m-%d").date()
        date_range = st.date_input(
            "Date Range",
            value=(min_dt, max_dt),
            min_value=min_dt,
            max_value=max_dt,
        )
        if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
            start_date_str = date_range[0].strftime("%Y-%m-%d")
            end_date_str = date_range[1].strftime("%Y-%m-%d")
        else:
            start_date_str = min_dt.strftime("%Y-%m-%d")
            end_date_str = max_dt.strftime("%Y-%m-%d")

        selected_products = st.multiselect(
            "Product Name",
            options=filter_opts["products"],
            default=[],
            placeholder="All medical devices",
        )
        selected_units = st.multiselect(
            "Manufacturing Unit",
            options=filter_opts["units"],
            default=[],
            placeholder="All global sites",
        )
        selected_machines = st.multiselect(
            "Machine ID",
            options=filter_opts["machines"],
            default=[],
            placeholder="All machines",
        )

        with st.expander("Alert Thresholds", expanded=False):
            defect_threshold = st.slider(
                "High Priority Defect Rate (%)",
                min_value=1.0,
                max_value=15.0,
                value=float(DEFAULT_DEFECT_RATE_THRESHOLD_PCT),
                step=0.5,
            )
            downtime_threshold = st.slider(
                "Downtime Alert (minutes)",
                min_value=15,
                max_value=180,
                value=int(DEFAULT_DOWNTIME_THRESHOLD_MIN),
                step=5,
            )
            efficiency_threshold = st.slider(
                "Efficiency Watch (%)",
                min_value=50.0,
                max_value=95.0,
                value=float(DEFAULT_EFFICIENCY_THRESHOLD_PCT),
                step=1.0,
            )
            include_eff_alerts = st.checkbox("Include Efficiency Watch alerts", value=False)

        st.markdown("---")
        st.markdown(
            f"""
            <div class="sidebar-footer">
                <div><span class="status-dot"></span><strong>{filter_opts['row_count']:,}</strong> verified records</div>
                <div style="margin-top:0.2rem;">{filter_opts['min_date']} – {filter_opts['max_date']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Load live filtered data from SQLite with error handling
    try:
        df = load_filtered_data(
            db_path_str=str(db.db_path),
            start_date=start_date_str,
            end_date=end_date_str,
            products=tuple(selected_products),
            units=tuple(selected_units),
            machines=tuple(selected_machines),
            cache_buster=st.session_state["cache_version"],
        )
    except Exception as exc:
        st.error(f"Failed to query production records from SQLite: {exc}")
        return

    kpis = compute_overview_kpis(df)
    alerts_df = generate_rule_based_alerts(
        df,
        defect_rate_threshold_pct=defect_threshold,
        downtime_threshold_min=float(downtime_threshold),
        efficiency_threshold_pct=efficiency_threshold,
        include_efficiency_alerts=include_eff_alerts,
    )

    # Shared Minimal Editorial Header
    st.markdown(
        f"""
        <div class="page-header">
            <div>
                <div class="page-eyebrow">MedTech Operations · Manufacturing Analytics</div>
                <h1>{page}</h1>
            </div>
            <div class="page-meta">
                <span><strong>{kpis['total_batches']:,}</strong> batches</span>
                <span class="meta-sep">·</span>
                <span>{start_date_str} to {end_date_str}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df.empty:
        st.warning("No production records match the current filter selection. Please widen your filters.")
        return

    # =======================================================================
    # PAGE 1: EXECUTIVE OVERVIEW
    # =======================================================================
    if page == "Executive Overview":
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            render_kpi_card(
                "Total Production",
                f"{kpis['total_units_produced']:,}",
                f"{kpis['total_batches']:,} batches completed",
                variant="accent",
                icon="layers",
            )
        with c2:
            render_kpi_card(
                "Total Defects",
                f"{kpis['total_defective_units']:,}",
                f"{kpis['total_good_units']:,} good units passed",
                variant="warning" if kpis["overall_defect_rate_pct"] > 2.5 else "default",
                icon="alert_circle",
            )
        with c3:
            defect_variant = (
                "danger"
                if kpis["overall_defect_rate_pct"] >= defect_threshold
                else ("success" if kpis["overall_defect_rate_pct"] <= 2.5 else "warning")
            )
            render_kpi_card(
                "Defect Rate",
                f"{kpis['overall_defect_rate_pct']:.2f}%",
                f"Target ≤ {defect_threshold:.1f}%",
                variant=defect_variant,
                icon="activity",
            )
        with c4:
            dt_variant = "danger" if kpis["avg_machine_downtime_min"] >= downtime_threshold else "default"
            render_kpi_card(
                "Machine Downtime",
                f"{kpis['avg_machine_downtime_min']:.1f} min",
                f"{kpis['total_machine_downtime_hrs']:,.1f} hrs total",
                variant=dt_variant,
                icon="clock",
            )
        with c5:
            eff_variant = "success" if kpis["avg_production_efficiency_pct"] >= 90 else "warning"
            render_kpi_card(
                "Production Efficiency",
                f"{kpis['avg_production_efficiency_pct']:.2f}%",
                f"Pass rate {kpis['pass_rate_pct']:.1f}% · {len(alerts_df):,} alerts",
                variant=eff_variant,
                icon="gauge",
            )

        st.markdown('<div style="height:0.65rem"></div>', unsafe_allow_html=True)
        col_left, col_right = st.columns([1.45, 1.0])

        with col_left:
            monthly_df = compute_monthly_trends(df)
            fig_monthly = go.Figure()
            fig_monthly.add_bar(
                x=monthly_df["year_month"],
                y=monthly_df["units_produced"],
                name="Units Produced",
                marker_color="#D8D8DF",
                marker_line_color="#C4C4CE",
                marker_line_width=0.5,
            )
            fig_monthly.add_scatter(
                x=monthly_df["year_month"],
                y=monthly_df["defect_rate_pct"],
                name="Defect Rate (%)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=ACCENT_PURPLE, width=2),
                marker=dict(size=5, color=ACCENT_PURPLE),
            )
            fig_monthly.update_layout(
                title="Monthly Production Volume vs Defect Rate",
                yaxis=dict(title="Units Produced"),
                yaxis2=dict(
                    title="Defect Rate (%)",
                    overlaying="y",
                    side="right",
                    showgrid=False,
                    rangemode="tozero",
                    tickfont=dict(size=10.5, color=INK_MUTED),
                    title_font=dict(size=11, color=INK_MUTED),
                ),
            )
            st.plotly_chart(apply_plotly_style(fig_monthly, 370), width="stretch")

        with col_right:
            insp_df = compute_inspection_distribution(df)
            status_colors = {
                "Passed": INK_BODY,
                "Rework": ACCENT_LAVENDER,
                "Pending Review": "#C8C8D0",
                "Failed": STATUS_ALERT,
            }
            fig_insp = px.pie(
                insp_df,
                values="batch_count",
                names="quality_inspection_status",
                hole=0.62,
                title="Quality Inspection Distribution",
                color="quality_inspection_status",
                color_discrete_map=status_colors,
            )
            fig_insp.update_traces(
                textposition="outside",
                textinfo="percent",
                textfont=dict(size=11, color=INK_SECONDARY),
                marker=dict(line=dict(color=BG_SURFACE, width=2)),
            )
            st.plotly_chart(apply_plotly_style(fig_insp, 370), width="stretch")

        col_a, col_b = st.columns(2)
        with col_a:
            unit_df = compute_unit_performance(df)
            fig_unit = px.bar(
                unit_df,
                x="manufacturing_unit",
                y="units_produced",
                color="defect_rate_pct",
                color_continuous_scale=SCALE_NEUTRAL_TO_LAVENDER,
                title="Manufacturing Unit Output & Defect Rate",
                labels={
                    "manufacturing_unit": "",
                    "units_produced": "Units Produced",
                    "defect_rate_pct": "Defect %",
                },
                text_auto=".2s",
            )
            fig_unit.update_traces(textfont=dict(size=10.5, color=INK_SECONDARY))
            fig_unit.update_coloraxes(colorbar=dict(thickness=10, len=0.7, tickfont=dict(size=10)))
            st.plotly_chart(apply_plotly_style(fig_unit, 350), width="stretch")

        with col_b:
            prod_df = compute_product_performance(df)
            fig_prod = px.bar(
                prod_df,
                x="defect_rate_pct",
                y="product_name",
                orientation="h",
                title="Product-Wise Defect Rate Comparison",
                labels={"defect_rate_pct": "Defect Rate (%)", "product_name": ""},
                color="defect_rate_pct",
                color_continuous_scale=SCALE_DEFECT_MUTED,
                text_auto=".2f",
            )
            fig_prod.update_traces(textfont=dict(size=10.5, color=INK_SECONDARY))
            fig_prod.update_layout(yaxis={"categoryorder": "total ascending"})
            fig_prod.update_coloraxes(showscale=False)
            st.plotly_chart(apply_plotly_style(fig_prod, 350), width="stretch")

        # Secondary operational summary row
        st.markdown('<div class="section-title">Operational Cost &amp; Quality Snapshot</div>', unsafe_allow_html=True)
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            render_kpi_card("Total Production Cost", f"${kpis['total_production_cost_usd']:,.0f}", "Includes scrap & downtime overhead", icon="dollar")
        with sc2:
            render_kpi_card("Cost per Good Unit", f"${kpis['avg_cost_per_good_unit_usd']:,.2f}", "Weighted by non-defective output", icon="layers")
        with sc3:
            render_kpi_card("Raw Material Used", f"{kpis['total_raw_material_kg']:,.0f} kg", "Across filtered device lines", icon="box")
        with sc4:
            render_kpi_card(
                "ML Anomalies Detected",
                f"{kpis['anomaly_count']:,}",
                f"{kpis['anomaly_rate_pct']:.2f}% of filtered batches",
                variant="danger" if kpis["anomaly_count"] > 0 else "success",
                icon="radar",
            )

    # =======================================================================
    # PAGE 2: PRODUCTION TRENDS
    # =======================================================================
    elif page == "Production Trends":
        daily_df = compute_daily_trends(df)
        monthly_df = compute_monthly_trends(df)

        st.markdown('<div class="section-title">Daily Production Trend</div>', unsafe_allow_html=True)
        fig_daily = go.Figure()
        fig_daily.add_scatter(
            x=daily_df["production_date"],
            y=daily_df["units_produced"],
            mode="lines",
            name="Daily Units",
            line=dict(color="#C8C8D2", width=1.1),
            opacity=0.9,
        )
        fig_daily.add_scatter(
            x=daily_df["production_date"],
            y=daily_df["rolling_7d_units"],
            mode="lines",
            name="7-Day Moving Avg",
            line=dict(color=INK_PRIMARY, width=2),
        )
        fig_daily.update_layout(
            title="Daily Medical Device Production with 7-Day Rolling Average",
            xaxis_title="Date",
            yaxis_title="Units Produced",
        )
        st.plotly_chart(apply_plotly_style(fig_daily, 380), width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            fig_m_units = px.bar(
                monthly_df,
                x="year_month",
                y=["good_units", "defective_units"],
                title="Monthly Good vs Defective Units",
                labels={"year_month": "Month", "value": "Units", "variable": "Outcome"},
                color_discrete_map={"good_units": "#3F3F46", "defective_units": ACCENT_LAVENDER},
            )
            st.plotly_chart(apply_plotly_style(fig_m_units, 360), width="stretch")

        with c2:
            fig_eff = px.line(
                monthly_df,
                x="year_month",
                y=["avg_efficiency_pct", "avg_downtime_min"],
                markers=True,
                title="Monthly Efficiency (%) & Avg Downtime (min)",
                labels={"year_month": "Month", "value": "Metric Value", "variable": "KPI"},
                color_discrete_map={
                    "avg_efficiency_pct": INK_PRIMARY,
                    "avg_downtime_min": ACCENT_PURPLE,
                },
            )
            fig_eff.update_traces(line=dict(width=2), marker=dict(size=4.5))
            st.plotly_chart(apply_plotly_style(fig_eff, 360), width="stretch")

        st.markdown('<div class="section-title">Monthly Production Summary Table</div>', unsafe_allow_html=True)
        st.dataframe(
            monthly_df.rename(
                columns={
                    "year_month": "Month",
                    "batches": "Batches",
                    "units_produced": "Units Produced",
                    "good_units": "Good Units",
                    "defective_units": "Defects",
                    "defect_rate_pct": "Defect Rate (%)",
                    "avg_downtime_min": "Avg Downtime (min)",
                    "avg_efficiency_pct": "Avg Efficiency (%)",
                    "total_cost_usd": "Total Cost ($)",
                    "anomalies": "Anomalies",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    # =======================================================================
    # PAGE 3: QUALITY & MACHINE ANALYTICS
    # =======================================================================
    elif page == "Quality & Machine Analytics":
        mach_df = compute_machine_performance(df)
        prod_df = compute_product_performance(df)
        unit_df = compute_unit_performance(df)

        c1, c2 = st.columns(2)
        with c1:
            fig_m_dt = px.bar(
                mach_df,
                x="machine_id",
                y="avg_downtime_min",
                color="manufacturing_unit",
                color_discrete_sequence=[INK_BODY, ACCENT_PURPLE, "#8E8E98", ACCENT_LAVENDER],
                title="Machine-Wise Average Downtime (Minutes/Batch)",
                labels={
                    "machine_id": "Machine ID",
                    "avg_downtime_min": "Avg Downtime (min)",
                    "manufacturing_unit": "Unit",
                },
                text_auto=".1f",
            )
            fig_m_dt.update_traces(textfont=dict(size=10, color=INK_SECONDARY))
            fig_m_dt.add_hline(
                y=downtime_threshold,
                line_dash="dot",
                line_width=1.4,
                line_color=STATUS_ALERT,
                annotation_text=f"Alert ({downtime_threshold} min)",
                annotation_font=dict(size=10.5, color=STATUS_ALERT),
            )
            st.plotly_chart(apply_plotly_style(fig_m_dt, 380), width="stretch")

        with c2:
            fig_m_scatter = px.scatter(
                mach_df,
                x="avg_downtime_min",
                y="defect_rate_pct",
                size="units_produced",
                color="manufacturing_unit",
                color_discrete_sequence=[INK_BODY, ACCENT_PURPLE, "#8E8E98", ACCENT_LAVENDER],
                hover_name="machine_id",
                title="Machine Reliability Matrix: Downtime vs Defect Rate",
                labels={
                    "avg_downtime_min": "Avg Downtime (min)",
                    "defect_rate_pct": "Defect Rate (%)",
                },
            )
            fig_m_scatter.update_traces(marker=dict(line=dict(width=1, color=BG_SURFACE)))
            st.plotly_chart(apply_plotly_style(fig_m_scatter, 380), width="stretch")

        st.markdown('<div class="section-title">Product-Wise Quality Performance</div>', unsafe_allow_html=True)
        p1, p2 = st.columns([1.2, 1.0])
        with p1:
            fig_p_def = px.bar(
                prod_df,
                x="product_name",
                y="defect_rate_pct",
                color="product_category",
                color_discrete_sequence=CHART_COLORWAY,
                title="Defect Rate by Medical Device",
                labels={"product_name": "", "defect_rate_pct": "Defect Rate (%)"},
                text_auto=".2f",
            )
            fig_p_def.update_traces(textfont=dict(size=10, color=INK_SECONDARY))
            fig_p_def.update_xaxes(tickangle=-25)
            st.plotly_chart(apply_plotly_style(fig_p_def, 370), width="stretch")

        with p2:
            fig_u_eff = px.bar(
                unit_df,
                x="manufacturing_unit",
                y="avg_efficiency_pct",
                color="good_yield_pct",
                title="Manufacturing Unit Efficiency (%)",
                labels={
                    "manufacturing_unit": "",
                    "avg_efficiency_pct": "Avg Efficiency (%)",
                    "good_yield_pct": "Yield %",
                },
                color_continuous_scale=SCALE_NEUTRAL_TO_LAVENDER,
                text_auto=".2f",
            )
            fig_u_eff.update_traces(textfont=dict(size=10.5, color=INK_SECONDARY))
            fig_u_eff.update_coloraxes(colorbar=dict(thickness=10, len=0.7, tickfont=dict(size=10)))
            fig_u_eff.update_yaxes(range=[max(0, float(unit_df["avg_efficiency_pct"].min()) - 5), 100])
            st.plotly_chart(apply_plotly_style(fig_u_eff, 370), width="stretch")

        tab_m, tab_p, tab_u = st.tabs(["Machine Performance Table", "Product Performance Table", "Unit Performance Table"])
        with tab_m:
            st.dataframe(mach_df, width="stretch", hide_index=True)
        with tab_p:
            st.dataframe(prod_df, width="stretch", hide_index=True)
        with tab_u:
            st.dataframe(unit_df, width="stretch", hide_index=True)

    # =======================================================================
    # PAGE 4: ANOMALY DETECTION (ML)
    # =======================================================================
    elif page == "Anomaly Detection (ML)":
        st.markdown(f'<div class="info-panel">{MODEL_EXPLANATION_TEXT.replace(chr(10), "<br>")}</div>', unsafe_allow_html=True)

        ctrl_col1, ctrl_col2 = st.columns([2, 1])
        with ctrl_col1:
            contamination = st.slider(
                "Expected Anomaly Share (Isolation Forest `contamination`)",
                min_value=0.01,
                max_value=0.10,
                value=0.03,
                step=0.005,
                help="Approximate fraction of production batches the model should flag as unusual.",
            )
        with ctrl_col2:
            st.write("")
            if st.button("Re-run Isolation Forest on Full DB", type="primary", width="stretch"):
                try:
                    with st.spinner("Training Isolation Forest & updating SQLite anomaly scores..."):
                        res = run_and_persist_anomaly_detection(
                            db_path=db.db_path, contamination=contamination
                        )
                        clear_data_cache()
                    st.success(
                        f"Scored {res['total_records_scored']:,} records · "
                        f"Flagged {res['anomalies_detected']:,} anomalies ({res['anomaly_rate_pct']:.2f}%)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Anomaly detection failed: {exc}")

        anom_df = df[df["is_anomaly"] == 1].copy().sort_values("anomaly_score", ascending=False)

        ac1, ac2, ac3 = st.columns(3)
        with ac1:
            render_kpi_card("Flagged Anomalies", f"{len(anom_df):,}", f"Out of {len(df):,} filtered batches", variant="danger", icon="radar")
        with ac2:
            render_kpi_card("Anomaly Rate", f"{kpis['anomaly_rate_pct']:.2f}%", "Detected via Isolation Forest", variant="accent", icon="activity")
        with ac3:
            avg_anom_def = float(anom_df["defect_percentage"].mean()) if not anom_df.empty else 0.0
            render_kpi_card("Avg Defect Rate (Anomalies)", f"{avg_anom_def:.2f}%", f"vs {kpis['overall_defect_rate_pct']:.2f}% overall", variant="warning", icon="alert_circle")

        st.markdown('<div style="height:0.6rem"></div>', unsafe_allow_html=True)
        plot_df = df.copy()
        plot_df["Anomaly Label"] = plot_df["is_anomaly"].map({0: "Normal Batch", 1: "Anomaly"})
        fig_anom = px.scatter(
            plot_df,
            x="machine_downtime_minutes",
            y="defect_percentage",
            color="Anomaly Label",
            size="units_produced",
            hover_data=["production_id", "product_name", "machine_id", "units_produced", "anomaly_reason"],
            title="Isolation Forest Clusters: Defect Rate vs Machine Downtime",
            color_discrete_map={"Normal Batch": "#CFCFD8", "Anomaly": ACCENT_PURPLE},
            labels={
                "machine_downtime_minutes": "Machine Downtime (min)",
                "defect_percentage": "Defect Percentage (%)",
            },
            opacity=0.78,
        )
        fig_anom.update_traces(marker=dict(line=dict(width=0.4, color=BG_SURFACE)))
        st.plotly_chart(apply_plotly_style(fig_anom, 410), width="stretch")

        st.markdown('<div class="section-title">Detected Anomalies by Production ID</div>', unsafe_allow_html=True)
        if anom_df.empty:
            st.success("No anomalies flagged within the current filter selection.")
        else:
            display_cols = [
                "production_id",
                "production_date",
                "product_name",
                "manufacturing_unit",
                "machine_id",
                "units_produced",
                "defective_units",
                "defect_percentage",
                "machine_downtime_minutes",
                "anomaly_score",
                "anomaly_reason",
            ]
            st.dataframe(anom_df[display_cols], width="stretch", hide_index=True)

            st.download_button(
                "Download Anomalies CSV",
                data=anom_df[display_cols].to_csv(index=False).encode("utf-8"),
                file_name="medtech_detected_anomalies.csv",
                mime="text/csv",
            )

        with st.expander("ML Model Execution History (SQLite `anomaly_runs`)"):
            st.dataframe(db.fetch_anomaly_runs(limit=10), width="stretch", hide_index=True)

    # =======================================================================
    # PAGE 5: ALERT CENTER
    # =======================================================================
    elif page == "Alert Center":
        st.markdown(
            f"""
            <div class="info-panel">
                <b>Active Alert Rules</b> (adjust thresholds in the sidebar):<br>
                • Defect Rate &gt; <b>{defect_threshold:.1f}%</b> → High Priority Alert (≥ {defect_threshold*2:.1f}% marked CRITICAL)<br>
                • Machine Downtime &gt; <b>{downtime_threshold} min</b> → Downtime Alert (≥ {downtime_threshold*2} min marked CRITICAL)<br>
                • Isolation Forest flag = 1 → Anomaly Alert
            </div>
            """,
            unsafe_allow_html=True,
        )

        high_priority_cnt = int((alerts_df["alert_type"] == "High Priority Alert").sum()) if not alerts_df.empty else 0
        downtime_cnt = int((alerts_df["alert_type"] == "Downtime Alert").sum()) if not alerts_df.empty else 0
        anomaly_alert_cnt = int((alerts_df["alert_type"] == "Anomaly Alert").sum()) if not alerts_df.empty else 0
        critical_cnt = int((alerts_df["severity"] == "CRITICAL").sum()) if not alerts_df.empty else 0

        al1, al2, al3, al4 = st.columns(4)
        with al1:
            render_kpi_card("Total Active Alerts", f"{len(alerts_df):,}", f"{critical_cnt:,} critical severity", variant="danger" if critical_cnt > 0 else "default", icon="bell")
        with al2:
            render_kpi_card("High Priority Defect", f"{high_priority_cnt:,}", f"Defect > {defect_threshold:.1f}%", variant="danger" if high_priority_cnt > 0 else "success", icon="alert_circle")
        with al3:
            render_kpi_card("Downtime Alerts", f"{downtime_cnt:,}", f"Downtime > {downtime_threshold} min", variant="warning" if downtime_cnt > 0 else "success", icon="clock")
        with al4:
            render_kpi_card("ML Anomaly Alerts", f"{anomaly_alert_cnt:,}", "Flagged by Isolation Forest", variant="accent" if anomaly_alert_cnt > 0 else "success", icon="radar")

        if alerts_df.empty:
            st.success("All filtered manufacturing operations are currently within configured thresholds.")
        else:
            st.markdown('<div style="height:0.45rem"></div>', unsafe_allow_html=True)
            f1, f2 = st.columns(2)
            with f1:
                sel_types = st.multiselect(
                    "Filter Alert Type",
                    options=sorted(alerts_df["alert_type"].unique().tolist()),
                    default=sorted(alerts_df["alert_type"].unique().tolist()),
                )
            with f2:
                sel_sev = st.multiselect(
                    "Filter Severity",
                    options=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                    default=["CRITICAL", "HIGH", "MEDIUM", "LOW"],
                )

            filtered_alerts = alerts_df[
                alerts_df["alert_type"].isin(sel_types) & alerts_df["severity"].isin(sel_sev)
            ]

            if filtered_alerts.empty:
                st.info("No alerts match the selected alert type and severity filters.")
            else:
                fig_al = px.histogram(
                    filtered_alerts,
                    x="manufacturing_unit",
                    color="alert_type",
                    barmode="group",
                    title="Active Alerts by Manufacturing Unit & Type",
                    labels={"manufacturing_unit": "", "count": "Alert Count", "alert_type": "Alert Type"},
                    color_discrete_map={
                        "High Priority Alert": STATUS_ALERT,
                        "Downtime Alert": "#9A9AA4",
                        "Anomaly Alert": ACCENT_PURPLE,
                        "Efficiency Alert": "#CFCFD8",
                    },
                )
                st.plotly_chart(apply_plotly_style(fig_al, 340), width="stretch")

                st.dataframe(filtered_alerts, width="stretch", hide_index=True)
                st.download_button(
                    "Export Alerts Report CSV",
                    data=filtered_alerts.to_csv(index=False).encode("utf-8"),
                    file_name="medtech_active_alerts.csv",
                    mime="text/csv",
                )

    # =======================================================================
    # PAGE 6: ETL & DATA QUALITY
    # =======================================================================
    elif page == "ETL & Data Quality":
        st.markdown('<div class="section-title">Pipeline Operations & Incremental Ingestion</div>', unsafe_allow_html=True)
        op1, op2, op3 = st.columns(3)
        with op1:
            if st.button("Re-run ETL Pipeline (Idempotent)", width="stretch"):
                try:
                    with st.spinner("Running Extract → Validate → Transform → Load..."):
                        res = run_etl_pipeline(db_path=db.db_path)
                        clear_data_cache()
                    st.success(
                        f"ETL run #{res['run_id']} succeeded! "
                        f"Inserted: {res['stats']['records_inserted']:,}, "
                        f"Skipped duplicates: {res['stats']['records_skipped_existing']:,}."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"ETL execution failed: {exc}")
        with op2:
            if st.button("Simulate New Incremental Batch", type="primary", width="stretch"):
                try:
                    with st.spinner("Generating incremental CSV batch with overlapping IDs & running ETL..."):
                        extracted_nums = (
                            db.fetch_production_records()["production_id"]
                            .astype(str)
                            .str.extract(r"(\d+)", expand=False)
                            .dropna()
                            .astype(int)
                        )
                        max_num = int(extracted_nums.max()) if not extracted_nums.empty else 0
                        batch_path = generate_incremental_batch(
                            num_new_records=250,
                            overlap_records=30,
                            start_id=max_num + 1,
                            output_path=RAW_DATA_DIR / f"medtech_batch_{max_num + 1}.csv",
                        )
                        res = run_etl_pipeline(file_paths=[batch_path], db_path=db.db_path)
                        run_and_persist_anomaly_detection(db_path=db.db_path, contamination=0.03)
                        clear_data_cache()
                    st.success(
                        f"Loaded `{batch_path.name}` → Inserted **{res['stats']['records_inserted']:,}** new records, "
                        f"safely skipped **{res['stats']['records_skipped_existing']:,}** existing duplicates!"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Incremental batch ingestion failed: {exc}")
        with op3:
            counts = db.fetch_table_row_counts()
            st.metric("SQLite Production Records", f"{counts['production_records']:,}", f"{counts['pipeline_runs']} ETL runs logged")

        # Latest DQ Report comparison (JSON primary, SQLite fallback)
        raw_dq: dict = {}
        clean_dq: dict = {}
        if DEFAULT_DQ_REPORT_JSON.exists():
            dq_payload = json.loads(DEFAULT_DQ_REPORT_JSON.read_text(encoding="utf-8"))
            raw_dq = dq_payload.get("raw_data_quality", {})
            clean_dq = dq_payload.get("cleaned_data_quality", {})
        else:
            dq_hist_fallback = db.fetch_data_quality_reports(limit=10)
            if not dq_hist_fallback.empty:
                raw_rows = dq_hist_fallback[dq_hist_fallback["stage"] == "RAW"]
                clean_rows = dq_hist_fallback[dq_hist_fallback["stage"] == "CLEANED"]
                if not raw_rows.empty:
                    raw_dq = json.loads(raw_rows.iloc[0]["summary_json"])
                if not clean_rows.empty:
                    clean_dq = json.loads(clean_rows.iloc[0]["summary_json"])

        if raw_dq and clean_dq:

            st.markdown('<div class="section-title">Latest Data Quality Validation Summary (Before vs After ETL)</div>', unsafe_allow_html=True)
            dq1, dq2, dq3, dq4 = st.columns(4)
            with dq1:
                render_kpi_card("Quality Score (Raw)", f"{raw_dq.get('quality_score_pct', 0):.2f}%", f"{raw_dq.get('total_issue_events', 0):,} issues detected", variant="warning", icon="alert_circle")
            with dq2:
                render_kpi_card("Quality Score (Cleaned)", f"{clean_dq.get('quality_score_pct', 0):.2f}%", f"{clean_dq.get('total_issue_events', 0):,} issues remaining", variant="success", icon="shield")
            with dq3:
                render_kpi_card("Duplicates Caught", f"{raw_dq.get('duplicate_records_count', 0):,}", "Exact rows & duplicate IDs", variant="accent", icon="layers")
            with dq4:
                render_kpi_card("Missing Values Imputed", f"{raw_dq.get('missing_values_count', 0):,}", "Imputed via product-group medians", icon="check")

            compare_df = pd.DataFrame(
                [
                    {"Check": "Missing Values", "RAW": raw_dq.get("missing_values_count", 0), "CLEANED": clean_dq.get("missing_values_count", 0)},
                    {"Check": "Duplicate Records/IDs", "RAW": raw_dq.get("duplicate_records_count", 0), "CLEANED": clean_dq.get("duplicate_records_count", 0)},
                    {"Check": "Invalid Production Qty", "RAW": raw_dq.get("invalid_production_qty_count", 0), "CLEANED": clean_dq.get("invalid_production_qty_count", 0)},
                    {"Check": "Negative Downtime", "RAW": raw_dq.get("negative_downtime_count", 0), "CLEANED": clean_dq.get("negative_downtime_count", 0)},
                    {"Check": "Incorrect Defect Qty", "RAW": raw_dq.get("incorrect_defect_qty_count", 0), "CLEANED": clean_dq.get("incorrect_defect_qty_count", 0)},
                    {"Check": "Negative Cost/Material", "RAW": raw_dq.get("negative_cost_or_material_count", 0), "CLEANED": clean_dq.get("negative_cost_or_material_count", 0)},
                ]
            )
            fig_dq = go.Figure()
            fig_dq.add_bar(name="Before Cleaning (RAW)", x=compare_df["Check"], y=compare_df["RAW"], marker_color="#D4D4DC")
            fig_dq.add_bar(name="After Cleaning (CLEANED)", x=compare_df["Check"], y=compare_df["CLEANED"], marker_color=ACCENT_PURPLE)
            fig_dq.update_layout(barmode="group", title="Data Quality Issues Detected: Raw vs Cleaned")
            st.plotly_chart(apply_plotly_style(fig_dq, 340), width="stretch")

        st.markdown('<div class="section-title">ETL Pipeline Execution Audit Log</div>', unsafe_allow_html=True)
        runs_df = db.fetch_pipeline_runs(limit=20)
        st.dataframe(runs_df, width="stretch", hide_index=True)

        with st.expander("View Raw Data Quality Report History (SQLite `data_quality_reports`)"):
            dq_hist = db.fetch_data_quality_reports(limit=20)
            if not dq_hist.empty and "summary_json" in dq_hist.columns:
                st.dataframe(dq_hist.drop(columns=["summary_json"]), width="stretch", hide_index=True)
            else:
                st.dataframe(dq_hist, width="stretch", hide_index=True)

        with st.expander("Inspect Sample Warehouse Records (`production_records`)"):
            st.dataframe(df.head(100), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
