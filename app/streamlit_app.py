"""SafeMix v6: Patient-first clinical medication safety web application."""

from __future__ import annotations

import base64
import html
import json
import math
import os
import re
import sys
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src import mcp_server  # noqa: E402
from src.assistant import (  # noqa: E402
    AssistantTurnResult,
    PrescriptionScanResult,
    SafeMixAssistant,
    build_default_providers,
    contains_urdu_script,
)
from src.catalog import GENERIC_TO_BRANDS  # noqa: E402
from src.explainability import render_highlighted_svg  # noqa: E402
from src.guardrails import format_tall_man  # noqa: E402
from src.inference import (  # noqa: E402
    CLINICAL_PRESETS,
    MODEL_MODE_HYBRID,
    REGIME_S0,
    REGIME_S1,
    SUPPORTED_MODEL_MODES,
    IMEPInferenceEngine,
    PairAnalysis,
    RegimenScreeningResult,
)
from src.mcp_server import (  # noqa: E402
    MCP_TOOL_CATALOG,
    explain_drug_pair_chemistry,
    get_mcp_client_config_json,
    recommend_safer_swaps,
    resolve_medicine_name,
    screen_prescription,
)
from src.recommender import AlternativeRecommendation  # noqa: E402
from src.storage import (  # noqa: E402
    HistoryEntry,
    SafeMixStore,
    UserProfile,
    format_doctor_summary_html,
    format_doctor_summary_text,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts"

# Refined clinical palette aligned with .streamlit/config.toml
COLOR_MAJOR = "#DC2626"
COLOR_MODERATE = "#D97706"
COLOR_MINOR = "#2563EB"
COLOR_SAFE = "#0F766E"
COLOR_NEUTRAL = "#64748B"

PLOTLY_CHART_CONFIG: dict[str, Any] = {"displayModeBar": False}

MODEL_DISPLAY_LABELS: dict[str, str] = {
    "DrugDegreeBaseline": "Degree",
    "LogisticRegression": "LogReg",
    "RandomForest": "RF",
    "XGBoost": "XGBoost",
    "SiameseGIN": "GIN",
    "SiameseGATv2": "GATv2",
    "HybridEnsemble": "Hybrid",
}

DISCLAIMER_TEXT = (
    "Academic Research Prototype Only — Not a Certified Medical Device. "
    "Always consult a licensed doctor or pharmacist before stopping or changing any medicine."
)

SCENARIO_CHIPS: dict[str, str] = {
    "Clarithromycin + Simvastatin": "Clarithromycin + Simvastatin (Major CYP3A4 DDI)",
    "Sildenafil + Nitroglycerin": "Sildenafil + Nitroglycerin (Severe Hypotension DDI)",
    "Ibuprofen + Naproxen": "Ibuprofen + Naproxen (ATC M01AE Duplicate Therapy)",
    "Hydralazine + Hydroxyzine": "Hydralazine + Hydroxyzine (ISMP LASA Name-Confusion)",
}

PATIENT_TABS: tuple[str, ...] = (
    "Check Medicines",
    "My History",
    "AI Connector",
)
CLINICIAN_TABS: tuple[str, ...] = (
    "Check Medicines",
    "My History",
    "AI Connector",
    "Benchmarks",
)

_SAFEMIX_LOGO_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="30" height="30" viewBox="0 0 24 24">'
    '<path fill="none" stroke="#0D9488" stroke-linecap="round" stroke-linejoin="round" '
    'stroke-width="2" d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 '
    '4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 '
    '19 5a1 1 0 0 1 1 1zM9 12h6m-3-3v6"/></svg>'
)

_CLAUDE_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 256 257">'
    '<path fill="#d97757" d="m50.228 170.321l50.357-28.257l.843-2.463l-.843-1.361h-2.462'
    "l-8.426-.518l-28.775-.778l-24.952-1.037l-24.175-1.296l-6.092-1.297L0 125.796l.583-3.759"
    "l5.12-3.434l7.324.648l16.202 1.101l24.304 1.685l17.629 1.037l26.118 2.722h4.148l.583-1.685"
    "l-1.426-1.037l-1.101-1.037l-25.147-17.045l-27.22-18.017l-14.258-10.37l-7.713-5.25"
    "l-3.888-4.925l-1.685-10.758l7-7.713l9.397.649l2.398.648l9.527 7.323l20.35 15.75L94.817 91.9"
    "l3.889 3.24l1.555-1.102l.195-.777l-1.75-2.917l-14.453-26.118l-15.425-26.572l-6.87-11.018"
    "l-1.814-6.61c-.648-2.723-1.102-4.991-1.102-7.778l7.972-10.823L71.42 0l10.63 1.426"
    "l4.472 3.888l6.61 15.101l10.694 23.786l16.591 32.34l4.861 9.592l2.592 8.879l.973 2.722"
    "h1.685v-1.556l1.36-18.211l2.528-22.36l2.463-28.776l.843-8.1l4.018-9.722l7.971-5.25"
    "l6.222 2.981l5.12 7.324l-.713 4.73l-3.046 19.768l-5.962 30.98l-3.889 20.739h2.268"
    "l2.593-2.593l10.499-13.934l17.628-22.036l7.778-8.749l9.073-9.657l5.833-4.601h11.018"
    "l8.1 12.055l-3.628 12.443l-11.342 14.388l-9.398 12.184l-13.48 18.147l-8.426 14.518"
    "l.778 1.166l2.01-.194l30.46-6.481l16.462-2.982l19.637-3.37l8.88 4.148l.971 4.213"
    "l-3.5 8.62l-20.998 5.184l-24.628 4.926l-36.682 8.685l-.454.324l.519.648l16.526 1.555"
    "l7.065.389h17.304l32.21 2.398l8.426 5.574l5.055 6.805l-.843 5.184l-12.962 6.611"
    "l-17.498-4.148l-40.83-9.721l-14-3.5h-1.944v1.167l11.666 11.406l21.387 19.314"
    "l26.767 24.887l1.36 6.157l-3.434 4.86l-3.63-.518l-23.526-17.693l-9.073-7.972"
    "l-20.545-17.304h-1.36v1.814l4.73 6.935l25.017 37.59l1.296 11.536l-1.814 3.76"
    "l-6.481 2.268l-7.13-1.297l-14.647-20.544l-15.1-23.138l-12.185-20.739l-1.49.843"
    "l-7.194 77.448l-3.37 3.953l-7.778 2.981l-6.48-4.925l-3.436-7.972l3.435-15.749"
    "l4.148-20.544l3.37-16.333l3.046-20.285l1.815-6.74l-.13-.454l-1.49.194l-15.295 20.999"
    "l-23.267 31.433l-18.406 19.702l-4.407 1.75l-7.648-3.954l.713-7.064l4.277-6.286"
    "l25.47-32.405l15.36-20.092l9.917-11.6l-.065-1.686h-.583L44.07 198.125l-12.055 1.555"
    'l-5.185-4.86l.648-7.972l2.463-2.593l20.35-13.999z"/></svg>'
)

_CHATGPT_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24">'
    '<path fill="#10A37F" d="M22.282 9.821a6 6 0 0 0-.516-4.91a6.05 6.05 0 0 0-6.51-2.9'
    "A6.065 6.065 0 0 0 4.981 4.18a6 6 0 0 0-3.998 2.9a6.05 6.05 0 0 0 .743 7.097"
    "a5.98 5.98 0 0 0 .51 4.911a6.05 6.05 0 0 0 6.515 2.9A6 6 0 0 0 13.26 24"
    "a6.06 6.06 0 0 0 5.772-4.206a6 6 0 0 0 3.997-2.9a6.06 6.06 0 0 0-.747-7.073"
    "M13.26 22.43a4.48 4.48 0 0 1-2.876-1.04l.141-.081l4.779-2.758a.8.8 0 0 0 .392-.681"
    "v-6.737l2.02 1.168a.07.07 0 0 1 .038.052v5.583a4.504 4.504 0 0 1-4.494 4.494"
    "M3.6 18.304a4.47 4.47 0 0 1-.535-3.014l.142.085l4.783 2.759a.77.77 0 0 0 .78 0"
    "l5.843-3.369v2.332a.08.08 0 0 1-.033.062L9.74 19.95a4.5 4.5 0 0 1-6.14-1.646"
    "M2.34 7.896a4.5 4.5 0 0 1 2.366-1.973V11.6a.77.77 0 0 0 .388.677l5.815 3.354"
    "l-2.02 1.168a.08.08 0 0 1-.071 0l-4.83-2.786A4.504 4.504 0 0 1 2.34 7.872z"
    "m16.597 3.855l-5.833-3.387L15.119 7.2a.08.08 0 0 1 .071 0l4.83 2.791"
    "a4.494 4.494 0 0 1-.676 8.105v-5.678a.79.79 0 0 0-.407-.667m2.01-3.023"
    "l-.141-.085l-4.774-2.782a.78.78 0 0 0-.785 0L9.409 9.23V6.897a.07.07 0 0 1 .028-.061"
    "l4.83-2.787a4.5 4.5 0 0 1 6.68 4.66zm-12.64 4.135l-2.02-1.164a.08.08 0 0 1-.038-.057"
    "V6.075a4.5 4.5 0 0 1 7.375-3.453l-.142.08L8.704 5.46a.8.8 0 0 0-.393.681z"
    'm1.097-2.365l2.602-1.5l2.607 1.5v2.999l-2.597 1.5l-2.607-1.5Z"/></svg>'
)

_GEMINI_ICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="28" height="28" viewBox="0 0 24 24">'
    '<defs><linearGradient id="gGem" x1="0" y1="0" x2="24" y2="24" '
    'gradientUnits="userSpaceOnUse"><stop offset="0%" stop-color="#4285F4"/>'
    '<stop offset="100%" stop-color="#8B5CF6"/></linearGradient></defs>'
    '<path fill="url(#gGem)" d="M11.04 19.32Q12 21.51 12 24q0-2.49.93-4.68'
    "q.96-2.19 2.58-3.81t3.81-2.55Q21.51 12 24 12q-2.49 0-4.68-.93"
    "a12.3 12.3 0 0 1-3.81-2.58a12.3 12.3 0 0 1-2.58-3.81Q12 2.49 12 0"
    "q0 2.49-.96 4.68q-.93 2.19-2.55 3.81a12.3 12.3 0 0 1-3.81 2.58"
    'Q2.49 12 0 12q2.49 0 4.68.96q2.19.93 3.81 2.55t2.55 3.81"/></svg>'
)

HISTORY_SOURCE_LABELS: dict[str, str] = {
    "manual": "Manual",
    "prescription_photo": "Photo Scan",
    "chatbot": "Assistant",
    "assistant": "Assistant",
}

_SEVERITY_RANK: dict[str, int] = {"Major": 3, "Moderate": 2, "Minor": 1, "None": 0}


def _read_secret(key: str) -> str:
    """Safely read a configuration secret from st.secrets (top-level or 1-level section) or os.environ."""
    try:
        if key in st.secrets:
            val = st.secrets[key]
            if val is not None:
                return str(val).strip()
        for section_key in st.secrets:
            section_val = st.secrets[section_key]
            if isinstance(section_val, Mapping) and key in section_val:
                nested = section_val[key]
                if nested is not None:
                    return str(nested).strip()
    except Exception:
        pass
    return os.environ.get(key, "").strip()


@st.cache_resource(show_spinner="Loading SafeMix clinical catalog and models...")
def load_engine() -> IMEPInferenceEngine:
    """Initialize and cache the CPU inference engine across Streamlit interactions."""
    return IMEPInferenceEngine(artifacts_dir=ARTIFACTS_DIR)


@st.cache_resource(show_spinner=False)
def load_store() -> SafeMixStore:
    """Initialize and cache the dual-backend user & history store."""
    database_url = _read_secret("DATABASE_URL") or None
    session_secret = _read_secret("SESSION_SECRET") or None
    return SafeMixStore(database_url=database_url, session_secret=session_secret)


def load_assistant() -> SafeMixAssistant:
    """Initialize the grounded multilingual assistant with live configured providers."""
    secret_keys = (
        "GROQ_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL",
        "OPENAI_VISION_MODEL",
    )
    creds = {k: v for k in secret_keys if (v := _read_secret(k))}
    return SafeMixAssistant(
        engine=load_engine(),
        providers=build_default_providers(creds),
    )


@st.cache_data(ttl=60)
def _load_json_artifact(path_str: str) -> dict[str, Any] | None:
    """Load an optional JSON benchmark artifact if present on disk."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_data(ttl=60)
def _load_csv_artifact(path_str: str) -> pd.DataFrame | None:
    """Load an optional CSV benchmark artifact if present on disk."""
    path = Path(path_str)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except (OSError, ValueError):
        return None


def _clean_svg(svg_xml: str) -> str:
    """Strip XML declaration so Streamlit renders crisp full-size native SVGs."""
    svg_start = svg_xml.find("<svg")
    return svg_xml[svg_start:] if svg_start != -1 else svg_xml


def _severity_color(severity_label: str, risk_index: float) -> str:
    """Map severity tier and Risk Index to the accessible clinical palette."""
    if risk_index < 0.20:
        return COLOR_SAFE
    if severity_label == "Major":
        return COLOR_MAJOR
    if severity_label == "Moderate":
        return COLOR_MODERATE
    if severity_label == "Minor":
        return COLOR_MINOR
    return COLOR_SAFE


def _apply_plotly_theme(fig: go.Figure) -> go.Figure:
    """Ensure transparent backgrounds so Plotly adapts natively to Streamlit light and dark modes."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _build_network_risk_figure(result: RegimenScreeningResult) -> go.Figure:
    """Build an interactive Plotly prescription risk graph with colored severity edges."""
    badges = result.drug_badges
    n = len(badges)
    positions: dict[str, tuple[float, float]] = {}
    for idx, badge in enumerate(badges):
        angle = (math.pi / 2.0) + (2.0 * math.pi * idx / max(n, 1))
        positions[badge.drug_name] = (math.cos(angle), math.sin(angle))

    fig = go.Figure()

    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_hover: list[str] = []
    mid_colors: list[str] = []

    for pair in result.pair_analyses:
        x0, y0 = positions[pair.drug_a]
        x1, y1 = positions[pair.drug_b]
        color = _severity_color(pair.severity_label, pair.risk_index)
        width = 2.5 + 6.5 * float(pair.risk_index)

        fig.add_trace(
            go.Scatter(
                x=[x0, x1],
                y=[y0, y1],
                mode="lines",
                line={"color": color, "width": width},
                hoverinfo="skip",
                showlegend=False,
            )
        )

        ref_note = pair.known_ddinter_severity or "Unlisted in DDInter"
        hover_html = (
            f"<b>{html.escape(pair.drug_a)} + {html.escape(pair.drug_b)}</b><br>"
            f"Severity: <b>{pair.severity_label}</b><br>"
            f"Risk index: <b>{pair.risk_index:.2f}</b><br>"
            f"Calibrated P(DDI): {pair.ddi_prob * 100:.0f}%<br>"
            f"Regime: {pair.regime_badge}<br>"
            f"DDInter reference: {ref_note}"
        )
        mid_x.append(0.5 * (x0 + x1))
        mid_y.append(0.5 * (y0 + y1))
        mid_hover.append(hover_html)
        mid_colors.append(color)

    if mid_x:
        fig.add_trace(
            go.Scatter(
                x=mid_x,
                y=mid_y,
                mode="markers+text",
                text=[f"{p.risk_index:.2f}" for p in result.pair_analyses],
                textposition="middle center",
                textfont={"size": 10, "color": "#FFFFFF"},
                marker={
                    "size": 28,
                    "color": mid_colors,
                    "line": {"color": "#FFFFFF", "width": 1.5},
                },
                hovertext=mid_hover,
                hoverinfo="text",
                showlegend=False,
            )
        )

    node_x: list[float] = []
    node_y: list[float] = []
    node_text: list[str] = []
    node_hover: list[str] = []
    node_colors: list[str] = []

    for badge in badges:
        x, y = positions[badge.drug_name]
        node_x.append(x)
        node_y.append(y)
        node_text.append(badge.drug_name)
        node_colors.append(COLOR_SAFE if badge.split == "train" else COLOR_MODERATE)
        atc_str = ", ".join(badge.atc_codes) if badge.atc_codes else "Unmapped"
        node_hover.append(
            f"<b>{html.escape(badge.drug_name)}</b><br>"
            f"Split: {badge.split} (deg {badge.train_degree})<br>"
            f"WHO ATC: {html.escape(atc_str)}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            textfont={"size": 13, "family": "IBM Plex Sans, sans-serif"},
            marker={
                "size": 30,
                "color": node_colors,
                "line": {"color": "#FFFFFF", "width": 2},
            },
            hovertext=node_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=360,
        margin={"l": 16, "r": 16, "t": 16, "b": 16},
        xaxis={"visible": False, "range": [-1.45, 1.45]},
        yaxis={"visible": False, "range": [-1.35, 1.45], "scaleanchor": "x", "scaleratio": 1},
    )
    return _apply_plotly_theme(fig)


# ---------------------------------------------------------------------------
# Auth, Chat Memory & History Helpers
# ---------------------------------------------------------------------------


def _login_user(store: SafeMixStore, user: UserProfile) -> None:
    """Persist authenticated user in session_state and signed URL query param."""
    st.session_state["auth_user"] = user
    st.session_state["last_saved_regimen_sig"] = None
    st.session_state["chat_loaded_user_id"] = None
    st.session_state.pop("new_connect_token", None)
    st.query_params["s"] = store.create_session_token(user)


def _logout_user() -> None:
    """Sign out cleanly and clear session query param so reload never rehydrates."""
    st.session_state["auth_user"] = None
    st.session_state["last_saved_regimen_sig"] = None
    st.session_state["chat_loaded_user_id"] = None
    st.session_state["chat_messages"] = []
    st.session_state.pop("new_connect_token", None)
    st.query_params.pop("s", None)


def _rehydrate_session(store: SafeMixStore) -> UserProfile | None:
    """Restore authenticated user from HMAC session token on browser/theme reload."""
    user = st.session_state.get("auth_user")
    if isinstance(user, UserProfile):
        return user

    token = st.query_params.get("s")
    if token:
        verified = store.verify_session_token(str(token))
        if verified is not None:
            st.session_state["auth_user"] = verified
            return verified
        st.query_params.pop("s", None)

    st.session_state["auth_user"] = None
    return None


def _ensure_chat_history_loaded(store: SafeMixStore, user: UserProfile | None) -> None:
    """Load persisted chat messages once per signed-in user session."""
    if user is None:
        if "chat_messages" not in st.session_state:
            st.session_state["chat_messages"] = []
        return

    if st.session_state.get("chat_loaded_user_id") == user.id:
        return

    records = store.list_chat_messages(user.id)
    st.session_state["chat_messages"] = [
        {
            "role": rec.role,
            "content": rec.content,
            "is_rtl_urdu": bool(contains_urdu_script(rec.content) or rec.language == "ur"),
        }
        for rec in records
    ]
    st.session_state["chat_loaded_user_id"] = user.id


def _clear_chat_history(store: SafeMixStore, user: UserProfile | None) -> None:
    """Clear in-session and persisted chat messages for the active user."""
    if user is not None:
        store.clear_chat_messages(user.id)
    st.session_state["chat_messages"] = []


def _get_saved_medicines(store: SafeMixStore, user: UserProfile) -> list[str]:
    """Return saved medicine cabinet for an authenticated user."""
    return store.get_saved_medicines(user.id)


def _set_saved_medicines(store: SafeMixStore, user: UserProfile, drugs: list[str]) -> list[str]:
    """Update saved medicine cabinet for an authenticated user."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for drug in drugs:
        name = drug.strip()
        if name and name.lower() not in seen:
            seen.add(name.lower())
            cleaned.append(name)
    return store.set_saved_medicines(user.id, cleaned)


def _get_history_entries(store: SafeMixStore, user: UserProfile) -> list[HistoryEntry]:
    """Return past check history entries for an authenticated user."""
    return store.list_history(user.id, limit=30)


def _delete_history_entry(store: SafeMixStore, user: UserProfile, entry_id: int) -> None:
    """Delete a single history entry for an authenticated user."""
    store.delete_history_entry(user.id, entry_id)


def _summarize_result_for_history(result: RegimenScreeningResult) -> tuple[float, str, str]:
    """Compute max_risk, top_severity, and a concise 1-line summary for check_history."""
    pairs = list(result.pair_analyses)
    if not pairs:
        return 0.0, "None", "No drug pairs evaluated."

    max_risk = max(float(p.risk_index) for p in pairs)
    top_pair = max(
        pairs,
        key=lambda p: (_SEVERITY_RANK.get(p.severity_label, 0), p.risk_index),
    )
    top_severity = top_pair.severity_label

    if top_severity == "Major" or top_pair.known_ddinter_severity == "Major":
        summary = f"Major interaction flagged between {top_pair.drug_a} and {top_pair.drug_b}."
    elif result.guardrails.stacking_alerts:
        alert = result.guardrails.stacking_alerts[0]
        summary = f"{alert.title} flagged for {' + '.join(alert.drugs)}."
    elif result.guardrails.atc_duplicates:
        dup = result.guardrails.atc_duplicates[0]
        summary = f"Duplicate therapy flagged: {dup.drug_a} + {dup.drug_b} ({dup.shared_code})."
    elif result.guardrails.lasa_alerts:
        lasa = result.guardrails.lasa_alerts[0]
        summary = f"Look-alike sound-alike alert: {lasa.drug_a} / {lasa.drug_b}."
    elif top_severity == "Moderate" or max_risk >= 0.35:
        summary = f"Moderate interaction flagged between {top_pair.drug_a} and {top_pair.drug_b}."
    else:
        summary = f"No known major conflicts across {len(result.drugs)} medicines."
    return max_risk, top_severity, summary


def _record_history_if_new(
    store: SafeMixStore,
    user: UserProfile | None,
    result: RegimenScreeningResult,
    source: str = "manual",
) -> None:
    """Persist screening history only when the (user_id, sorted drugs) signature changes."""
    if user is None or len(result.drugs) < 2:
        return
    sig = (user.id, tuple(sorted(result.drugs)))
    if st.session_state.get("last_saved_regimen_sig") == sig:
        return

    max_risk, top_severity, summary_text = _summarize_result_for_history(result)
    store.add_history_entry(
        user_id=user.id,
        drugs=list(result.drugs),
        max_risk=max_risk,
        top_severity=top_severity,
        summary_text=summary_text,
        source=source,
    )
    st.session_state["last_saved_regimen_sig"] = sig


# ---------------------------------------------------------------------------
# Widget Callbacks & Formatters
# ---------------------------------------------------------------------------


def _apply_swap(target_drug: str, rec: AlternativeRecommendation) -> None:
    """Replace target_drug with rec.candidate_drug via button on_click callback."""
    prev_drugs = list(st.session_state.get("selected_drugs", []))
    new_drugs = [
        rec.candidate_drug if d.lower() == target_drug.lower() else d for d in prev_drugs
    ]
    st.session_state["last_swap"] = {
        "from": target_drug,
        "to": rec.candidate_drug,
        "before_risk": float(rec.original_regimen_max_risk),
        "after_risk": float(rec.new_regimen_max_risk),
        "note": rec.clinical_note,
        "prev_drugs": prev_drugs,
    }
    st.session_state["selected_drugs"] = new_drugs
    st.session_state["active_scenario"] = None


def _on_undo_swap() -> None:
    """Restore previous regimen from last_swap via button on_click callback."""
    last_swap = st.session_state.get("last_swap")
    if isinstance(last_swap, dict) and last_swap.get("prev_drugs"):
        st.session_state["selected_drugs"] = list(last_swap["prev_drugs"])
        st.session_state["last_swap"] = None
        _sync_scenario_pill()


def _format_drug_option(drug_name: str) -> str:
    """Display canonical generic name with brand aliases in search, keeping canonical value."""
    brands = GENERIC_TO_BRANDS.get(drug_name.strip().lower())
    if brands:
        return f"{drug_name} ({', '.join(brands)})"
    return drug_name


def _format_confidence_caption(pair: PairAnalysis) -> str:
    """Format a single concise OOD / regime trust caption for the top pair."""
    if pair.ood_low_confidence:
        return f"Confidence: {pair.confidence_tier}"
    if pair.known_ddinter_severity is not None:
        return f"Confidence: Known DDInter ({pair.known_ddinter_severity})"
    if pair.regime_badge == REGIME_S0:
        return "Confidence: Warm (S0)"
    if pair.regime_badge == REGIME_S1:
        return f"Confidence: Half-Cold (S1 · nearest training similarity {pair.min_train_tanimoto:.2f})"
    return f"Confidence: Cold (S2 · nearest similarity {pair.min_train_tanimoto:.2f} — verify manually)"


def _sync_scenario_pill() -> None:
    """Sync the scenario pill selection with the current medication list."""
    current_set = {d.lower() for d in st.session_state.get("selected_drugs", [])}
    matched: str | None = None
    for chip_label, preset_key in SCENARIO_CHIPS.items():
        if {d.lower() for d in CLINICAL_PRESETS[preset_key]["drugs"]} == current_set:
            matched = chip_label
            break
    st.session_state["active_scenario"] = matched


def _on_scenario_change() -> None:
    """Sync the regimen multiselect and clear swap banner when a scenario chip is clicked."""
    chosen = st.session_state.get("active_scenario")
    st.session_state["last_swap"] = None
    if chosen in SCENARIO_CHIPS:
        preset_key = SCENARIO_CHIPS[chosen]
        st.session_state["selected_drugs"] = list(CLINICAL_PRESETS[preset_key]["drugs"])


def _on_regimen_change() -> None:
    """Clear swap banner and sync scenario chip when the user edits the medication list."""
    st.session_state["last_swap"] = None
    _sync_scenario_pill()


def _on_theme_change() -> None:
    """Persist the selected theme mode in query parameters for native Streamlit sync."""
    mode = st.session_state.get("ui_theme_mode", "System")
    if mode == "Light":
        st.query_params["theme"] = "light"
    else:
        st.query_params.pop("theme", None)


def _rank_safe_swaps(result: RegimenScreeningResult) -> list[tuple[str, AlternativeRecommendation]]:
    """Return strictly-safer intra-class swap recommendations ranked deterministically."""
    has_warfarin = any(d.lower() == "warfarin" for d in result.drugs)
    ranked_swaps: list[tuple[str, AlternativeRecommendation]] = [
        (target, rec)
        for target, recs in result.recommendations.items()
        for rec in recs
        if not rec.introduces_major_ddi
        and not rec.introduces_atc_duplicate
        and rec.delta_max_risk >= 0.05
    ]
    ranked_swaps.sort(
        key=lambda item: (
            item[1].introduces_major_ddi,
            item[1].introduces_atc_duplicate,
            0 if (has_warfarin and item[1].candidate_drug.lower() == "acetaminophen") else 1,
            item[1].therapeutic_priority_rank,
            -round(item[1].delta_max_risk, 2),
            round(item[1].new_regimen_max_risk, 4),
            item[1].candidate_drug.lower(),
        )
    )
    return ranked_swaps


def _pair_is_chemically_explainable(pair: PairAnalysis) -> bool:
    """Return True if a pair has meaningful 2D chemical attribution highlights to display."""
    is_low_or_none = (
        pair.severity_label in ("None", "Low")
        or pair.ood_low_confidence
        or (pair.known_ddinter_severity is None and pair.risk_index < 0.15)
    )
    if is_low_or_none:
        return False
    if pair.confidence_tier.startswith("Clinical Rule") and pair.ddi_prob < 0.30:
        return False
    return True


def _render_simple_chemical_picture(
    engine: IMEPInferenceEngine,
    drug_a: str,
    drug_b: str,
    key_prefix: str = "patient",
) -> None:
    """Render frameless 2D RDKit highlighted structures with a 1-sentence plain explanation."""
    try:
        explanation = engine.explain_pair(drug_a, drug_b, method="shap")
    except ValueError:
        st.caption("Chemical picture is unavailable for this medicine pair.")
        return

    st.caption(
        "Highlighted red and orange parts show the chemical groups that can react together."
    )
    c1, c2 = st.columns(2, gap="medium")
    for col, sub_attr in ((c1, explanation.drug_a), (c2, explanation.drug_b)):
        with col:
            st.markdown(f"**{sub_attr.drug_name}**")
            st.image(
                _clean_svg(sub_attr.svg),
                width="stretch",
                alt=(
                    f"2D chemical structure of {sub_attr.drug_name} with highlighted "
                    f"interaction pattern ({key_prefix})"
                ),
            )


def _render_patient_verdict_panel(
    engine: IMEPInferenceEngine,
    result: RegimenScreeningResult,
) -> None:
    """Render a plain-English traffic-light verdict panel designed for elderly patients."""
    major_pairs = [
        p
        for p in result.pair_analyses
        if p.severity_label == "Major" or p.known_ddinter_severity == "Major"
    ]
    top_pair = max(result.pair_analyses, key=lambda p: p.risk_index)
    high_stacking = [a for a in result.guardrails.stacking_alerts if a.severity in ("Major", "High")]

    flagged_pair: PairAnalysis | None = None
    is_flagged = False

    with st.container(border=True):
        if major_pairs:
            top = max(major_pairs, key=lambda p: p.risk_index)
            flagged_pair = top
            is_flagged = True
            st.badge("Danger — Do Not Take Together", color="red", icon=":material/dangerous:")
            st.markdown(
                f"**{top.drug_a} + {top.drug_b}** can cause a serious reaction if taken together."
            )
            if top.clinical_mechanism:
                st.caption(top.clinical_mechanism)
            if len(major_pairs) > 1:
                st.caption(
                    f"{len(major_pairs)} serious medicine conflicts were found in this list."
                )
        elif high_stacking:
            alert = high_stacking[0]
            is_flagged = True
            st.badge("Danger — Do Not Take Together", color="red", icon=":material/dangerous:")
            st.markdown(f"**{' + '.join(alert.drugs)}** — {alert.title}.")
            st.caption(alert.mechanism)
        elif result.guardrails.atc_duplicates:
            dup = result.guardrails.atc_duplicates[0]
            is_flagged = True
            st.badge("Caution — Ask Your Doctor", color="orange", icon=":material/warning:")
            st.markdown(
                f"**{dup.drug_a} + {dup.drug_b}** belong to the same medicine group "
                f"({dup.class_description}). Taking both may double your dose."
            )
        elif result.guardrails.lasa_alerts:
            lasa = result.guardrails.lasa_alerts[0]
            is_flagged = True
            st.badge("Caution — Ask Your Doctor", color="orange", icon=":material/warning:")
            st.markdown(
                f"**{format_tall_man(lasa.drug_a)}** and **{format_tall_man(lasa.drug_b)}** "
                "have very similar names. Double-check the labels so you do not mix them up."
            )
        elif result.guardrails.stacking_alerts:
            alert = result.guardrails.stacking_alerts[0]
            is_flagged = True
            st.badge("Caution — Ask Your Doctor", color="orange", icon=":material/warning:")
            st.markdown(f"**{' + '.join(alert.drugs)}** — {alert.mechanism}")
        elif (
            top_pair.severity_label == "Moderate"
            or top_pair.known_ddinter_severity == "Moderate"
            or top_pair.risk_index >= 0.35
        ):
            flagged_pair = top_pair
            is_flagged = True
            st.badge("Caution — Ask Your Doctor", color="orange", icon=":material/warning:")
            st.markdown(
                f"**{top_pair.drug_a} + {top_pair.drug_b}** may interact. "
                "Ask your doctor or pharmacist before taking them together."
            )
            if top_pair.clinical_mechanism:
                st.caption(top_pair.clinical_mechanism)
        elif top_pair.ood_low_confidence:
            st.badge("Caution — Ask Your Doctor", color="orange", icon=":material/warning:")
            st.markdown(
                f"SafeMix has limited records for **{top_pair.drug_a} + {top_pair.drug_b}**. "
                "Please confirm this combination with your pharmacist."
            )
        else:
            st.badge("No Known Conflict", color="green", icon=":material/check_circle:")
            st.markdown(
                f"No known conflicts were found among your {len(result.drugs)} medicines. "
                "Always follow your doctor's directions."
            )

        ranked_swaps = _rank_safe_swaps(result)
        if ranked_swaps:
            top_target, top_rec = ranked_swaps[0]
            st.markdown(
                f"Safer option to discuss with your doctor: replace **{top_target}** "
                f"with **{top_rec.candidate_drug}**."
            )
            if top_rec.clinical_note:
                st.caption(top_rec.clinical_note)

        with st.container(horizontal=True, vertical_alignment="center"):
            if ranked_swaps:
                top_target, top_rec = ranked_swaps[0]
                st.button(
                    f"Try Safer Option: {top_rec.candidate_drug}",
                    type="primary",
                    icon=":material/swap_horiz:",
                    key="patient_primary_swap_btn",
                    on_click=_apply_swap,
                    args=(top_target, top_rec),
                )

    # Keep chemical expander outside the bordered container (no nested borders)
    if is_flagged and flagged_pair is not None and _pair_is_chemically_explainable(flagged_pair):
        with st.expander(
            "See Chemical Picture (Why SafeMix flagged this)",
            expanded=False,
            icon=":material/science:",
        ):
            _render_simple_chemical_picture(
                engine,
                flagged_pair.drug_a,
                flagged_pair.drug_b,
                key_prefix="patient_verdict",
            )


def _render_doctor_verdict_panel(result: RegimenScreeningResult) -> None:
    """Render the full clinical verdict panel with calibrated ML metrics and guardrails."""
    major_pairs = [
        p
        for p in result.pair_analyses
        if p.severity_label == "Major" or p.known_ddinter_severity == "Major"
    ]
    top_pair = max(result.pair_analyses, key=lambda p: p.risk_index)

    primary_kind = "low"
    with st.container(border=True):
        if major_pairs:
            primary_kind = "major"
            top = max(major_pairs, key=lambda p: p.risk_index)
            st.badge("Major interaction", color="red", icon=":material/dangerous:")
            db_part = (
                f"Clinical DB/Rule: {top.known_ddinter_severity} · "
                if top.known_ddinter_severity
                else ""
            )
            st.markdown(
                f"**{top.drug_a} + {top.drug_b}** — "
                f"{db_part}Risk {top.risk_index:.2f} · ML prob {top.ddi_prob * 100:.0f}%"
            )
            if top.clinical_mechanism:
                st.caption(top.clinical_mechanism)
            if len(major_pairs) > 1:
                st.caption(f"{len(major_pairs)} major pairs flagged in this regimen.")
        elif result.guardrails.stacking_alerts:
            primary_kind = "stacking"
            alert = result.guardrails.stacking_alerts[0]
            badge_color = "red" if alert.severity in ("Major", "High") else "orange"
            st.badge(alert.title, color=badge_color, icon=":material/warning:")
            st.markdown(f"**{' + '.join(alert.drugs)}** — {alert.mechanism}")
        elif result.guardrails.atc_duplicates:
            primary_kind = "atc"
            dup = result.guardrails.atc_duplicates[0]
            st.badge("Duplicate therapy", color="orange", icon=":material/content_copy:")
            st.markdown(
                f"**{dup.drug_a} + {dup.drug_b}** — "
                f"ATC {dup.shared_code} — {dup.class_description}"
            )
        elif result.guardrails.lasa_alerts:
            primary_kind = "lasa"
            lasa = result.guardrails.lasa_alerts[0]
            st.badge("Look-alike sound-alike", color="orange", icon=":material/visibility:")
            st.markdown(
                f"**{format_tall_man(lasa.drug_a)} + {format_tall_man(lasa.drug_b)}** — {lasa.note}"
            )
            st.caption(
                f"Levenshtein similarity {lasa.levenshtein_similarity:.2f} · "
                f"Phonetic match: {lasa.phonetic_match}"
            )
        elif top_pair.ood_low_confidence:
            primary_kind = "ood_low_conf"
            st.badge("Low confidence — insufficient evidence", color="blue", icon=":material/help:")
            st.markdown(
                f"**{top_pair.drug_a} + {top_pair.drug_b}** — "
                f"No known DDInter record; nearest training similarity is low "
                f"({top_pair.min_train_tanimoto:.2f}). Calibrated risk {top_pair.risk_index:.2f}."
            )
        elif (
            top_pair.severity_label == "Moderate"
            or top_pair.known_ddinter_severity == "Moderate"
            or top_pair.risk_index >= 0.35
        ):
            primary_kind = "moderate"
            st.badge("Moderate interaction", color="orange", icon=":material/warning:")
            db_part = (
                f"Clinical DB/Rule: {top_pair.known_ddinter_severity} · "
                if top_pair.known_ddinter_severity
                else ""
            )
            st.markdown(
                f"**{top_pair.drug_a} + {top_pair.drug_b}** — "
                f"{db_part}Risk {top_pair.risk_index:.2f} · ML prob {top_pair.ddi_prob * 100:.0f}%"
            )
            if top_pair.clinical_mechanism:
                st.caption(top_pair.clinical_mechanism)
        else:
            st.badge("No known interaction", color="green", icon=":material/check_circle:")
            st.markdown(
                f"Screened {len(result.pair_analyses)} pair(s) with max risk {top_pair.risk_index:.2f} "
                "and no duplicate-therapy or name-confusion conflicts."
            )

        secondary_notes: list[str] = []
        stack_start = 1 if primary_kind == "stacking" else 0
        for alert in result.guardrails.stacking_alerts[stack_start:]:
            secondary_notes.append(
                f"{alert.title} ({' + '.join(alert.drugs)}): {alert.mechanism}"
            )
        dup_start = 1 if primary_kind == "atc" else 0
        for dup in result.guardrails.atc_duplicates[dup_start:]:
            secondary_notes.append(
                f"ATC duplicate ({dup.shared_code}): {dup.drug_a} + {dup.drug_b} — {dup.class_description}"
            )
        lasa_start = 1 if primary_kind == "lasa" else 0
        for lasa in result.guardrails.lasa_alerts[lasa_start:]:
            secondary_notes.append(
                f"ISMP LASA alert: {format_tall_man(lasa.drug_a)} vs. {format_tall_man(lasa.drug_b)} ({lasa.note})"
            )
        if result.guardrails.catalog_lasa_warnings:
            warn_names = ", ".join(
                f"{format_tall_man(w.drug_a)}/{format_tall_man(w.drug_b)}"
                for w in result.guardrails.catalog_lasa_warnings[:3]
            )
            secondary_notes.append(f"External ISMP look-alike caution: {warn_names}")
        for note in secondary_notes:
            st.caption(note)

        st.caption(_format_confidence_caption(top_pair))
        if top_pair.confidence_tier.startswith("Clinical Rule") and top_pair.ddi_prob < 0.30:
            st.caption(
                f"Deterministic clinical pharmacology rule overrode the 2D structural ML model "
                f"(ML prob {top_pair.ddi_prob * 100:.0f}% — electrolyte/transporter/PD risk is not captured by 2D graph alone)."
            )

        ranked_swaps = _rank_safe_swaps(result)
        if ranked_swaps:
            top_target, top_rec = ranked_swaps[0]
            st.markdown(
                f"Recommended: replace **{top_target}** with **{top_rec.candidate_drug}** "
                f"(risk {top_rec.original_regimen_max_risk:.2f} → {top_rec.new_regimen_max_risk:.2f})"
            )
            if top_rec.clinical_note:
                st.caption(top_rec.clinical_note)
            st.button(
                f"Swap to {top_rec.candidate_drug}",
                type="primary",
                icon=":material/swap_horiz:",
                key="primary_swap_btn",
                on_click=_apply_swap,
                args=(top_target, top_rec),
            )

            if len(ranked_swaps) > 1:
                with st.expander(f"{len(ranked_swaps) - 1} more alternatives", expanded=False):
                    for idx, (alt_target, alt_rec) in enumerate(ranked_swaps[1:]):
                        c_info, c_btn = st.columns([3.0, 1.3], vertical_alignment="center")
                        with c_info:
                            st.markdown(
                                f"**{alt_rec.candidate_drug}** for {alt_target} · "
                                f"risk {alt_rec.original_regimen_max_risk:.2f} → "
                                f"{alt_rec.new_regimen_max_risk:.2f}"
                            )
                            st.caption(alt_rec.clinical_note)
                        with c_btn:
                            st.button(
                                f"Swap to {alt_rec.candidate_drug}",
                                key=f"alt_swap_btn_{idx}_{alt_target}_{alt_rec.candidate_drug}",
                                on_click=_apply_swap,
                                args=(alt_target, alt_rec),
                            )
        elif primary_kind in ("major", "moderate"):
            st.caption(
                "No lower-risk intra-class swap available — manage via clinical monitoring or dose adjustment."
            )


def _render_molecules_section(engine: IMEPInferenceEngine, pair: PairAnalysis) -> None:
    """Render side-by-side RDKit 2D molecules with SHAP/GATv2 switcher."""
    is_low_or_none = (
        pair.severity_label in ("None", "Low")
        or pair.ood_low_confidence
        or (pair.known_ddinter_severity is None and pair.risk_index < 0.15)
    )
    if is_low_or_none:
        st.info(
            "No significant interaction signals detected for this pair.",
            icon=":material/check_circle:",
        )
        return

    if pair.confidence_tier.startswith("Clinical Rule") and pair.ddi_prob < 0.30:
        st.info(
            f"**Flagged by Clinical Pharmacology Rule** (2D ML probability was {pair.ddi_prob * 100:.0f}%): "
            f"{pair.clinical_mechanism or 'Pharmacodynamic/transporter interaction not captured by 2D molecular structure alone.'} "
            "2D atom-level SHAP/GATv2 highlights are suppressed to avoid misleading structural attribution.",
            icon=":material/clinical_notes:",
        )
        return

    hdr_left, hdr_right = st.columns([2.5, 1.5], vertical_alignment="center")
    with hdr_left:
        st.header("Why this was flagged")
    with hdr_right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            xai_choice = st.segmented_control(
                "Attribution",
                options=["SHAP", "GATv2"],
                default="SHAP",
                required=True,
                key="xai_method",
                label_visibility="collapsed",
            )

    method_key = "shap" if xai_choice == "SHAP" else "gatv2"
    explanation = engine.explain_pair(pair.drug_a, pair.drug_b, method=method_key)
    st.caption(
        "Highlight legend: **red/orange/amber atoms** = strongest positive contributors to predicted "
        "interaction risk; **unhighlighted** = minimal contribution."
    )

    c1, c2 = st.columns(2, gap="medium")
    for col, sub_attr in ((c1, explanation.drug_a), (c2, explanation.drug_b)):
        with col:
            with st.container(border=True):
                st.markdown(f"**{sub_attr.drug_name}**")
                st.image(
                    _clean_svg(sub_attr.svg),
                    width="stretch",
                    alt=(
                        f"2D molecular structure of {sub_attr.drug_name} with "
                        f"{explanation.method} substructure attribution highlights"
                    ),
                )
                st.caption(f"Canonical SMILES: `{sub_attr.canonical_smiles}`")


# ---------------------------------------------------------------------------
# Tab 1: Check Medicines
# ---------------------------------------------------------------------------


def _render_prescription_scanner(assistant: SafeMixAssistant) -> None:
    """Render in-memory prescription photo upload/camera OCR expander."""
    with st.expander("Scan a prescription photo", expanded=False, icon=":material/photo_camera:"):
        capture_mode = st.radio(
            "Photo source",
            options=["Upload Photo", "Take Photo"],
            horizontal=True,
            key="rx_capture_mode",
            label_visibility="collapsed",
        )
        st.caption("PNG, JPG, or WEBP up to 5 MB. Compressed in memory and never stored.")

        img_file: Any = None
        if capture_mode == "Take Photo":
            img_file = st.camera_input(
                "Take a photo of your prescription or medicine strip",
                key="rx_camera_input",
            )
        else:
            img_file = st.file_uploader(
                "Upload prescription or medicine photo",
                type=["png", "jpg", "jpeg", "webp"],
                key="rx_file_uploader",
            )

        if img_file is not None:
            if st.button(
                "Read medicines from photo",
                type="primary",
                icon=":material/photo_camera:",
                key="rx_scan_btn",
            ):
                with st.spinner("Reading medicine names from photo..."):
                    scan: PrescriptionScanResult = assistant.extract_medicines_from_image(
                        img_file.getvalue()
                    )
                st.session_state["last_scan_result"] = scan

        last_scan: PrescriptionScanResult | None = st.session_state.get("last_scan_result")
        if last_scan is not None:
            if last_scan.matched_drugs:
                st.success(
                    f"Recognized {len(last_scan.matched_drugs)} medicine(s): "
                    f"{', '.join(last_scan.matched_drugs)}",
                    icon=":material/check_circle:",
                )
                if len(last_scan.matched_drugs) > 5:
                    chosen_scan_drugs = st.multiselect(
                        "Select up to 5 medicines to check",
                        options=last_scan.matched_drugs,
                        default=last_scan.matched_drugs[:5],
                        max_selections=5,
                        key="rx_scan_select_5",
                    )
                else:
                    chosen_scan_drugs = list(last_scan.matched_drugs)

                if st.button(
                    "Check these medicines",
                    type="primary",
                    icon=":material/medication:",
                    key="rx_apply_scan_btn",
                    disabled=len(chosen_scan_drugs) < 1,
                ):
                    st.session_state["_pending_drugs"] = list(chosen_scan_drugs[:5])
                    st.session_state["pending_history_source"] = "prescription_photo"
                    st.rerun()
            elif last_scan.provider_used == "rejected":
                st.error(
                    last_scan.notes
                    or "Image was rejected. Please upload a valid PNG, JPG, or WEBP under 5 MB.",
                    icon=":material/error:",
                )
            else:
                st.warning(
                    last_scan.notes
                    or "No recognized medicines found in the photo. Try a clearer photo or type names above.",
                    icon=":material/warning:",
                )
            if last_scan.unmatched_names:
                st.caption(
                    f"Unrecognized text from photo: {', '.join(last_scan.unmatched_names)}"
                )


def _render_clinician_model_controls(engine: IMEPInferenceEngine) -> None:
    """Render inference model selector and custom SMILES registration for Doctor/Viva mode."""
    with st.expander("Model & custom SMILES settings", expanded=False, icon=":material/tune:"):
        st.selectbox(
            "Inference model",
            options=list(SUPPORTED_MODEL_MODES),
            key="model_mode",
        )
        st.divider()
        st.markdown("**Add custom SMILES (unseen S2 compound)**")
        if len(st.session_state.get("selected_drugs", [])) >= 5:
            st.warning("5 of 5 medications selected. Remove one before adding.")
        c_name, c_smi = st.columns(2)
        with c_name:
            custom_name = st.text_input(
                "Compound name",
                placeholder="e.g., NovelNSAID-01",
                key="custom_smiles_name",
            )
        with c_smi:
            custom_smiles = st.text_input(
                "SMILES",
                placeholder="e.g., CC(=O)Oc1ccc(F)cc1C(=O)O",
                key="custom_smiles_str",
            )
        if st.button("Add custom compound", icon=":material/add:", key="add_custom_smiles_btn"):
            try:
                badge = engine.register_custom_smiles(custom_name, custom_smiles)
                current = list(st.session_state.get("selected_drugs", []))
                if badge.drug_name in current:
                    st.toast(f"Updated {badge.drug_name}.", icon=":material/check_circle:")
                    st.rerun()
                elif len(current) >= 5:
                    st.warning(
                        f"Registered {badge.drug_name}, but 5 of 5 drugs are already selected."
                    )
                else:
                    current.append(badge.drug_name)
                    st.session_state["_pending_drugs"] = current
                    st.toast(
                        f"Added {badge.drug_name} as unseen S2 drug.",
                        icon=":material/check_circle:",
                    )
                    st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def _render_check_medicines_tab(
    engine: IMEPInferenceEngine,
    store: SafeMixStore,
    assistant: SafeMixAssistant,
    available_drugs: list[str],
    user: UserProfile | None,
    clinician_mode: bool,
) -> None:
    """Tab 1: Prescription safety check, photo OCR, traffic-light verdict, and XAI."""
    if user is not None:
        saved_meds = _get_saved_medicines(store, user)
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button(
                f"Load My Medicines ({len(saved_meds)})",
                icon=":material/medical_services:",
                key="load_my_meds_btn",
                disabled=len(saved_meds) == 0,
            ):
                st.session_state["_pending_drugs"] = list(saved_meds[:5])
                st.rerun()
            if st.button(
                "Save to My Medicines",
                icon=":material/bookmark:",
                key="save_my_meds_btn",
                disabled=len(st.session_state.get("selected_drugs", [])) == 0,
            ):
                _set_saved_medicines(store, user, list(st.session_state["selected_drugs"]))
                st.toast("Saved to My Medicines.", icon=":material/check_circle:")
                st.rerun()

    selected_drugs = st.multiselect(
        "Medications",
        options=available_drugs,
        key="selected_drugs",
        max_selections=5,
        format_func=_format_drug_option,
        on_change=_on_regimen_change,
        label_visibility="collapsed",
        placeholder="Type medicine name (e.g., Panadol, Disprin, Warfarin, Risek)",
    )

    with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
        with st.popover("Demo examples", icon=":material/science:"):
            st.caption("Load a clinical demo pair")
            for chip_label, preset_key in SCENARIO_CHIPS.items():
                if st.button(
                    chip_label,
                    width="stretch",
                    key=f"demo_example_{chip_label}",
                ):
                    st.session_state["_pending_drugs"] = list(CLINICAL_PRESETS[preset_key]["drugs"])
                    st.rerun()

    _render_prescription_scanner(assistant)

    if clinician_mode:
        _render_clinician_model_controls(engine)

    if len(selected_drugs) < 2:
        st.info(
            "Select at least two medicines above, pick an example, or scan a prescription photo.",
            icon=":material/medication:",
        )
        return

    # Live Swap Confirmation Banner
    last_swap = st.session_state.get("last_swap")
    if isinstance(last_swap, dict):
        with st.container(border=True):
            if clinician_mode:
                swap_msg = (
                    f"Swapped {last_swap['from']} → {last_swap['to']} · "
                    f"Risk dropped {last_swap['before_risk']:.2f} → {last_swap['after_risk']:.2f}"
                )
            else:
                swap_msg = (
                    f"Changed {last_swap['from']} to {last_swap['to']} — "
                    "this combination is safer."
                )
            st.success(swap_msg, icon=":material/check_circle:")
            if last_swap.get("note"):
                st.caption(str(last_swap["note"]))
            st.button(
                "Undo swap" if clinician_mode else "Undo change",
                icon=":material/undo:",
                key="undo_swap_btn",
                on_click=_on_undo_swap,
            )

    model_mode = str(st.session_state.get("model_mode", MODEL_MODE_HYBRID))
    try:
        result = engine.screen_regimen(
            selected_drugs,
            model_mode=model_mode,
            compute_recommendations=True,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    st.session_state["last_screening_result"] = result
    history_source = str(st.session_state.pop("pending_history_source", "manual"))
    _record_history_if_new(store, user, result, source=history_source)

    if not clinician_mode:
        _render_patient_verdict_panel(engine, result)
        return

    _render_doctor_verdict_panel(result)

    # Adaptive 2-drug vs. 3-5 drug switcher in Doctor / Viva mode
    sorted_pairs = sorted(result.pair_analyses, key=lambda p: p.risk_index, reverse=True)
    if len(result.drugs) == 2:
        _render_molecules_section(engine, sorted_pairs[0])
    else:
        pair_map = {f"{p.drug_a} + {p.drug_b}": p for p in sorted_pairs}
        switcher_options = [*pair_map.keys(), "Network graph"]
        if st.session_state.get("poly_view_choice") not in switcher_options:
            st.session_state["poly_view_choice"] = switcher_options[0]

        poly_choice = st.segmented_control(
            "Inspect pair or network",
            options=switcher_options,
            required=True,
            key="poly_view_choice",
            label_visibility="collapsed",
        )
        if poly_choice == "Network graph":
            max_risk = max((p.risk_index for p in result.pair_analyses), default=0.0)
            fig = _build_network_risk_figure(result)
            st.plotly_chart(
                fig,
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CHART_CONFIG,
                alt=(
                    f"Interaction risk network for {', '.join(result.drugs)} showing "
                    f"{len(result.pair_analyses)} pairwise risk edges up to {max_risk:.2f}."
                ),
            )
        else:
            _render_molecules_section(engine, pair_map[str(poly_choice)])


# ---------------------------------------------------------------------------
# Tab 2: Ask Assistant
# ---------------------------------------------------------------------------


def _render_rtl_urdu_html(text: str) -> None:
    """Safely render Urdu-script text right-to-left with readable senior typography."""
    safe_html = html.escape(text).replace("\n", "<br>")
    st.markdown(
        (
            '<div dir="rtl" lang="ur" '
            "style=\"font-family: 'Noto Naskh Arabic', 'Segoe UI', Tahoma, sans-serif; "
            'font-size: 1.15rem; line-height: 1.9;">'
            f"{safe_html}</div>"
        ),
        unsafe_allow_html=True,
    )


def _execute_chat_turn(
    assistant: SafeMixAssistant,
    store: SafeMixStore,
    user: UserProfile | None,
    prompt_text: str,
    active_drugs: list[str],
    language_pref: str,
) -> None:
    """Run one grounded assistant turn, persist chat memory, and record history."""
    messages: list[dict[str, Any]] = list(st.session_state.get("chat_messages", []))
    prior_history = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in messages
        if m.get("role") in ("user", "assistant")
    ]
    user_is_rtl = contains_urdu_script(prompt_text)
    messages.append(
        {
            "role": "user",
            "content": prompt_text,
            "is_rtl_urdu": user_is_rtl,
        }
    )
    if user is not None:
        store.add_chat_message(
            user.id,
            "user",
            prompt_text,
            "ur" if user_is_rtl else language_pref,
        )

    turn: AssistantTurnResult = assistant.chat_turn(
        user_message=prompt_text,
        active_drugs=active_drugs,
        language_pref=language_pref,
        chat_history=prior_history,
    )

    top_pair_a: str | None = None
    top_pair_b: str | None = None
    is_flagged = False
    if turn.screening_result is not None and turn.screening_result.pair_analyses:
        top_pair = max(
            turn.screening_result.pair_analyses,
            key=lambda p: (_SEVERITY_RANK.get(p.severity_label, 0), p.risk_index),
        )
        top_pair_a = top_pair.drug_a
        top_pair_b = top_pair.drug_b
        is_flagged = _pair_is_chemically_explainable(top_pair)
        st.session_state["last_screening_result"] = turn.screening_result
        _record_history_if_new(store, user, turn.screening_result, source="chatbot")

    reply_is_rtl = bool(turn.is_rtl_urdu or contains_urdu_script(turn.reply_text))
    if user is not None:
        store.add_chat_message(
            user.id,
            "assistant",
            turn.reply_text,
            "ur" if reply_is_rtl else language_pref,
        )

    messages.append(
        {
            "role": "assistant",
            "content": turn.reply_text,
            "is_rtl_urdu": reply_is_rtl,
            "engine_verified": turn.screening_result is not None,
            "engine_latency_ms": float(turn.engine_latency_ms),
            "provider_used": turn.provider_used,
            "injection_blocked": bool(turn.injection_blocked),
            "top_pair_a": top_pair_a,
            "top_pair_b": top_pair_b,
            "is_flagged": is_flagged,
        }
    )
    st.session_state["chat_messages"] = messages


def _md_to_safe_html(text: str) -> str:
    """Convert basic markdown to safe HTML for chat bubbles."""
    escaped = html.escape(text.strip())
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<em>\1</em>", escaped)
    escaped = re.sub(
        r"`([^`]+)`",
        r'<code style="padding:1px 5px;border-radius:4px;background:rgba(128,128,128,0.16);'
        r'font-size:0.88em;">\1</code>',
        escaped,
    )
    lines = escaped.splitlines()
    out: list[str] = []
    in_list = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("- ") or stripped.startswith("• "):
            if not in_list:
                out.append('<ul style="margin:0.35rem 0 0.35rem 1.15rem;padding:0;">')
                in_list = True
            out.append(f'<li style="margin:0.18rem 0;">{stripped[2:]}</li>')
        else:
            if in_list:
                out.append("</ul>")
                in_list = False
            if stripped == "":
                out.append('<div style="height:0.45rem;"></div>')
            else:
                out.append(f'<div style="margin:0.12rem 0;">{line}</div>')
    if in_list:
        out.append("</ul>")
    return "".join(out)


def _render_chat_bubble(
    role: str,
    content: str,
    *,
    is_rtl: bool = False,
    injection_blocked: bool = False,
) -> None:
    """Render a ChatGPT-style message: compact user pill on right, open assistant prose on left."""
    body_html = _md_to_safe_html(content)
    rtl_style = (
        "direction:rtl;text-align:right;font-family:'Noto Nastaliq Urdu','IBM Plex Sans',sans-serif;"
        "line-height:2.05;"
        if is_rtl
        else "line-height:1.65;"
    )
    if role == "user":
        st.html(
            f"""
            <div style="max-width:760px;margin:0.85rem auto;display:flex;justify-content:flex-end;">
              <div style="max-width:min(72%,520px);background:#0D9488;color:#FFFFFF;
                          padding:0.65rem 1.05rem;border-radius:20px;
                          font-size:0.96rem;word-break:break-word;{rtl_style}">
                {body_html}
              </div>
            </div>
            """
        )
    else:
        avatar_img = _svg_img(_SAFEMIX_LOGO_SVG, "SafeMix", 18)
        guard_html = (
            '<div style="margin-top:0.6rem;padding-top:0.45rem;'
            'border-top:1px solid rgba(128,128,128,0.2);font-size:0.78rem;opacity:0.75;">'
            "Safety guardrail active — verified SafeMix clinical verdict enforced."
            "</div>"
            if injection_blocked
            else ""
        )
        st.html(
            f"""
            <div style="max-width:760px;margin:1.05rem auto;display:flex;
                        justify-content:flex-start;align-items:flex-start;gap:0.85rem;">
              <div style="flex-shrink:0;width:28px;height:28px;border-radius:50%;
                          background:rgba(13,148,136,0.12);border:1px solid rgba(13,148,136,0.25);
                          display:flex;align-items:center;justify-content:center;margin-top:2px;">
                {avatar_img}
              </div>
              <div style="flex:1;min-width:0;max-width:68ch;padding:0.1rem 0;
                          font-size:0.97rem;word-break:break-word;{rtl_style}">
                {body_html}
                {guard_html}
              </div>
            </div>
            """
        )


def _render_ask_assistant_tab(
    engine: IMEPInferenceEngine,
    store: SafeMixStore,
    assistant: SafeMixAssistant,
    user: UserProfile | None,
) -> None:
    """Tab 2: ChatGPT-style grounded multilingual clinical assistant."""
    active_drugs = list(st.session_state.get("selected_drugs", []))
    messages: list[dict[str, Any]] = st.session_state.get("chat_messages", [])

    if messages or active_drugs:
        ctx_col, new_col = st.columns([3.0, 1.0], vertical_alignment="center")
        with ctx_col:
            if active_drugs:
                st.caption(f"Medicines in context: {', '.join(active_drugs)}")
        with new_col:
            if messages:
                with st.container(
                    horizontal=True,
                    horizontal_alignment="right",
                    vertical_alignment="center",
                ):
                    if st.button(
                        "New chat",
                        icon=":material/edit_square:",
                        key="new_chat_btn",
                    ):
                        _clear_chat_history(store, user)
                        st.rerun()

    starter_prompt: str | None = None
    if not messages:
        st.html(
            """
            <div style="text-align:center;padding:2.25rem 0 1.25rem 0;">
              <h2 style="margin:0 0 0.45rem 0;font-size:1.65rem;font-weight:600;
                         letter-spacing:-0.015em;">How can I help with your medicines?</h2>
              <p style="margin:0;opacity:0.74;font-size:0.96rem;">
                Ask about interactions, safer options, or attach a prescription photo
                — in English, Urdu, or Roman Urdu.
              </p>
            </div>
            """
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            if st.button(
                "Check my medicines",
                icon=":material/medication:",
                width="stretch",
                key="starter_check_current",
            ):
                starter_prompt = (
                    f"Please check my current medicines ({', '.join(active_drugs)}) and explain "
                    "any risks simply."
                    if active_drugs
                    else "Please check my current medicines and explain how to stay safe."
                )
        with s2:
            if st.button(
                "Find a safer option",
                icon=":material/swap_horiz:",
                width="stretch",
                key="starter_safer_option",
            ):
                starter_prompt = (
                    f"Are there safer alternatives for my current medicines "
                    f"({', '.join(active_drugs)})?"
                    if active_drugs
                    else "How can I find a safer alternative when two medicines interact?"
                )
        with s3:
            if st.button(
                "Explain side effects simply",
                icon=":material/info:",
                width="stretch",
                key="starter_side_effects",
            ):
                starter_prompt = (
                    f"Explain the main risks and side effects of {', '.join(active_drugs)} "
                    "in simple, easy-to-follow words."
                    if active_drugs
                    else "Explain common medicine interaction warning signs in simple words."
                )

    if starter_prompt is not None:
        with st.spinner("Checking with SafeMix..."):
            _execute_chat_turn(
                assistant=assistant,
                store=store,
                user=user,
                prompt_text=starter_prompt,
                active_drugs=active_drugs,
                language_pref="auto",
            )
        st.rerun()

    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "assistant"))
        content = str(msg.get("content", ""))
        is_rtl = bool(msg.get("is_rtl_urdu") or contains_urdu_script(content))
        _render_chat_bubble(
            role,
            content,
            is_rtl=is_rtl,
            injection_blocked=bool(role == "assistant" and msg.get("injection_blocked")),
        )

        if (
            role == "assistant"
            and msg.get("top_pair_a")
            and msg.get("top_pair_b")
            and msg.get("is_flagged")
        ):
            with st.expander(
                "See Chemical Picture",
                expanded=False,
                icon=":material/science:",
            ):
                _render_simple_chemical_picture(
                    engine,
                    str(msg["top_pair_a"]),
                    str(msg["top_pair_b"]),
                    key_prefix=f"chat_{idx}",
                )

    prompt = st.chat_input(
        "Message SafeMix...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
        key="assistant_chat_input",
    )
    if prompt is not None:
        text = str(getattr(prompt, "text", "") or "").strip()
        files = list(getattr(prompt, "files", None) or [])
        if files:
            uploaded = files[0]
            with st.spinner("Reading prescription photo and checking with SafeMix..."):
                scan = assistant.extract_medicines_from_image(uploaded.getvalue())
            if scan.provider_used == "rejected":
                st.error(
                    scan.notes
                    or "Image was rejected. Please upload a valid PNG, JPG, or WEBP under 5 MB.",
                    icon=":material/error:",
                )
            elif scan.matched_drugs:
                scan_drugs = list(scan.matched_drugs[:5])
                turn_prompt = (
                    text
                    if text
                    else (
                        f"I attached a prescription photo and found: {', '.join(scan_drugs)}. "
                        "Are these safe to take together?"
                    )
                )
                with st.spinner("Checking with SafeMix..."):
                    _execute_chat_turn(
                        assistant=assistant,
                        store=store,
                        user=user,
                        prompt_text=turn_prompt,
                        active_drugs=scan_drugs,
                        language_pref="auto",
                    )
                st.rerun()
            elif text:
                st.warning(
                    scan.notes or "No recognized medicines found in that photo.",
                    icon=":material/warning:",
                )
                with st.spinner("Checking with SafeMix..."):
                    _execute_chat_turn(
                        assistant=assistant,
                        store=store,
                        user=user,
                        prompt_text=text,
                        active_drugs=active_drugs,
                        language_pref="auto",
                    )
                st.rerun()
            else:
                st.warning(
                    scan.notes or "No recognized medicines found in that photo.",
                    icon=":material/warning:",
                )
        elif text:
            with st.spinner("Checking with SafeMix..."):
                _execute_chat_turn(
                    assistant=assistant,
                    store=store,
                    user=user,
                    prompt_text=text,
                    active_drugs=active_drugs,
                    language_pref="auto",
                )
            st.rerun()


@st.dialog("SafeMix Assistant", width="large")
def _render_quick_chat_dialog(
    store: SafeMixStore,
    assistant: SafeMixAssistant,
    user: UserProfile | None,
) -> None:
    """ChatGPT-style full-visibility modal launched from the bottom-right SafeMix button."""
    st.html(
        """
        <style>
          [data-testid="stDialog"] div[role="dialog"] {
            width: min(920px, 94vw) !important;
            max-width: 94vw !important;
            max-height: 90vh !important;
            margin-top: 2.5vh !important;
            margin-bottom: 2.5vh !important;
          }
          [data-testid="stDialog"] button[aria-label="Close"] {
            width: 36px !important;
            height: 36px !important;
            border-radius: 999px !important;
            border: 1px solid rgba(128, 128, 128, 0.34) !important;
            opacity: 0.92 !important;
          }
          [data-testid="stDialog"] button[aria-label="Close"]:hover {
            background: rgba(128, 128, 128, 0.16) !important;
            opacity: 1 !important;
          }
          .st-key-quick_chat_scroll_box {
            height: min(480px, calc(88vh - 230px)) !important;
            max-height: min(480px, calc(88vh - 230px)) !important;
          }
        </style>
        """
    )

    active_drugs = list(st.session_state.get("selected_drugs", []))
    messages: list[dict[str, Any]] = st.session_state.get("chat_messages", [])

    hdr_left, hdr_right = st.columns([3.0, 1.0], vertical_alignment="center")
    with hdr_left:
        if active_drugs:
            st.caption(f"Medicines in context: {', '.join(active_drugs)}")
        else:
            st.caption("Grounded clinical chat · English, اردو, Roman Urdu")
    with hdr_right:
        if messages:
            with st.container(
                horizontal=True,
                horizontal_alignment="right",
                vertical_alignment="center",
            ):
                if st.button(
                    "New chat",
                    icon=":material/edit_square:",
                    key="quick_new_chat_btn",
                ):
                    _clear_chat_history(store, user)
                    st.rerun(scope="fragment")

    quick_prompt: str | None = None
    with st.container(height=360, border=False, key="quick_chat_scroll_box"):
        if not messages:
            st.html(
                """
                <div style="max-width:640px;margin:0 auto;text-align:center;padding:3.25rem 0 1.25rem 0;">
                  <h3 style="margin:0 0 0.4rem 0;font-size:1.45rem;font-weight:600;
                             letter-spacing:-0.015em;">
                    How can I help with your medicines?
                  </h3>
                  <p style="margin:0;opacity:0.74;font-size:0.94rem;">
                    Ask about interactions, safer options, or attach a prescription photo — in English, Urdu, or Roman Urdu.
                  </p>
                </div>
                """
            )
            q1, q2, q3 = st.columns(3)
            with q1:
                if st.button(
                    "Check my medicines",
                    icon=":material/medication:",
                    width="stretch",
                    key="quick_starter_check",
                ):
                    quick_prompt = (
                        f"Please check my current medicines ({', '.join(active_drugs)}) and "
                        "explain any risks simply."
                        if active_drugs
                        else "Please check my current medicines and explain how to stay safe."
                    )
            with q2:
                if st.button(
                    "Find a safer option",
                    icon=":material/swap_horiz:",
                    width="stretch",
                    key="quick_starter_safer",
                ):
                    quick_prompt = (
                        f"Are there safer alternatives for my current medicines "
                        f"({', '.join(active_drugs)})?"
                        if active_drugs
                        else "How can I find a safer alternative when two medicines interact?"
                    )
            with q3:
                if st.button(
                    "Explain side effects simply",
                    icon=":material/info:",
                    width="stretch",
                    key="quick_starter_effects",
                ):
                    quick_prompt = (
                        f"Explain the main risks and side effects of {', '.join(active_drugs)} "
                        "in simple, easy-to-follow words."
                        if active_drugs
                        else "Explain common medicine interaction warning signs in simple words."
                    )
        else:
            for msg in messages[-20:]:
                role = str(msg.get("role", "assistant"))
                content = str(msg.get("content", ""))
                is_rtl = bool(msg.get("is_rtl_urdu") or contains_urdu_script(content))
                _render_chat_bubble(
                    role,
                    content,
                    is_rtl=is_rtl,
                    injection_blocked=bool(role == "assistant" and msg.get("injection_blocked")),
                )

    if quick_prompt is not None:
        with st.spinner("Checking with SafeMix..."):
            _execute_chat_turn(
                assistant=assistant,
                store=store,
                user=user,
                prompt_text=quick_prompt,
                active_drugs=active_drugs,
                language_pref="auto",
            )
        st.rerun(scope="fragment")

    dialog_prompt = st.chat_input(
        "Message SafeMix...",
        accept_file=True,
        file_type=["png", "jpg", "jpeg", "webp"],
        key="quick_chat_input",
    )
    if dialog_prompt is not None:
        text = str(getattr(dialog_prompt, "text", "") or "").strip()
        files = list(getattr(dialog_prompt, "files", None) or [])
        if files:
            uploaded = files[0]
            with st.spinner("Reading prescription photo and checking with SafeMix..."):
                scan = assistant.extract_medicines_from_image(uploaded.getvalue())
            if scan.provider_used == "rejected":
                st.error(
                    scan.notes
                    or "Image was rejected. Please upload a valid PNG, JPG, or WEBP under 5 MB.",
                    icon=":material/error:",
                )
            elif scan.matched_drugs:
                scan_drugs = list(scan.matched_drugs[:5])
                turn_prompt = (
                    text
                    if text
                    else (
                        f"I attached a prescription photo and found: {', '.join(scan_drugs)}. "
                        "Are these safe to take together?"
                    )
                )
                with st.spinner("Checking with SafeMix..."):
                    _execute_chat_turn(
                        assistant=assistant,
                        store=store,
                        user=user,
                        prompt_text=turn_prompt,
                        active_drugs=scan_drugs,
                        language_pref="auto",
                    )
                st.rerun(scope="fragment")
            elif text:
                st.warning(
                    scan.notes or "No recognized medicines found in that photo.",
                    icon=":material/warning:",
                )
                with st.spinner("Checking with SafeMix..."):
                    _execute_chat_turn(
                        assistant=assistant,
                        store=store,
                        user=user,
                        prompt_text=text,
                        active_drugs=active_drugs,
                        language_pref="auto",
                    )
                st.rerun(scope="fragment")
            else:
                st.warning(
                    scan.notes or "No recognized medicines found in that photo.",
                    icon=":material/warning:",
                )
        elif text:
            with st.spinner("Checking with SafeMix..."):
                _execute_chat_turn(
                    assistant=assistant,
                    store=store,
                    user=user,
                    prompt_text=text,
                    active_drugs=active_drugs,
                    language_pref="auto",
                )
            st.rerun(scope="fragment")


def _render_floating_chat_fab(
    store: SafeMixStore,
    assistant: SafeMixAssistant,
    user: UserProfile | None,
) -> None:
    """Render fixed bottom-right floating SafeMix Assistant launcher outside Ask Assistant tab."""
    st.html(
        """
        <style>
          .st-key-safemix_fab {
            position: fixed;
            bottom: 24px;
            right: 24px;
            z-index: 999;
            width: auto !important;
          }
          .st-key-safemix_fab button {
            border-radius: 999px !important;
            padding: 0.6rem 1.15rem !important;
            box-shadow: 0 6px 20px rgba(11, 94, 88, 0.28) !important;
          }
        </style>
        """
    )
    with st.container(key="safemix_fab"):
        if st.button(
            "Ask SafeMix",
            icon=":material/chat:",
            type="primary",
            key="floating_chat_fab",
        ):
            _render_quick_chat_dialog(store, assistant, user)


# ---------------------------------------------------------------------------
# Tab 3: My History
# ---------------------------------------------------------------------------


def _history_badge(top_severity: str, max_risk: float) -> tuple[str, str, str]:
    """Return (label, color, material_icon) for a history entry traffic-light badge."""
    if top_severity == "Major" or max_risk >= 0.55:
        return "Danger", "red", ":material/dangerous:"
    if top_severity == "Moderate" or max_risk >= 0.35:
        return "Caution", "orange", ":material/warning:"
    return "Safe", "green", ":material/check_circle:"


def _format_history_date(iso_str: str) -> str:
    """Format an ISO-8601 timestamp into a clean human-readable date string."""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%b %d, %Y · %H:%M UTC")
    except ValueError:
        return iso_str


def _render_my_history_tab(
    engine: IMEPInferenceEngine,
    store: SafeMixStore,
    user: UserProfile | None,
) -> None:
    """Tab 3: Saved medicine cabinet, past checks with Re-check, and Doctor Visit Summary."""
    if user is None:
        with st.container(border=True):
            st.subheader("Keep track of your medicines")
            st.markdown(
                "Sign in to save your daily medicines, review past safety checks, download "
                "summaries for your doctor, and sync with Claude, ChatGPT, or Gemini."
            )
            if st.button(
                "Sign in",
                type="primary",
                icon=":material/login:",
                key="history_signin_btn",
            ):
                st.switch_page(st.session_state["_pages"]["login"])
        return

    # 1. My Saved Medicines
    st.subheader("My Saved Medicines")
    saved_meds = _get_saved_medicines(store, user)
    if saved_meds:
        st.markdown(" · ".join(f"**{m}**" for m in saved_meds))
        with st.container(horizontal=True, vertical_alignment="center"):
            if st.button(
                "Load into Checker",
                type="primary",
                icon=":material/medication:",
                key="hist_load_saved_btn",
            ):
                st.session_state["_pending_drugs"] = list(saved_meds[:5])
                st.session_state["_pending_tab"] = "Check Medicines"
                st.rerun()
            if st.button(
                "Clear Saved",
                icon=":material/delete:",
                key="hist_clear_saved_btn",
            ):
                _set_saved_medicines(store, user, [])
                st.toast("Cleared saved medicines.", icon=":material/check_circle:")
                st.rerun()
    else:
        st.caption(
            "No saved medicines yet. Select your medicines on the Check Medicines tab and click "
            "**Save to My Medicines**."
        )

    st.divider()

    # 2. Doctor Visit Summary
    st.subheader("Doctor Visit Summary")
    summary_result: RegimenScreeningResult | None = st.session_state.get("last_screening_result")
    selected_drugs = list(st.session_state.get("selected_drugs", []))
    if summary_result is None and len(selected_drugs) >= 2:
        try:
            summary_result = engine.screen_regimen(
                selected_drugs,
                model_mode=str(st.session_state.get("model_mode", MODEL_MODE_HYBRID)),
                compute_recommendations=True,
            )
        except ValueError:
            summary_result = None

    if summary_result is not None:
        st.caption(f"Ready for current regimen: {', '.join(summary_result.drugs)}")
        txt_report = format_doctor_summary_text(user.display_name, summary_result)
        html_report = format_doctor_summary_html(user.display_name, summary_result)
        d1, d2 = st.columns(2)
        with d1:
            st.download_button(
                "Download Summary (.txt)",
                data=txt_report,
                file_name="safemix_doctor_summary.txt",
                mime="text/plain",
                icon=":material/download:",
                width="stretch",
                key="download_summary_txt",
            )
        with d2:
            st.download_button(
                "Download Printable Summary (.html)",
                data=html_report,
                file_name="safemix_doctor_summary.html",
                mime="text/html",
                icon=":material/download:",
                width="stretch",
                key="download_summary_html",
            )
    else:
        st.caption("Screen at least two medicines to generate a downloadable Doctor Visit Summary.")

    st.divider()

    # 3. Past Safety Checks
    st.subheader("Past Safety Checks")
    entries = _get_history_entries(store, user)
    if not entries:
        st.info("No past safety checks recorded yet.", icon=":material/history:")
        return

    for entry in entries:
        label, color, icon = _history_badge(entry.top_severity, entry.max_risk)
        source_label = HISTORY_SOURCE_LABELS.get(entry.source, entry.source.title())
        with st.container(border=True):
            top_left, top_right = st.columns([2.6, 1.4], vertical_alignment="center")
            with top_left:
                st.badge(label, color=color, icon=icon)
                st.markdown(f"**{', '.join(entry.drugs)}**")
            with top_right:
                with st.container(
                    horizontal=True,
                    horizontal_alignment="right",
                    vertical_alignment="center",
                ):
                    if st.button(
                        "Re-check",
                        icon=":material/refresh:",
                        key=f"recheck_entry_{entry.id}",
                    ):
                        st.session_state["_pending_drugs"] = list(entry.drugs[:5])
                        st.session_state["_pending_tab"] = "Check Medicines"
                        st.rerun()
                    if st.button(
                        "",
                        icon=":material/delete:",
                        key=f"delete_entry_{entry.id}",
                        help="Delete this entry",
                    ):
                        _delete_history_entry(store, user, entry.id)
                        st.rerun()

            if entry.summary_text:
                st.caption(entry.summary_text)
            st.caption(f"{_format_history_date(entry.created_at)} · Source: {source_label}")


# ---------------------------------------------------------------------------
# Tab 4: Benchmarks (Doctor / Viva Mode)
# ---------------------------------------------------------------------------


def _render_benchmarks_view() -> None:
    """View 4: Dynamic S0/S1/S2 benchmarks, calibration, ablations, PyTDC, and error analysis."""
    eda_stats = _load_json_artifact(str(ARTIFACTS_DIR / "eda_stats.json"))
    bench_df = _load_csv_artifact(str(ARTIFACTS_DIR / "benchmark_table.csv"))
    cal_audit = _load_json_artifact(str(ARTIFACTS_DIR / "calibration_audit.json"))
    ablation = _load_json_artifact(str(ARTIFACTS_DIR / "ablation_neg_sampling.json"))
    pytdc_bench = _load_json_artifact(str(ARTIFACTS_DIR / "pytdc_secondary_benchmark.json"))
    err_cases = _load_json_artifact(str(ARTIFACTS_DIR / "error_analysis_s1_s2.json"))

    if not any([eda_stats, bench_df is not None, cal_audit, ablation, pytdc_bench, err_cases]):
        st.info(
            "Benchmark artifacts are not present in artifacts/. "
            "Export Kaggle GPU evaluation files into artifacts/ to populate live charts.",
            icon=":material/analytics:",
        )
        return

    section = st.segmented_control(
        "Benchmark section",
        options=["Overview & S0–S2", "Calibration", "Ablations & PyTDC", "Error analysis"],
        default="Overview & S0–S2",
        required=True,
        key="benchmark_section",
        label_visibility="collapsed",
    )

    if section == "Overview & S0–S2":
        if eda_stats:
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                st.metric("Filtered pairs", f"{int(eda_stats.get('filtered_pairs', 0)):,}")
            with e2:
                st.metric("Catalog drugs", f"{int(eda_stats.get('filtered_unique_drugs', 0)):,}")
            with e3:
                st.metric(
                    "SMILES coverage", f"{float(eda_stats.get('smiles_coverage_pct', 0.0)):.1f}%"
                )
            with e4:
                st.metric(
                    "Murcko scaffolds", f"{int(eda_stats.get('unique_murcko_scaffolds', 0)):,}"
                )

        if bench_df is not None and not bench_df.empty:
            regimes = ["S0", "S1", "S2"]
            palette = [COLOR_SAFE, COLOR_MODERATE, COLOR_MAJOR]

            fig_auprc = go.Figure()
            for reg, color in zip(regimes, palette, strict=True):
                sub = bench_df[bench_df["regime"] == reg]
                short_models = [MODEL_DISPLAY_LABELS.get(str(m), str(m)) for m in sub["model"]]
                fig_auprc.add_trace(
                    go.Bar(name=reg, x=short_models, y=sub["auprc"], marker_color=color)
                )
            fig_auprc.update_layout(
                title="AUPRC across S0 (warm), S1 (half-cold), S2 (full-cold)",
                barmode="group",
                yaxis={"range": [0.0, 1.02], "title": "AUPRC"},
                margin={"t": 40, "b": 60, "l": 45, "r": 20},
                height=340,
            )
            st.plotly_chart(
                _apply_plotly_theme(fig_auprc),
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CHART_CONFIG,
                alt="Comparison of model AUPRC across S0 warm, S1 half-cold, and S2 full-cold splits.",
            )

            fig_rec = go.Figure()
            for reg, color in zip(regimes, palette, strict=True):
                sub = bench_df[bench_df["regime"] == reg]
                short_models = [MODEL_DISPLAY_LABELS.get(str(m), str(m)) for m in sub["model"]]
                fig_rec.add_trace(
                    go.Bar(
                        name=reg,
                        x=short_models,
                        y=sub["recall_at_5_fpr"],
                        marker_color=color,
                    )
                )
            fig_rec.update_layout(
                title="Recall @ 5% FPR across S0, S1, S2",
                barmode="group",
                yaxis={"range": [0.0, 1.02], "title": "Recall @ 5% FPR"},
                margin={"t": 40, "b": 60, "l": 45, "r": 20},
                height=340,
            )
            st.plotly_chart(
                _apply_plotly_theme(fig_rec),
                width="stretch",
                theme="streamlit",
                config=PLOTLY_CHART_CONFIG,
                alt="Comparison of Recall at 5 percent false positive rate across models and S0 to S2 splits.",
            )

            st.dataframe(
                bench_df,
                width="stretch",
                hide_index=True,
                alt="Full S0, S1, and S2 benchmark metrics table across all evaluated models.",
            )

    elif section == "Calibration":
        if not cal_audit:
            st.info("No calibration audit artifact found in artifacts/.")
            return
        model_names = list(cal_audit.keys())
        default_idx = model_names.index("XGBoost") if "XGBoost" in model_names else 0
        sel_model = st.selectbox(
            "Model",
            options=model_names,
            index=default_idx,
            format_func=lambda m: MODEL_DISPLAY_LABELS.get(m, m),
            key="cal_model_select",
        )
        splits_data = cal_audit[sel_model].get("splits", {})
        display_name = MODEL_DISPLAY_LABELS.get(sel_model, sel_model)

        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Perfect",
                line={"dash": "dash", "color": "#94A3B8"},
            )
        )
        for reg, color in (("S0", COLOR_SAFE), ("S1", COLOR_MODERATE), ("S2", COLOR_MAJOR)):
            reg_info = splits_data.get(reg)
            if not reg_info:
                continue
            for mode_key, dash_style, suffix in (
                ("reliability_raw", "dot", "Raw"),
                ("reliability_cal", "solid", "Calibrated"),
            ):
                bins = reg_info.get(mode_key, {})
                counts = bins.get("bin_counts", [])
                confs = bins.get("bin_confidences", [])
                accs = bins.get("bin_accuracies", [])
                xs = [c for c, cnt in zip(confs, counts) if cnt > 0]
                ys = [a for a, cnt in zip(accs, counts) if cnt > 0]
                if xs:
                    fig_rel.add_trace(
                        go.Scatter(
                            x=xs,
                            y=ys,
                            mode="lines+markers",
                            name=f"{reg} ({suffix})",
                            line={"color": color, "dash": dash_style},
                        )
                    )
        fig_rel.update_layout(
            title=f"Reliability curves — {display_name}",
            xaxis={"title": "Mean predicted confidence", "range": [0, 1]},
            yaxis={"title": "Empirical positive fraction", "range": [0, 1]},
            margin={"t": 40, "b": 60, "l": 45, "r": 20},
            height=340,
        )
        st.plotly_chart(
            _apply_plotly_theme(fig_rel),
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CHART_CONFIG,
            alt=f"Raw and calibrated reliability curves for {display_name} across S0, S1, and S2 splits.",
        )

        ece_regimes = [r for r in ("S0", "S1", "S2") if r in splits_data]
        fig_ece = go.Figure()
        fig_ece.add_trace(
            go.Bar(
                name="ECE (raw)",
                x=ece_regimes,
                y=[splits_data[r].get("ece_raw", 0.0) for r in ece_regimes],
                marker_color=COLOR_NEUTRAL,
            )
        )
        fig_ece.add_trace(
            go.Bar(
                name="ECE (calibrated)",
                x=ece_regimes,
                y=[splits_data[r].get("ece_cal", 0.0) for r in ece_regimes],
                marker_color=COLOR_SAFE,
            )
        )
        fig_ece.update_layout(
            title=f"Calibration drift (ECE) — {display_name}",
            barmode="group",
            yaxis={"title": "Expected calibration error"},
            margin={"t": 40, "b": 60, "l": 45, "r": 20},
            height=320,
        )
        st.plotly_chart(
            _apply_plotly_theme(fig_ece),
            width="stretch",
            theme="streamlit",
            config=PLOTLY_CHART_CONFIG,
            alt=f"Expected calibration error before and after calibration for {display_name} across S0, S1, and S2.",
        )

    elif section == "Ablations & PyTDC":
        if ablation:
            abl_rows: list[dict[str, Any]] = []
            for cfg_name, models_dict in ablation.items():
                for mname, reg_dict in models_dict.items():
                    for reg, metrics in reg_dict.items():
                        abl_rows.append(
                            {
                                "Sampling": cfg_name,
                                "Model": MODEL_DISPLAY_LABELS.get(mname, mname),
                                "Regime": reg,
                                "AUPRC": metrics.get("auprc"),
                                "AUROC": metrics.get("auroc"),
                                "Recall@5%FPR": metrics.get("recall_at_5_fpr"),
                            }
                        )
            if abl_rows:
                abl_df = pd.DataFrame(abl_rows)
                fig_abl = go.Figure()
                for cfg_name, color in (
                    ("uniform_1to1", COLOR_MINOR),
                    ("uniform_1to3", COLOR_MODERATE),
                    ("degree_matched_1to1", COLOR_SAFE),
                ):
                    sub = abl_df[(abl_df["Sampling"] == cfg_name) & (abl_df["Model"] == "XGBoost")]
                    if not sub.empty:
                        fig_abl.add_trace(
                            go.Bar(
                                name=cfg_name,
                                x=sub["Regime"],
                                y=sub["AUPRC"],
                                marker_color=color,
                            )
                        )
                fig_abl.update_layout(
                    title="XGBoost AUPRC across PU negative-sampling strategies",
                    barmode="group",
                    yaxis={"range": [0, 1.02], "title": "AUPRC"},
                    margin={"t": 40, "b": 60, "l": 45, "r": 20},
                    height=330,
                )
                st.plotly_chart(
                    _apply_plotly_theme(fig_abl),
                    width="stretch",
                    theme="streamlit",
                    config=PLOTLY_CHART_CONFIG,
                    alt="XGBoost AUPRC comparing uniform and degree-matched PU negative sampling.",
                )
                st.dataframe(
                    abl_df,
                    width="stretch",
                    hide_index=True,
                    alt="PU negative-sampling ablation metrics across models and S0 to S2 regimes.",
                )

        if pytdc_bench:
            st.subheader("PyTDC DrugBank external benchmark")
            if pytdc_bench.get("status") == "failed":
                st.warning(f"PyTDC benchmark incomplete: {pytdc_bench.get('error')}")
            else:
                st.caption(
                    f"Drugs: {pytdc_bench.get('n_drugs', 0):,} · "
                    f"Positive pairs: {pytdc_bench.get('n_positive_pairs', 0):,}"
                )
                pytdc_rows = [
                    {"Model": MODEL_DISPLAY_LABELS.get(mname, mname), "Regime": reg, **metrics}
                    for mname, reg_map in pytdc_bench.get("models", {}).items()
                    for reg, metrics in reg_map.items()
                ]
                if pytdc_rows:
                    st.dataframe(
                        pd.DataFrame(pytdc_rows),
                        width="stretch",
                        hide_index=True,
                        alt="External validation metrics on the PyTDC DrugBank DDI benchmark.",
                    )

    elif section == "Error analysis":
        if not err_cases:
            st.info("No S1/S2 error analysis artifact found in artifacts/.")
            return
        split_options = [s for s in ("S1", "S2") if s in err_cases]
        err_split = st.segmented_control(
            "Cold-start split",
            options=split_options,
            default=split_options[0],
            required=True,
            key="err_split_control",
        )
        split_cases = err_cases.get(err_split, {})
        sub_fp, sub_fn = st.tabs(["Top 5 false positives", "Top 5 false negatives"])

        for sub_tab, bucket_key in ((sub_fp, "false_positives"), (sub_fn, "false_negatives")):
            with sub_tab:
                items = split_cases.get(bucket_key, [])
                if not items:
                    st.info("No error cases recorded in this bucket.")
                    continue
                err_df = pd.DataFrame(
                    [
                        {
                            "Drug A": it.get("drug_a"),
                            "Drug B": it.get("drug_b"),
                            "Pred prob": round(float(it.get("predicted_prob", 0.0)), 4),
                            "True label": it.get("label"),
                            "True severity": it.get("severity_label", "None"),
                            "Tanimoto": it.get("tanimoto"),
                        }
                        for it in items
                    ]
                )
                bucket_label = (
                    "false positive" if bucket_key == "false_positives" else "false negative"
                )
                st.dataframe(
                    err_df,
                    width="stretch",
                    hide_index=True,
                    alt=f"Top {bucket_label} cases in the {err_split} cold-start split.",
                )

                case_labels = [
                    f"{it.get('drug_a')} + {it.get('drug_b')} (p={float(it.get('predicted_prob', 0.0)):.3f})"
                    for it in items
                ]
                chosen_i = st.selectbox(
                    "Preview molecules",
                    options=list(range(len(items))),
                    format_func=lambda i, labels=case_labels: labels[i],
                    key=f"err_preview_{err_split}_{bucket_key}",
                )
                chosen_case = items[chosen_i]
                smi_a = chosen_case.get("smiles_a")
                smi_b = chosen_case.get("smiles_b")
                if smi_a and smi_b:
                    ca, cb = st.columns(2, gap="medium")
                    for col, name_key, smi in (
                        (ca, "drug_a", str(smi_a)),
                        (cb, "drug_b", str(smi_b)),
                    ):
                        drug_title = str(chosen_case.get(name_key))
                        svg_xml = render_highlighted_svg(smi, {}, width=360, height=230)
                        with col:
                            st.markdown(f"**{drug_title}**")
                            st.image(
                                _clean_svg(svg_xml),
                                width="stretch",
                                alt=f"2D molecular structure of {drug_title}",
                            )
                            st.caption(f"Canonical SMILES: `{smi}`")


# ---------------------------------------------------------------------------
# Tab 4: AI Connector (Patient & Doctor / Viva Modes)
# ---------------------------------------------------------------------------


def _svg_img(svg_xml: str, alt: str, size: int = 28) -> str:
    """Encode an inline SVG as a data-URI <img> so Streamlit's HTML sanitizer preserves it."""
    b64 = base64.b64encode(svg_xml.encode("utf-8")).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{b64}" width="{size}" height="{size}" '
        f'alt="{html.escape(alt)}" style="display:block;flex:0 0 auto;" />'
    )


def _render_ai_brand_cards() -> None:
    """Render side-by-side crisp SVG brand cards for Claude, ChatGPT, and Gemini."""
    claude_img = _svg_img(_CLAUDE_ICON_SVG, "Claude", 28)
    chatgpt_img = _svg_img(_CHATGPT_ICON_SVG, "ChatGPT", 28)
    gemini_img = _svg_img(_GEMINI_ICON_SVG, "Gemini", 28)
    st.html(
        f"""
        <div style="display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:8px 0 18px 0;">
          <div style="display:flex;align-items:center;gap:12px;padding:12px 14px;border-radius:10px;
                      border:1px solid rgba(128,128,128,0.22);background:rgba(128,128,128,0.05);">
            <div style="flex:0 0 auto;display:flex;align-items:center;">{claude_img}</div>
            <div style="min-width:0;">
              <div style="font-weight:600;font-size:0.98rem;line-height:1.25;">Claude</div>
              <div style="font-size:0.8rem;opacity:0.74;">Custom Connectors</div>
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:12px;padding:12px 14px;border-radius:10px;
                      border:1px solid rgba(128,128,128,0.22);background:rgba(128,128,128,0.05);">
            <div style="flex:0 0 auto;display:flex;align-items:center;">{chatgpt_img}</div>
            <div style="min-width:0;">
              <div style="font-weight:600;font-size:0.98rem;line-height:1.25;">ChatGPT</div>
              <div style="font-size:0.8rem;opacity:0.74;">Apps &amp; Connectors</div>
            </div>
          </div>
          <div style="display:flex;align-items:center;gap:12px;padding:12px 14px;border-radius:10px;
                      border:1px solid rgba(128,128,128,0.22);background:rgba(128,128,128,0.05);">
            <div style="flex:0 0 auto;display:flex;align-items:center;">{gemini_img}</div>
            <div style="min-width:0;">
              <div style="font-weight:600;font-size:0.98rem;line-height:1.25;">Gemini</div>
              <div style="font-size:0.8rem;opacity:0.74;">Extensions &amp; MCP</div>
            </div>
          </div>
        </div>
        """
    )


def _render_ai_connector_tab(
    engine: IMEPInferenceEngine,
    store: SafeMixStore,
    user: UserProfile | None,
    clinician_mode: bool,
) -> None:
    """Tab 4: Simple AI Connector setup for Claude/ChatGPT/Gemini plus Doctor/Viva MCP tools."""
    if mcp_server._ENGINE is None:
        mcp_server._ENGINE = engine

    st.subheader("Use SafeMix inside Claude, ChatGPT, or Gemini")
    st.markdown(
        "Connect your SafeMix account so your favorite AI checks your saved medicines, "
        "past safety checks, and chat memory using SafeMix's verified engine."
    )

    # Step 1 — Copy Connector URL
    public_url = _read_secret("MCP_PUBLIC_URL")
    connector_url = (
        public_url
        if public_url
        else "https://safemix-mcp.iamsamihome.workers.dev/mcp"
    )
    st.markdown("#### Step 1 — Copy the SafeMix Connector URL")
    st.code(connector_url, language="text")

    st.markdown("#### Step 2 — Connect in Your AI App")
    if st.session_state.get("ai_connector_app") not in ("Claude", "ChatGPT", "Gemini"):
        st.session_state["ai_connector_app"] = "Claude"

    claude_b64 = base64.b64encode(_CLAUDE_ICON_SVG.encode("utf-8")).decode("ascii")
    chatgpt_b64 = base64.b64encode(_CHATGPT_ICON_SVG.encode("utf-8")).decode("ascii")
    gemini_b64 = base64.b64encode(_GEMINI_ICON_SVG.encode("utf-8")).decode("ascii")
    st.html(
        f"""
        <style>
          .st-key-app_tab_claude button::before,
          .st-key-app_tab_chatgpt button::before,
          .st-key-app_tab_gemini button::before {{
            content: "";
            display: inline-block;
            width: 18px;
            height: 18px;
            margin-right: 8px;
            background-size: contain;
            background-repeat: no-repeat;
            background-position: center;
            vertical-align: middle;
            flex-shrink: 0;
          }}
          .st-key-app_tab_claude button::before {{
            background-image: url("data:image/svg+xml;base64,{claude_b64}");
          }}
          .st-key-app_tab_chatgpt button::before {{
            background-image: url("data:image/svg+xml;base64,{chatgpt_b64}");
          }}
          .st-key-app_tab_gemini button::before {{
            background-image: url("data:image/svg+xml;base64,{gemini_b64}");
          }}
        </style>
        """
    )

    chosen_app = str(st.session_state["ai_connector_app"])
    tab_c, tab_g, tab_m = st.columns(3, gap="small")
    with tab_c:
        if st.button(
            "Claude",
            key="app_tab_claude",
            type="primary" if chosen_app == "Claude" else "secondary",
            width="stretch",
        ):
            st.session_state["ai_connector_app"] = "Claude"
            st.rerun()
    with tab_g:
        if st.button(
            "ChatGPT",
            key="app_tab_chatgpt",
            type="primary" if chosen_app == "ChatGPT" else "secondary",
            width="stretch",
        ):
            st.session_state["ai_connector_app"] = "ChatGPT"
            st.rerun()
    with tab_m:
        if st.button(
            "Gemini",
            key="app_tab_gemini",
            type="primary" if chosen_app == "Gemini" else "secondary",
            width="stretch",
        ):
            st.session_state["ai_connector_app"] = "Gemini"
            st.rerun()

    if chosen_app == "Claude":
        st.markdown(
            "1. Open **Claude** and go to **Settings → Connectors**.\n"
            "2. Click **Add custom connector**, name it **`safemix`**, and paste the URL above.\n"
            "3. Click **Connect** — a SafeMix browser window will open. Sign in and click **Approve**."
        )
    elif chosen_app == "ChatGPT":
        st.markdown(
            "1. Open **ChatGPT** and go to **Settings → Apps & Connectors**.\n"
            "2. Click **Add connector**, name it **`safemix`**, and paste the URL above.\n"
            "3. Click **Connect** — a SafeMix browser window will open. Sign in and click **Approve**."
        )
    else:
        st.markdown(
            "1. Open **Gemini** and go to **Settings → Connected Apps → Connect to an MCP server**.\n"
            "2. Paste the **MCP Server URL** above and click **Next** (Gemini automatically reads the name **`safemix`**).\n"
            "3. Sign in and click **Approve** when the SafeMix authorization window opens."
        )

    st.divider()

    if user is not None:
        active_tokens = [tok for tok in store.list_oauth_tokens(user.id) if not tok.revoked]
        if active_tokens:
            st.markdown("**Connected apps**")
            for tok in active_tokens:
                t_info, t_btn = st.columns([3.0, 1.1], vertical_alignment="center")
                with t_info:
                    st.markdown(f"**{tok.label}**")
                    st.caption(f"Connected {_format_history_date(tok.created_at)}")
                with t_btn:
                    if st.button(
                        "Disconnect",
                        icon=":material/link_off:",
                        width="stretch",
                        key=f"disconnect_tok_{tok.id}",
                    ):
                        store.revoke_oauth_token(user.id, tok.id)
                        st.toast(f"Disconnected {tok.label}.", icon=":material/check_circle:")
                        st.rerun()

        with st.expander("Manual Connect Key (optional)", expanded=False, icon=":material/key:"):
            st.caption("Only needed for CLI tools or clients that do not support browser OAuth.")
            c_lbl, c_btn = st.columns([2.2, 1.3], vertical_alignment="bottom")
            with c_lbl:
                key_label = st.text_input(
                    "App label",
                    value="My AI App",
                    placeholder="e.g., My CLI Client",
                    key="connect_key_label",
                )
            with c_btn:
                if st.button(
                    "Create Connect Key",
                    type="primary",
                    icon=":material/key:",
                    width="stretch",
                    key="create_connect_key_btn",
                ):
                    raw_token, token_info = store.issue_personal_access_token(
                        user.id,
                        label=key_label.strip() or "My AI App",
                    )
                    st.session_state["new_connect_token"] = (raw_token, token_info.label)
                    st.toast(
                        f"Connect Key created for {token_info.label}.",
                        icon=":material/check_circle:",
                    )
                    st.rerun()

            new_token_pair = st.session_state.get("new_connect_token")
            if isinstance(new_token_pair, tuple) and len(new_token_pair) == 2:
                raw_token, created_label = new_token_pair
                st.success(f"New Connect Key ready for **{created_label}**:", icon=":material/key:")
                st.code(str(raw_token), language="text")
                st.caption("Copy this key now — it is shown only once.")
    else:
        st.info(
            "You'll sign in with your SafeMix account inside the browser approval window.",
            icon=":material/person:",
        )

    # Doctor / Viva Mode Extra Section
    if clinician_mode:
        st.divider()
        base_url = connector_url.rstrip("/")
        if base_url.endswith("/mcp"):
            base_url = base_url[:-4]

        with st.expander(
            "Developer & OAuth 2.0 MCP Details",
            expanded=False,
            icon=":material/hub:",
        ):
            st.markdown("**Local `mcp_config.json`**")
            st.code(get_mcp_client_config_json(REPO_ROOT), language="json")
            st.caption(
                "Launch locally via `uv run python -m src.mcp_server` (stdio) or "
                "`uv run python -m src.mcp_server --transport streamable-http --port 8080`."
            )

            st.markdown("**OAuth 2.0 + PKCE Endpoints**")
            st.code(
                "\n".join(
                    [
                        f"Discovery:    {base_url}/.well-known/oauth-authorization-server",
                        f"Registration: {base_url}/oauth/register",
                        f"Authorize:    {base_url}/oauth/authorize",
                        f"Token:        {base_url}/oauth/token",
                    ]
                ),
                language="text",
            )

            st.divider()
            st.markdown("**Live AI Connector Tool Runner**")
            clinical_tool_names = (
                "screen_prescription",
                "explain_drug_pair_chemistry",
                "recommend_safer_swaps",
                "resolve_medicine_name",
            )
            tool_by_name = {
                t["name"]: t for t in MCP_TOOL_CATALOG if t["name"] in clinical_tool_names
            }
            selected_tool = st.selectbox(
                "Select clinical MCP tool",
                options=list(tool_by_name.keys()),
                key="mcp_selected_tool",
            )
            st.caption(tool_by_name[selected_tool]["description"])

            if selected_tool == "screen_prescription":
                drugs_csv = st.text_input(
                    "Drugs (comma-separated, supports brand names)",
                    value="Warfarin, Loprin",
                    key="mcp_screen_drugs",
                )
                mcp_model_mode = st.selectbox(
                    "Model mode",
                    options=list(SUPPORTED_MODEL_MODES),
                    key="mcp_screen_model_mode",
                )
                if st.button(
                    "Run Tool",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="run_mcp_btn",
                ):
                    drug_list = [d.strip() for d in drugs_csv.split(",") if d.strip()]
                    st.session_state["mcp_last_output"] = screen_prescription(
                        drugs=drug_list,
                        model_mode=mcp_model_mode,
                    )

            elif selected_tool == "explain_drug_pair_chemistry":
                c1, c2, c3 = st.columns([2, 2, 1.2])
                with c1:
                    drug_a = st.text_input("Drug A", value="Warfarin", key="mcp_chem_a")
                with c2:
                    drug_b = st.text_input("Drug B", value="Aspirin", key="mcp_chem_b")
                with c3:
                    chem_method = st.selectbox(
                        "Method",
                        options=["shap", "gatv2"],
                        key="mcp_chem_method",
                    )
                if st.button(
                    "Run Tool",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="run_mcp_btn",
                ):
                    st.session_state["mcp_last_output"] = explain_drug_pair_chemistry(
                        drug_a=drug_a,
                        drug_b=drug_b,
                        method=chem_method,
                    )

            elif selected_tool == "recommend_safer_swaps":
                drugs_csv = st.text_input(
                    "Drugs (comma-separated)",
                    value="Warfarin, Aspirin",
                    key="mcp_swap_drugs",
                )
                if st.button(
                    "Run Tool",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="run_mcp_btn",
                ):
                    drug_list = [d.strip() for d in drugs_csv.split(",") if d.strip()]
                    st.session_state["mcp_last_output"] = recommend_safer_swaps(drugs=drug_list)

            elif selected_tool == "resolve_medicine_name":
                query_text = st.text_input(
                    "Brand, generic, or misspelled medicine name",
                    value="Panadol",
                    key="mcp_resolve_query",
                )
                if st.button(
                    "Run Tool",
                    type="primary",
                    icon=":material/play_arrow:",
                    key="run_mcp_btn",
                ):
                    st.session_state["mcp_last_output"] = resolve_medicine_name(query=query_text)

            if "mcp_last_output" in st.session_state:
                st.json(st.session_state["mcp_last_output"])


# ---------------------------------------------------------------------------
# Account, Theme & Auth Pages (/login, /signup)
# ---------------------------------------------------------------------------


def _init_theme_state() -> None:
    """Initialize ui_theme_mode from URL query params if not yet set."""
    qp_theme = st.query_params.get("theme", "system")
    initial_mode = "Light" if str(qp_theme).lower() == "light" else "System"
    if "ui_theme_mode" not in st.session_state:
        st.session_state["ui_theme_mode"] = initial_mode


def _sync_theme_storage() -> None:
    """Sync theme with Streamlit's localStorage key (session token in ?s= survives reload)."""
    target_theme = "Light" if st.session_state.get("ui_theme_mode") == "Light" else "System"
    st.html(
        f"""
        <script>
          (function() {{
            try {{
              const k = "stActiveTheme-/-v2", d = JSON.stringify({json.dumps(target_theme)});
              if (window.localStorage.getItem(k) !== d) {{ window.localStorage.setItem(k, d); window.location.reload(); }}
            }} catch (e) {{}}
          }})();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _render_theme_selector() -> None:
    """Render the System | Light theme switcher and disclaimer inside a popover."""
    st.caption("Appearance")
    st.segmented_control(
        "Theme",
        options=["System", "Light"],
        required=True,
        key="ui_theme_mode",
        on_change=_on_theme_change,
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(DISCLAIMER_TEXT)


def _render_header_account_controls(user: UserProfile | None) -> None:
    """Render top-right Sign in + theme popover (logged out) or Profile button (logged in)."""
    if user is not None:
        first_name = user.display_name.split()[0]
        if st.button(
            first_name,
            icon=":material/person:",
            key="header_profile_btn",
        ):
            st.switch_page(st.session_state["_pages"]["profile"])
    else:
        if st.button(
            "Sign in",
            icon=":material/login:",
            key="header_signin_btn",
        ):
            st.switch_page(st.session_state["_pages"]["login"])
        with st.popover("", icon=":material/contrast:", help="Appearance"):
            _render_theme_selector()


def _render_profile_page() -> None:
    """Dedicated /profile page for account info, appearance, workspace mode, and sign-out."""
    store = load_store()
    _init_theme_state()
    _sync_theme_storage()
    pages = st.session_state["_pages"]

    user = _rehydrate_session(store)
    if user is None:
        st.switch_page(pages["login"])
        return

    saved_meds = store.get_saved_medicines(user.id)
    initials = "".join(part[0].upper() for part in user.display_name.split()[:2]) or "U"

    _, center, _ = st.columns([1, 2.2, 1])
    with center:
        if st.button(
            "Back to SafeMix",
            icon=":material/arrow_back:",
            type="tertiary",
            key="profile_back_btn",
        ):
            st.switch_page(pages["main"])

        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:14px;margin:0.75rem 0 1.25rem 0;">
              <div style="width:48px;height:48px;border-radius:50%;background:#0D9488;
                          color:#FFFFFF;display:flex;align-items:center;justify-content:center;
                          font-family:'IBM Plex Sans',sans-serif;font-size:1.15rem;font-weight:700;
                          flex-shrink:0;">
                {html.escape(initials)}
              </div>
              <div>
                <div style="font-family:'IBM Plex Sans',sans-serif;font-size:1.35rem;
                            font-weight:700;letter-spacing:-0.02em;line-height:1.2;">
                  {html.escape(user.display_name)}
                </div>
                <div style="opacity:0.68;font-size:0.9rem;margin-top:2px;">
                  @{html.escape(user.username)}
                </div>
              </div>
            </div>
            """
        )

        with st.container(border=True):
            st.markdown("**Appearance**")
            st.segmented_control(
                "Theme",
                options=["System", "Light"],
                required=True,
                key="ui_theme_mode",
                on_change=_on_theme_change,
                label_visibility="collapsed",
            )
            st.divider()
            st.markdown("**Workspace**")
            st.toggle(
                "Doctor / Viva Mode",
                key="clinician_mode",
                help="Show ML benchmarks, calibration metrics, and developer MCP tools.",
            )
            st.divider()
            st.markdown("**Saved Medicines**")
            if saved_meds:
                st.caption(", ".join(saved_meds))
            else:
                st.caption("No saved medicines yet.")
            st.divider()
            if st.button(
                "Sign out",
                icon=":material/logout:",
                width="stretch",
                key="profile_sign_out_btn",
            ):
                _logout_user()
                st.switch_page(pages["main"])

        st.caption(DISCLAIMER_TEXT)


def _render_login_page() -> None:
    """Dedicated /login page with centered clinical auth card."""
    store = load_store()
    _init_theme_state()
    _sync_theme_storage()
    pages = st.session_state["_pages"]

    if _rehydrate_session(store) is not None:
        st.switch_page(pages["main"])

    _, center, _ = st.columns([1, 1.8, 1])
    with center:
        st.html('<div style="height:1.5rem;"></div>')
        with st.container(border=True):
            logo_img = _svg_img(_SAFEMIX_LOGO_SVG, "SafeMix", 30)
            st.html(
                f"""
                <div style="display:flex;align-items:center;gap:10px;margin:0.25rem 0 1rem 0;">
                  {logo_img}
                  <span style="font-family:'IBM Plex Sans',sans-serif;font-size:1.4rem;
                               font-weight:700;letter-spacing:-0.02em;">Sign in to SafeMix</span>
                </div>
                """
            )
            with st.form("login_page_form", clear_on_submit=False, border=False):
                u_name = st.text_input("Username", key="login_page_username")
                u_pass = st.text_input("Password", type="password", key="login_page_password")
                submitted = st.form_submit_button(
                    "Sign in",
                    type="primary",
                    width="stretch",
                )
            if submitted:
                authed = store.authenticate_user(u_name, u_pass)
                if authed is None:
                    st.error("Invalid username or password.", icon=":material/error:")
                else:
                    _login_user(store, authed)
                    st.switch_page(pages["main"])

            st.divider()
            if st.button(
                "Create an account",
                width="stretch",
                key="login_to_signup_btn",
            ):
                st.switch_page(pages["signup"])
            if st.button(
                "Back to SafeMix",
                icon=":material/arrow_back:",
                type="tertiary",
                width="stretch",
                key="login_to_main_btn",
            ):
                st.switch_page(pages["main"])


def _render_signup_page() -> None:
    """Dedicated /signup page with centered clinical registration card."""
    store = load_store()
    _init_theme_state()
    _sync_theme_storage()
    pages = st.session_state["_pages"]

    if _rehydrate_session(store) is not None:
        st.switch_page(pages["main"])

    _, center, _ = st.columns([1, 1.8, 1])
    with center:
        st.html('<div style="height:1.5rem;"></div>')
        with st.container(border=True):
            logo_img = _svg_img(_SAFEMIX_LOGO_SVG, "SafeMix", 30)
            st.html(
                f"""
                <div style="display:flex;align-items:center;gap:10px;margin:0.25rem 0 1rem 0;">
                  {logo_img}
                  <span style="font-family:'IBM Plex Sans',sans-serif;font-size:1.4rem;
                               font-weight:700;letter-spacing:-0.02em;">Create account</span>
                </div>
                """
            )
            with st.form("signup_page_form", clear_on_submit=False, border=False):
                new_name = st.text_input(
                    "Display name",
                    placeholder="e.g., Sara Khan",
                    key="signup_page_display_name",
                )
                new_user = st.text_input(
                    "Username",
                    placeholder="e.g., sara_k",
                    key="signup_page_username",
                )
                new_pass = st.text_input(
                    "Password (6–64 chars)",
                    type="password",
                    key="signup_page_password",
                )
                created_btn = st.form_submit_button(
                    "Create account",
                    type="primary",
                    width="stretch",
                )
            if created_btn:
                try:
                    created = store.create_user(new_user, new_name, new_pass)
                    _login_user(store, created)
                    st.switch_page(pages["main"])
                except ValueError as exc:
                    st.error(str(exc), icon=":material/error:")

            st.divider()
            if st.button(
                "Already have an account? Sign in",
                width="stretch",
                key="signup_to_login_btn",
            ):
                st.switch_page(pages["login"])
            if st.button(
                "Back to SafeMix",
                icon=":material/arrow_back:",
                type="tertiary",
                width="stretch",
                key="signup_to_main_btn",
            ):
                st.switch_page(pages["main"])


# ---------------------------------------------------------------------------
# Main Application Page & Router Entrypoint
# ---------------------------------------------------------------------------


def _render_main_app() -> None:
    """Primary SafeMix application page at URL `/`."""
    engine = load_engine()
    store = load_store()
    assistant = load_assistant()
    available = engine.available_drugs()

    user = _rehydrate_session(store)
    _ensure_chat_history_loaded(store, user)
    _init_theme_state()

    # Apply deferred programmatic navigation / drug-list updates before instantiating widgets
    if "_pending_drugs" in st.session_state:
        pending_drugs = [
            d for d in st.session_state.pop("_pending_drugs") if d in available
        ]
        st.session_state["selected_drugs"] = pending_drugs[:5]
        st.session_state["last_swap"] = None

    if "_pending_tab" in st.session_state:
        st.session_state["active_tab"] = st.session_state.pop("_pending_tab")

    # Initialize session state cleanly before widgets
    if "selected_drugs" not in st.session_state:
        st.session_state["selected_drugs"] = []
    else:
        st.session_state["selected_drugs"] = [
            d for d in st.session_state["selected_drugs"] if d in available
        ]
    _sync_scenario_pill()

    if "model_mode" not in st.session_state:
        st.session_state["model_mode"] = MODEL_MODE_HYBRID
    if "last_swap" not in st.session_state:
        st.session_state["last_swap"] = None
    if "clinician_mode" not in st.session_state:
        st.session_state["clinician_mode"] = False

    # Decluttered top bar (SafeMix SVG logo + title, Doctor/Viva toggle, Sign in / User controls)
    left, right = st.columns([1.8, 3.2], vertical_alignment="center")
    with left:
        logo_img = _svg_img(_SAFEMIX_LOGO_SVG, "SafeMix", 30)
        st.html(
            f"""
            <div style="display:flex;align-items:center;gap:10px;padding:4px 0;">
              {logo_img}
              <span style="font-family:'IBM Plex Sans',sans-serif;font-size:1.75rem;
                           font-weight:700;letter-spacing:-0.02em;line-height:1.1;">SafeMix</span>
            </div>
            """
        )
    with right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            clinician_mode = st.toggle("Doctor / Viva", key="clinician_mode")
            _render_header_account_controls(user)

    _sync_theme_storage()

    # Programmatic navigation bar (safe reset if switching off Doctor/Viva mode)
    nav_options = list(CLINICIAN_TABS if clinician_mode else PATIENT_TABS)
    if st.session_state.get("active_tab") not in nav_options:
        st.session_state["active_tab"] = "Check Medicines"

    active_tab = st.segmented_control(
        "Navigation",
        options=nav_options,
        required=True,
        key="active_tab",
        label_visibility="collapsed",
    )

    if active_tab == "Check Medicines":
        _render_check_medicines_tab(
            engine=engine,
            store=store,
            assistant=assistant,
            available_drugs=available,
            user=user,
            clinician_mode=bool(clinician_mode),
        )
    elif active_tab == "My History":
        _render_my_history_tab(
            engine=engine,
            store=store,
            user=user,
        )
    elif active_tab == "AI Connector":
        _render_ai_connector_tab(
            engine=engine,
            store=store,
            user=user,
            clinician_mode=bool(clinician_mode),
        )
    elif active_tab == "Benchmarks":
        _render_benchmarks_view()

    _render_floating_chat_fab(store=store, assistant=assistant, user=user)


def main() -> None:
    """Entry point for the SafeMix v6 Streamlit multi-page router."""
    st.set_page_config(
        page_title="SafeMix — Medication Safety",
        page_icon=":material/medication:",
        layout="centered",
        initial_sidebar_state="collapsed",
    )
    main_page = st.Page(_render_main_app, title="SafeMix", url_path="", default=True)
    login_page = st.Page(_render_login_page, title="Sign in — SafeMix", url_path="login")
    signup_page = st.Page(_render_signup_page, title="Create account — SafeMix", url_path="signup")
    profile_page = st.Page(_render_profile_page, title="Profile — SafeMix", url_path="profile")
    st.session_state["_pages"] = {
        "main": main_page,
        "login": login_page,
        "signup": signup_page,
        "profile": profile_page,
    }
    nav = st.navigation([main_page, login_page, signup_page, profile_page], position="hidden")
    nav.run()


if __name__ == "__main__":
    main()
