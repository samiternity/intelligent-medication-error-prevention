"""Interactive clinical decision-support web application for IMEP."""

from __future__ import annotations

import html
import json
import math
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure repo root is importable when launched via `streamlit run app/streamlit_app.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.explainability import render_highlighted_svg  # noqa: E402
from src.inference import (  # noqa: E402
    CLINICAL_PRESETS,
    MODEL_MODE_HYBRID,
    SUPPORTED_MODEL_MODES,
    DrugRegimeBadge,
    IMEPInferenceEngine,
    PairAnalysis,
    RegimenScreeningResult,
)

ARTIFACTS_DIR = REPO_ROOT / "artifacts"

# High-contrast clinical palette (>= 4.5:1 contrast with white text on badges/markers)
COLOR_MAJOR = "#B91C1C"
COLOR_MODERATE = "#B45309"
COLOR_MINOR = "#1D4ED8"
COLOR_SAFE = "#047857"
COLOR_NEUTRAL = "#475569"
LIGHT_TEXT_COLOR = "#0F172A"

DISCLAIMER_TEXT = (
    "Academic Research Prototype Only — Not a Certified Medical Device. "
    "Outputs are strictly for ML Lab evaluation and educational demonstration; "
    "do not use for clinical prescribing."
)

# Concise 1-line scenario labels mapped to canonical CLINICAL_PRESETS keys
SCENARIO_SPECS: dict[str, tuple[str, str]] = {
    "Warfarin + Aspirin": (
        "Warfarin + Aspirin (Major Bleeding DDI)",
        "Major bleeding interaction with safer Acetaminophen substitution.",
    ),
    "Sildenafil + Nitroglycerin": (
        "Sildenafil + Nitroglycerin (Severe Hypotension DDI)",
        "Contraindicated PDE5 inhibitor and organic nitrate combination.",
    ),
    "Ibuprofen + Naproxen": (
        "Ibuprofen + Naproxen (ATC M01AE Duplicate Therapy)",
        "WHO ATC Level-4 M01AE propionic acid NSAID duplicate therapy.",
    ),
    "Hydralazine + Hydroxyzine": (
        "Hydralazine + Hydroxyzine (ISMP LASA Name-Confusion)",
        "ISMP high-alert look-alike sound-alike dispensing confusion pair.",
    ),
    "5-drug regimen": (
        "5-Drug Polypharmacy Stress Test",
        "All 10 unordered pairs, guardrails, swaps, and XAI within 2.0 s CPU.",
    ),
}

LIGHT_THEME_OVERRIDE_HTML = """
<style>
  :root,
  .stApp,
  [data-testid="stAppViewContainer"],
  [data-testid="stHeader"] {
    color-scheme: light !important;
    --primary-color: #1D4ED8;
    --background-color: #FFFFFF;
    --secondary-background-color: #F4F6F9;
    --text-color: #0F172A;
    background-color: #FFFFFF !important;
    color: #0F172A !important;
  }
  [data-testid="stSidebar"],
  [data-testid="stSidebar"] > div:first-child {
    color-scheme: light !important;
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
  }
  .stApp h1,
  .stApp h2,
  .stApp h3,
  .stApp h4,
  .stApp p,
  .stApp label,
  .stApp [data-testid="stMetricValue"],
  .stApp [data-testid="stMetricLabel"] {
    color: #0F172A;
  }
  .stApp [data-testid="stCaptionContainer"] p {
    color: #475569;
  }
  .stApp [data-testid="stVerticalBlockBorderWrapper"],
  .stApp [data-testid="stMetric"] {
    border-color: #CBD5E1 !important;
  }
  .stApp button[data-testid^="stBaseButton-"],
  .stApp button[kind="pills"],
  .stApp button[kind="segmented_control"],
  .stApp [data-testid="stPopoverButton"],
  .stApp [data-testid="stExpander"] summary {
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
  }
  .stApp button[data-testid="stBaseButton-pillsActive"],
  .stApp button[data-testid="stBaseButton-segmented_controlActive"],
  .stApp button[kind="pillsActive"],
  .stApp button[kind="segmented_controlActive"],
  .stApp button[data-testid="stBaseButton-primary"] {
    background-color: #EFF6FF !important;
    color: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
  }
  .stApp [data-baseweb="select"],
  .stApp [data-baseweb="select"] > div,
  .stApp [data-baseweb="select"] > div > div,
  .stApp [data-baseweb="base-input"],
  .stApp [data-baseweb="input"],
  .stApp [data-baseweb="input"] input {
    background-color: #FFFFFF !important;
    color: #0F172A !important;
    border-color: #CBD5E1 !important;
  }
  .stApp [data-baseweb="tag"] {
    background-color: #1D4ED8 !important;
    color: #FFFFFF !important;
  }
  .stApp [data-baseweb="tag"] span,
  .stApp [data-baseweb="tag"] svg {
    color: #FFFFFF !important;
    fill: #FFFFFF !important;
  }
  .stApp [data-baseweb="select"] svg,
  .stApp button[data-testid^="stBaseButton-"] span,
  .stApp button[kind="pills"] p,
  .stApp button[kind="segmented_control"] p,
  .stApp [data-testid="stPopoverButton"] span {
    color: #0F172A !important;
    fill: #0F172A !important;
  }
  .stApp button[data-testid="stBaseButton-pillsActive"] span,
  .stApp button[data-testid="stBaseButton-segmented_controlActive"] span,
  .stApp button[kind="pillsActive"] p,
  .stApp button[kind="segmented_controlActive"] p {
    color: #1D4ED8 !important;
  }
  .stApp [data-testid="stBaseButton-headerNoPadding"],
  .stApp [data-testid="stToolbar"] button {
    background-color: transparent !important;
    color: #0F172A !important;
  }
</style>
"""


@st.cache_resource(show_spinner="Loading IMEP clinical catalog and models...")
def load_engine() -> IMEPInferenceEngine:
    """Initialize and cache the CPU inference engine across Streamlit interactions."""
    return IMEPInferenceEngine(artifacts_dir=ARTIFACTS_DIR)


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


def _split_badge_props(split: str) -> tuple[str, str, str]:
    """Return `(label, badge_color, material_icon)` for a drug's generalization split."""
    if split == "train":
        return ("S0 warm", "green", ":material/verified:")
    if split == "val":
        return ("Validation", "blue", ":material/rule:")
    if split == "test":
        return ("S1/S2 unseen", "orange", ":material/ac_unit:")
    return ("S2 novel", "red", ":material/science:")


def _apply_plotly_theme(fig: go.Figure, *, force_light: bool) -> go.Figure:
    """Ensure transparent backgrounds so Plotly adapts cleanly to dark and light modes."""
    layout_kwargs: dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
    }
    if force_light:
        layout_kwargs["font"] = {"color": LIGHT_TEXT_COLOR}
    fig.update_layout(**layout_kwargs)
    return fig


def _build_network_risk_figure(
    result: RegimenScreeningResult,
    *,
    force_light: bool,
) -> go.Figure:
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
            f"Severity tier: <b>{pair.severity_label}</b><br>"
            f"Risk index: <b>{pair.risk_index:.3f}</b><br>"
            f"Calibrated P(DDI): {pair.ddi_prob:.3f}<br>"
            f"P(Minor/Mod/Major): {pair.severity_probs[0]:.2f} / "
            f"{pair.severity_probs[1]:.2f} / {pair.severity_probs[2]:.2f}<br>"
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
        if badge.split == "train":
            node_colors.append(COLOR_SAFE)
        elif badge.split == "val":
            node_colors.append(COLOR_MINOR)
        elif badge.split == "test":
            node_colors.append(COLOR_MODERATE)
        else:
            node_colors.append(COLOR_MAJOR)

        atc_str = ", ".join(badge.atc_codes) if badge.atc_codes else "Unmapped"
        split_label, _, _ = _split_badge_props(badge.split)
        node_hover.append(
            f"<b>{html.escape(badge.drug_name)}</b><br>"
            f"Generalization status: {split_label}<br>"
            f"Train degree: {badge.train_degree}<br>"
            f"WHO ATC: {html.escape(atc_str)}<br>"
            f"SMILES: {html.escape(badge.canonical_smiles[:48])}"
        )

    node_textfont: dict[str, Any] = {"size": 13, "family": "Inter, sans-serif"}
    if force_light:
        node_textfont["color"] = LIGHT_TEXT_COLOR

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            textfont=node_textfont,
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
        height=370,
        margin={"l": 16, "r": 16, "t": 16, "b": 16},
        xaxis={"visible": False, "range": [-1.45, 1.45]},
        yaxis={"visible": False, "range": [-1.35, 1.45], "scaleanchor": "x", "scaleratio": 1},
    )
    return _apply_plotly_theme(fig, force_light=force_light)


def _render_primary_verdict(result: RegimenScreeningResult) -> None:
    """Render a native top-of-tab clinical verdict banner summarizing the highest priority finding."""
    major_pairs = [
        p
        for p in result.pair_analyses
        if p.severity_label == "Major" or p.known_ddinter_severity == "Major"
    ]
    if major_pairs:
        top = max(major_pairs, key=lambda p: p.risk_index)
        extra = f" ({len(major_pairs)} major pairs in regimen)" if len(major_pairs) > 1 else ""
        st.error(
            f"Risk index {top.risk_index:.3f} with calibrated P(DDI) = {top.ddi_prob:.3f}{extra}. "
            "Review clinical guardrails and safer ATC substitutes below.",
            title=f"Major interaction detected — {top.drug_a} + {top.drug_b}",
            icon=":material/dangerous:",
        )
        return

    if result.guardrails.atc_duplicates:
        dup = result.guardrails.atc_duplicates[0]
        st.warning(
            f"Both medications share WHO ATC Level-{dup.level} code {dup.shared_code} "
            f"({dup.class_description}). Consider a non-duplicating alternative below.",
            title=f"ATC duplicate therapy — {dup.drug_a} + {dup.drug_b}",
            icon=":material/content_copy:",
        )
        return

    if result.guardrails.lasa_alerts:
        lasa = result.guardrails.lasa_alerts[0]
        st.warning(
            f"{lasa.note} (Levenshtein similarity: {lasa.levenshtein_similarity:.2f}, "
            f"phonetic match: {lasa.phonetic_match}). Verify Tall Man lettering and indication.",
            title=f"ISMP look-alike sound-alike risk — {lasa.drug_a} + {lasa.drug_b}",
            icon=":material/visibility:",
        )
        return

    top_pair = max(result.pair_analyses, key=lambda p: p.risk_index)
    if top_pair.risk_index >= 0.35 or top_pair.severity_label == "Moderate":
        st.warning(
            f"Highest pair risk index is {top_pair.risk_index:.3f} (calibrated P(DDI) = {top_pair.ddi_prob:.3f}). "
            "Monitor therapy and inspect pairwise breakdown if clinically indicated.",
            title=f"Moderate interaction risk — {top_pair.drug_a} + {top_pair.drug_b}",
            icon=":material/warning:",
        )
        return

    st.success(
        f"Screened {len(result.pair_analyses)} unordered pair(s) with max risk index {top_pair.risk_index:.3f} "
        "and zero intra-regimen ATC duplicate or ISMP LASA conflicts.",
        title="No major interaction or guardrail conflict detected",
        icon=":material/check_circle:",
    )


def _render_drug_generalization_strip(badges: list[DrugRegimeBadge]) -> None:
    """Render native bordered cards showing S0 warm vs. S1/S2 unseen status for every entered drug."""
    st.header("Drug generalization status")
    cols = st.columns(len(badges))
    for col, badge in zip(cols, badges, strict=True):
        badge_label, badge_color, badge_icon = _split_badge_props(badge.split)
        atc_str = ", ".join(badge.atc_codes[:2]) if badge.atc_codes else "Unmapped"
        with col:
            with st.container(border=True, height="stretch"):
                st.markdown(f"**{badge.drug_name}**")
                st.badge(badge_label, color=badge_color, icon=badge_icon)
                st.caption(f"Train deg: {badge.train_degree} · ATC: {atc_str}")


def _render_svg_card(title: str, canonical_smiles: str, svg_xml: str) -> None:
    """Render an RDKit 2D molecular SVG inside a native bordered card with a white structure canvas."""
    with st.container(border=True):
        st.markdown(f"**{title}**")
        st.caption(f"Canonical SMILES: `{canonical_smiles}`")
        safe_label = html.escape(f"2D molecular structure of {title} with substructure attribution highlights")
        st.html(
            f'<div role="img" aria-label="{safe_label}" '
            'style="background:#FFFFFF; border-radius:8px; padding:8px; display:flex; justify-content:center;">'
            f"{svg_xml}</div>"
        )


def _render_tab_screening(
    engine: IMEPInferenceEngine,
    result: RegimenScreeningResult,
    *,
    model_mode: str,
    force_light: bool,
) -> None:
    """Tab 1: Safety screening, risk graph, guardrails, swap simulator, and progressive tables."""
    _render_primary_verdict(result)

    max_risk = max((p.risk_index for p in result.pair_analyses), default=0.0)
    major_count = sum(
        1
        for p in result.pair_analyses
        if p.severity_label == "Major" or p.known_ddinter_severity == "Major"
    )
    dup_count = len(result.guardrails.atc_duplicates)
    lasa_regimen_count = len(result.guardrails.lasa_alerts)
    lasa_catalog_count = len(result.guardrails.catalog_lasa_warnings)
    guardrail_total = dup_count + lasa_regimen_count
    cold_count = sum(1 for b in result.drug_badges if b.split != "train")
    cold_display = f"{cold_count} of {len(result.drug_badges)} unseen" if cold_count else "All S0 warm"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.metric(
            "Max risk index",
            f"{max_risk:.3f}",
            border=True,
            help="Composite score in [0, 1] combining calibrated P(DDI) with expected clinical severity weight.",
        )
    with k2:
        st.metric(
            "Major DDIs",
            f"{major_count} / {len(result.pair_analyses)}",
            border=True,
            help="Number of unordered drug pairs flagged as Major severity.",
        )
    with k3:
        st.metric(
            "Guardrail alerts",
            str(guardrail_total),
            border=True,
            help=(
                f"Intra-regimen ATC duplicates: {dup_count}; intra-regimen LASA alerts: {lasa_regimen_count}; "
                f"external catalog LASA warnings: {lasa_catalog_count}."
            ),
        )
    with k4:
        st.metric(
            "Cold-start drugs",
            cold_display,
            border=True,
            help="Count of regimen drugs held out from training (S1/S2 cold-start or custom SMILES).",
        )

    active_model_label = result.pair_analyses[0].model_used if result.pair_analyses else model_mode
    st.caption(f"CPU latency: {result.latency_ms:.1f} ms · Active scorer: {active_model_label}")

    _render_drug_generalization_strip(result.drug_badges)

    col_graph, col_guard = st.columns([1.35, 1.0], gap="large")
    with col_graph:
        st.header("Interaction risk graph")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("Major", color="red", icon=":material/dangerous:")
            st.badge("Moderate", color="orange", icon=":material/warning:")
            st.badge("Minor", color="blue", icon=":material/info:")
            st.badge("Low risk", color="green", icon=":material/check_circle:")
        fig = _build_network_risk_figure(result, force_light=force_light)
        st.plotly_chart(
            fig,
            width="stretch",
            theme="streamlit",
            alt=(
                f"Medication interaction network for {', '.join(result.drugs)} showing "
                f"{len(result.pair_analyses)} pairwise risk index edges up to {max_risk:.2f}."
            ),
        )

    with col_guard:
        st.header("Clinical guardrails")
        has_primary_alert = bool(
            result.guardrails.atc_duplicates or result.guardrails.lasa_alerts
        )
        if not has_primary_alert:
            with st.container(border=True):
                st.badge("No intra-regimen conflict", color="green", icon=":material/check_circle:")
                st.markdown(
                    "Entered medications belong to distinct WHO ATC subgroups and do not match "
                    "intra-regimen ISMP look-alike sound-alike confusion pairs."
                )

        for dup in result.guardrails.atc_duplicates:
            dup_color = "red" if dup.level == 4 else "orange"
            with st.container(border=True):
                st.badge(
                    f"ATC Level-{dup.level} duplicate · {dup.shared_code}",
                    color=dup_color,
                    icon=":material/content_copy:",
                )
                st.markdown(f"**{dup.drug_a}** and **{dup.drug_b}**")
                st.caption(f"{dup.class_description} · Severity: {dup.severity}")

        for lasa in result.guardrails.lasa_alerts:
            lasa_color = "red" if lasa.risk_tier == "High" else "orange"
            ismp_tag = "ISMP listed" if lasa.ismp_listed else "Phonetic/orthographic flag"
            with st.container(border=True):
                st.badge(f"LASA risk · {ismp_tag}", color=lasa_color, icon=":material/visibility:")
                st.markdown(f"**{lasa.drug_a}** vs. **{lasa.drug_b}**")
                st.caption(
                    f"Levenshtein: {lasa.levenshtein_similarity:.2f} · "
                    f"Phonetic match: {lasa.phonetic_match} — {lasa.note}"
                )

        if result.guardrails.catalog_lasa_warnings:
            with st.expander(
                f"External ISMP look-alike warnings ({len(result.guardrails.catalog_lasa_warnings)})",
                icon=":material/notifications:",
                expanded=False,
            ):
                for warn in result.guardrails.catalog_lasa_warnings:
                    st.markdown(
                        f"- **{warn.drug_a}** may be confused with **{warn.drug_b}** "
                        f"*(similarity {warn.levenshtein_similarity:.2f})* — {warn.note}"
                    )

    # Safer alternative swap simulator
    st.header("Safer alternative swap simulator")
    if not result.recommendations:
        st.success(
            "No major DDI (risk index >= 0.45) or ATC duplicate therapy triggered automatic substitution.",
            title="No substitution required",
            icon=":material/check_circle:",
        )
    else:
        offending_drugs = list(result.recommendations.keys())
        with st.container(border=True):
            c_sel1, c_sel2 = st.columns(2)
            with c_sel1:
                selected_target = st.selectbox(
                    "Offending drug to replace",
                    options=offending_drugs,
                    key="swap_target_drug",
                )
            recs = result.recommendations[selected_target]
            rec_labels = [
                (
                    f"{rec.candidate_drug} ({rec.match_level}: {rec.shared_atc_code} · "
                    f"Risk reduction {rec.delta_max_risk:+.3f})"
                )
                for rec in recs
            ]
            with c_sel2:
                selected_rec_idx = st.selectbox(
                    "Recommended safer ATC substitute",
                    options=list(range(len(recs))),
                    format_func=lambda i: rec_labels[i],
                    key="swap_candidate_idx",
                )

            chosen_rec = recs[selected_rec_idx]
            before_res, after_res = engine.simulate_swap(
                drugs=result.drugs,
                original_drug=selected_target,
                replacement_drug=chosen_rec.candidate_drug,
                model_mode=model_mode,
            )

            before_max = max(p.risk_index for p in before_res.pair_analyses)
            before_mean = sum(p.risk_index for p in before_res.pair_analyses) / len(
                before_res.pair_analyses
            )
            after_max = max(p.risk_index for p in after_res.pair_analyses)
            after_mean = sum(p.risk_index for p in after_res.pair_analyses) / len(
                after_res.pair_analyses
            )
            risk_change = after_max - before_max

            col_before, col_after = st.columns(2, gap="medium")
            with col_before:
                st.metric(
                    "Before swap — max risk index",
                    f"{before_max:.3f}",
                    help=f"Original regimen: {' + '.join(before_res.drugs)}",
                )
                st.caption(
                    f"Regimen: {' + '.join(before_res.drugs)} · "
                    f"Mean risk: {before_mean:.3f} · "
                    f"ATC duplicates: {len(before_res.guardrails.atc_duplicates)}"
                )
            with col_after:
                st.metric(
                    f"After swap ({selected_target} → {chosen_rec.candidate_drug})",
                    f"{after_max:.3f}",
                    delta=f"{risk_change:+.3f}",
                    delta_color="inverse",
                    help=f"Simulated regimen: {' + '.join(after_res.drugs)}",
                )
                st.caption(
                    f"Regimen: {' + '.join(after_res.drugs)} · "
                    f"Mean risk: {after_mean:.3f} · "
                    f"ATC duplicates: {len(after_res.guardrails.atc_duplicates)}"
                )

            st.info(
                chosen_rec.clinical_note,
                title=f"Clinical guidance — {chosen_rec.candidate_drug}",
                icon=":material/clinical_notes:",
            )

        with st.expander(
            f"All candidate substitutes ({len(recs)})",
            icon=":material/swap_horiz:",
            expanded=False,
        ):
            rec_table = pd.DataFrame(
                [
                    {
                        "Candidate": r.candidate_drug,
                        "Match level": r.match_level,
                        "ATC code": r.shared_atc_code,
                        "Original max risk": round(r.original_regimen_max_risk, 3),
                        "New max risk": round(r.new_regimen_max_risk, 3),
                        "Risk reduction": round(r.delta_max_risk, 3),
                        "Introduces major DDI": r.introduces_major_ddi,
                        "Introduces ATC dup": r.introduces_atc_duplicate,
                        "Clinical note": r.clinical_note,
                    }
                    for r in recs
                ]
            )
            st.dataframe(
                rec_table,
                width="stretch",
                hide_index=True,
                column_config={
                    "Original max risk": st.column_config.NumberColumn(format="%.3f"),
                    "New max risk": st.column_config.NumberColumn(format="%.3f"),
                    "Risk reduction": st.column_config.NumberColumn(format="%+.3f"),
                },
                alt=f"Ranked safer ATC substitute candidates for replacing {selected_target} in the regimen.",
            )

    # Progressive disclosure: detailed pairwise breakdown table
    with st.expander(
        f"Pairwise risk breakdown ({len(result.pair_analyses)} pairs)",
        icon=":material/table_chart:",
        expanded=False,
    ):
        pair_rows = [
            {
                "Drug pair": f"{p.drug_a} + {p.drug_b}",
                "Regime": p.regime_badge,
                "P(DDI)": round(p.ddi_prob, 4),
                "P(Minor)": round(p.severity_probs[0], 3),
                "P(Moderate)": round(p.severity_probs[1], 3),
                "P(Major)": round(p.severity_probs[2], 3),
                "Severity tier": p.severity_label,
                "Risk index": round(p.risk_index, 4),
                "DDInter reference": p.known_ddinter_severity or "—",
                "Model used": p.model_used,
            }
            for p in result.pair_analyses
        ]
        st.dataframe(
            pd.DataFrame(pair_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "P(DDI)": st.column_config.NumberColumn(format="%.4f"),
                "P(Minor)": st.column_config.NumberColumn(format="%.3f"),
                "P(Moderate)": st.column_config.NumberColumn(format="%.3f"),
                "P(Major)": st.column_config.NumberColumn(format="%.3f"),
                "Risk index": st.column_config.ProgressColumn(
                    min_value=0.0,
                    max_value=1.0,
                    format="%.3f",
                ),
            },
            alt="Pairwise calibrated interaction probabilities, severity tier distributions, and composite risk indices.",
        )


def _render_tab_xai(engine: IMEPInferenceEngine, result: RegimenScreeningResult) -> None:
    """Tab 2: RDKit 2D substructure explainability via TreeSHAP bitInfo or GATv2 attention."""
    st.subheader("RDKit 2D molecular substructure attribution")
    st.caption(
        "Traces positive attribution mass (XGBoost TreeSHAP Morgan bitInfo or Siamese GATv2 node attention) "
        "onto exact RDKit atomic environments (amber = moderate, crimson = highest contribution)."
    )

    pair_options = result.pair_analyses
    pair_labels = [
        f"{p.drug_a} + {p.drug_b} — {p.severity_label} (Risk {p.risk_index:.3f}, {p.regime_badge})"
        for p in pair_options
    ]
    col_p, col_m = st.columns([1.4, 1.0], vertical_alignment="bottom")
    with col_p:
        selected_idx = st.selectbox(
            "Drug pair",
            options=list(range(len(pair_options))),
            format_func=lambda i: pair_labels[i],
            key="xai_pair_idx",
        )
    with col_m:
        method_choice = st.segmented_control(
            "Attribution method",
            options=["XGBoost TreeSHAP", "Siamese GATv2 attention"],
            default="XGBoost TreeSHAP",
            required=True,
            key="xai_method_choice",
        )

    selected_pair: PairAnalysis = pair_options[selected_idx]
    method_key = "shap" if method_choice == "XGBoost TreeSHAP" else "gatv2"
    explanation = engine.explain_pair(selected_pair.drug_a, selected_pair.drug_b, method=method_key)

    st.caption(
        f"Active renderer: {explanation.method} · "
        f"Pair risk index: {selected_pair.risk_index:.3f} · "
        f"Calibrated P(DDI): {selected_pair.ddi_prob:.3f}"
    )
    if explanation.method == "Fingerprint-Overlap":
        st.info(
            "Trained model weights for the selected XAI backend are not present in artifacts/models/; "
            "displaying symmetric RDKit ECFP4 substructure overlap highlighting as a fallback.",
            title="Fallback overlap renderer",
            icon=":material/info:",
        )

    col_a, col_b = st.columns(2, gap="large")
    for col, sub_attr in ((col_a, explanation.drug_a), (col_b, explanation.drug_b)):
        with col:
            _render_svg_card(sub_attr.drug_name, sub_attr.canonical_smiles, sub_attr.svg)
            with st.expander(
                f"Top contributing substructure bits / atom weights — {sub_attr.drug_name}",
                icon=":material/tune:",
                expanded=False,
            ):
                if sub_attr.top_bits:
                    bits_df = pd.DataFrame(
                        [
                            {
                                "Morgan ECFP4 bit": int(bit_id),
                                "Attribution weight": round(float(score), 5),
                            }
                            for bit_id, score in sub_attr.top_bits[:8]
                        ]
                    )
                    st.dataframe(
                        bits_df,
                        width="stretch",
                        hide_index=True,
                        alt=f"Top Morgan ECFP4 bit attribution weights for {sub_attr.drug_name}.",
                    )
                else:
                    top_atoms = sorted(
                        sub_attr.atom_weights.items(), key=lambda kv: (-kv[1], kv[0])
                    )[:8]
                    atoms_df = pd.DataFrame(
                        [
                            {
                                "Atom index": int(a_idx),
                                "Normalized attention": round(float(w), 4),
                            }
                            for a_idx, w in top_atoms
                        ]
                    )
                    st.dataframe(
                        atoms_df,
                        width="stretch",
                        hide_index=True,
                        alt=f"Top attended atom indices and normalized GATv2 attention weights for {sub_attr.drug_name}.",
                    )


def _render_tab_benchmarks(*, force_light: bool) -> None:
    """Tab 3: Dynamic S0/S1/S2 benchmarks, calibration audit, ablations, PyTDC, and error analysis."""
    st.subheader("Leakage-free S0/S1/S2 evaluation and calibration audit")
    st.caption("All charts and tables load dynamically from exported Kaggle GPU benchmark artifacts.")

    eda_stats = _load_json_artifact(str(ARTIFACTS_DIR / "eda_stats.json"))
    bench_df = _load_csv_artifact(str(ARTIFACTS_DIR / "benchmark_table.csv"))
    cal_audit = _load_json_artifact(str(ARTIFACTS_DIR / "calibration_audit.json"))
    ablation = _load_json_artifact(str(ARTIFACTS_DIR / "ablation_neg_sampling.json"))
    pytdc_bench = _load_json_artifact(str(ARTIFACTS_DIR / "pytdc_secondary_benchmark.json"))
    err_cases = _load_json_artifact(str(ARTIFACTS_DIR / "error_analysis_s1_s2.json"))

    if not any([eda_stats, bench_df is not None, cal_audit, ablation, pytdc_bench, err_cases]):
        st.info(
            "Benchmark artifacts have not been downloaded into artifacts/ yet. "
            "Run the Kaggle GPU pipeline and place exported files into artifacts/ to populate live charts.",
            title="Awaiting benchmark artifacts",
            icon=":material/analytics:",
        )
        return

    section = st.segmented_control(
        "Audit section",
        options=["Overview & S0–S2", "Calibration audit", "Ablations & PyTDC", "Error analysis"],
        default="Overview & S0–S2",
        required=True,
        key="benchmark_section",
        label_visibility="collapsed",
    )

    if section == "Overview & S0–S2":
        if eda_stats:
            st.markdown("#### Dataset coverage and structural diversity (DDInter)")
            e1, e2, e3, e4 = st.columns(4)
            with e1:
                st.metric(
                    "Filtered DDI pairs",
                    f"{int(eda_stats.get('filtered_pairs', 0)):,}",
                    border=True,
                )
            with e2:
                st.metric(
                    "Catalog drugs",
                    f"{int(eda_stats.get('filtered_unique_drugs', 0)):,}",
                    border=True,
                )
            with e3:
                st.metric(
                    "SMILES coverage",
                    f"{float(eda_stats.get('smiles_coverage_pct', 0.0)):.1f}%",
                    border=True,
                )
            with e4:
                st.metric(
                    "Murcko scaffolds",
                    f"{int(eda_stats.get('unique_murcko_scaffolds', 0)):,}",
                    border=True,
                )

        if bench_df is not None and not bench_df.empty:
            st.markdown("#### Multi-paradigm S0/S1/S2 benchmark")
            regimes = ["S0", "S1", "S2"]
            palette = [COLOR_SAFE, COLOR_MODERATE, COLOR_MAJOR]

            c_b1, c_b2 = st.columns(2)
            with c_b1:
                fig_auprc = go.Figure()
                for reg, color in zip(regimes, palette, strict=True):
                    sub = bench_df[bench_df["regime"] == reg]
                    fig_auprc.add_trace(
                        go.Bar(name=reg, x=sub["model"], y=sub["auprc"], marker_color=color)
                    )
                fig_auprc.update_layout(
                    title="AUPRC across S0 (warm), S1 (half-cold), S2 (full-cold)",
                    barmode="group",
                    yaxis={"range": [0.0, 1.02], "title": "AUPRC"},
                    height=360,
                )
                st.plotly_chart(
                    _apply_plotly_theme(fig_auprc, force_light=force_light),
                    width="stretch",
                    theme="streamlit",
                    alt="Comparison of model AUPRC across S0 warm, S1 half-cold, and S2 full-cold evaluation splits.",
                )

            with c_b2:
                fig_rec = go.Figure()
                for reg, color in zip(regimes, palette, strict=True):
                    sub = bench_df[bench_df["regime"] == reg]
                    fig_rec.add_trace(
                        go.Bar(
                            name=reg,
                            x=sub["model"],
                            y=sub["recall_at_5_fpr"],
                            marker_color=color,
                        )
                    )
                fig_rec.update_layout(
                    title="Clinical alert-fatigue metric: Recall @ 5% FPR",
                    barmode="group",
                    yaxis={"range": [0.0, 1.02], "title": "Recall @ 5% FPR"},
                    height=360,
                )
                st.plotly_chart(
                    _apply_plotly_theme(fig_rec, force_light=force_light),
                    width="stretch",
                    theme="streamlit",
                    alt="Comparison of Recall at 5 percent false positive rate across models and S0 to S2 regimes.",
                )

            st.dataframe(
                bench_df,
                width="stretch",
                hide_index=True,
                alt="Full S0, S1, and S2 benchmark metrics table across all evaluated models.",
            )

    elif section == "Calibration audit":
        if not cal_audit:
            st.info("No calibration audit artifact found in artifacts/.")
            return
        st.markdown("#### Warm-vs-cold (S0 to S2) calibration and ECE drift")
        model_names = list(cal_audit.keys())
        default_idx = model_names.index("XGBoost") if "XGBoost" in model_names else 0
        sel_model = st.selectbox(
            "Model for calibration reliability diagrams",
            options=model_names,
            index=default_idx,
            key="cal_model_select",
        )
        splits_data = cal_audit[sel_model].get("splits", {})

        col_rel, col_ece = st.columns([1.3, 1.0])
        with col_rel:
            fig_rel = go.Figure()
            fig_rel.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect calibration",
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
                title=f"Reliability diagrams — {sel_model}",
                xaxis={"title": "Mean predicted confidence", "range": [0, 1]},
                yaxis={"title": "Empirical positive fraction", "range": [0, 1]},
                height=370,
            )
            st.plotly_chart(
                _apply_plotly_theme(fig_rel, force_light=force_light),
                width="stretch",
                theme="streamlit",
                alt=f"Raw and calibrated reliability curves for {sel_model} across S0, S1, and S2 splits.",
            )

        with col_ece:
            ece_regimes = [r for r in ("S0", "S1", "S2") if r in splits_data]
            fig_ece = go.Figure()
            fig_ece.add_trace(
                go.Bar(
                    name="ECE (raw)",
                    x=ece_regimes,
                    y=[splits_data[r].get("ece_raw", 0.0) for r in ece_regimes],
                    marker_color="#94A3B8",
                )
            )
            fig_ece.add_trace(
                go.Bar(
                    name="ECE (calibrated)",
                    x=ece_regimes,
                    y=[splits_data[r].get("ece_cal", 0.0) for r in ece_regimes],
                    marker_color=COLOR_MINOR,
                )
            )
            fig_ece.update_layout(
                title=f"Calibration drift (ECE) — {sel_model}",
                barmode="group",
                yaxis={"title": "Expected calibration error (lower is better)"},
                height=370,
            )
            st.plotly_chart(
                _apply_plotly_theme(fig_ece, force_light=force_light),
                width="stretch",
                theme="streamlit",
                alt=f"Expected calibration error before and after calibration for {sel_model} across S0, S1, and S2.",
            )

    elif section == "Ablations & PyTDC":
        if ablation:
            st.markdown("#### PU negative-sampling ablation (uniform vs. degree-matched)")
            abl_rows: list[dict[str, Any]] = []
            for cfg_name, models_dict in ablation.items():
                for mname, reg_dict in models_dict.items():
                    for reg, metrics in reg_dict.items():
                        abl_rows.append(
                            {
                                "Sampling": cfg_name,
                                "Model": mname,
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
                                name=f"XGBoost ({cfg_name})",
                                x=sub["Regime"],
                                y=sub["AUPRC"],
                                marker_color=color,
                            )
                        )
                fig_abl.update_layout(
                    title="XGBoost AUPRC sensitivity across PU negative-sampling regimes",
                    barmode="group",
                    yaxis={"range": [0, 1.02], "title": "AUPRC"},
                    height=340,
                )
                st.plotly_chart(
                    _apply_plotly_theme(fig_abl, force_light=force_light),
                    width="stretch",
                    theme="streamlit",
                    alt="XGBoost AUPRC sensitivity comparing uniform and degree-matched PU negative sampling.",
                )
                st.dataframe(
                    abl_df,
                    width="stretch",
                    hide_index=True,
                    alt="PU negative-sampling ablation metrics across models and S0 to S2 regimes.",
                )

        if pytdc_bench:
            st.markdown("#### Secondary external benchmark: PyTDC DrugBank DDI")
            if pytdc_bench.get("status") == "failed":
                st.warning(
                    f"PyTDC secondary benchmark did not complete: {pytdc_bench.get('error')}",
                    title="PyTDC benchmark incomplete",
                    icon=":material/warning:",
                )
            else:
                st.caption(
                    f"Dataset: {pytdc_bench.get('dataset', 'PyTDC DrugBank')} · "
                    f"Drugs: {pytdc_bench.get('n_drugs', 0):,} · "
                    f"Positive pairs: {pytdc_bench.get('n_positive_pairs', 0):,}"
                )
                pytdc_rows = [
                    {"Model": mname, "Regime": reg, **metrics}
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
        st.markdown("#### 10-case S1/S2 failure analysis inspector (5 FP + 5 FN)")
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
                            "Train deg A": it.get("train_deg_a"),
                            "Train deg B": it.get("train_deg_b"),
                        }
                        for it in items
                    ]
                )
                bucket_label = "false positive" if bucket_key == "false_positives" else "false negative"
                st.dataframe(
                    err_df,
                    width="stretch",
                    hide_index=True,
                    alt=f"Top {bucket_label} cases in the {err_split} cold-start split with Tanimoto similarity and node degrees.",
                )

                case_labels = [
                    f"{it.get('drug_a')} + {it.get('drug_b')} (p={float(it.get('predicted_prob', 0.0)):.3f})"
                    for it in items
                ]
                chosen_i = st.selectbox(
                    "Preview molecular structures",
                    options=list(range(len(items))),
                    format_func=lambda i, labels=case_labels: labels[i],
                    key=f"err_preview_{err_split}_{bucket_key}",
                )
                chosen_case = items[chosen_i]
                smi_a = chosen_case.get("smiles_a")
                smi_b = chosen_case.get("smiles_b")
                if smi_a and smi_b:
                    ca, cb = st.columns(2)
                    with ca:
                        _render_svg_card(
                            str(chosen_case.get("drug_a")),
                            str(smi_a),
                            render_highlighted_svg(str(smi_a), {}, width=360, height=230),
                        )
                    with cb:
                        _render_svg_card(
                            str(chosen_case.get("drug_b")),
                            str(smi_b),
                            render_highlighted_svg(str(smi_b), {}, width=360, height=230),
                        )


def _on_scenario_change() -> None:
    """Sync the regimen multiselect when the user clicks a sidebar demo scenario pill."""
    chosen = st.session_state.get("active_scenario")
    if chosen in SCENARIO_SPECS:
        preset_key, _ = SCENARIO_SPECS[chosen]
        st.session_state["selected_drugs"] = list(CLINICAL_PRESETS[preset_key]["drugs"])


def _on_regimen_change() -> None:
    """Sync the scenario pill selection when the user manually edits the medication list."""
    current_set = set(st.session_state.get("selected_drugs", []))
    matched: str | None = None
    for short_label, (preset_key, _) in SCENARIO_SPECS.items():
        if set(CLINICAL_PRESETS[preset_key]["drugs"]) == current_set:
            matched = short_label
            break
    st.session_state["active_scenario"] = matched


def _on_reset_regimen() -> None:
    """Reset the active regimen back to the default Warfarin + Aspirin demo scenario."""
    st.session_state["active_scenario"] = "Warfarin + Aspirin"
    st.session_state["selected_drugs"] = ["Warfarin", "Aspirin"]


def main() -> None:
    """Entry point for the IMEP Streamlit clinical decision-support application."""
    st.set_page_config(
        page_title="IMEP — Medication Error Prevention",
        page_icon=":material/medication:",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    engine = load_engine()
    available = engine.available_drugs()

    # Initialize session state cleanly in one place before instantiating widgets
    if "selected_drugs" not in st.session_state:
        st.session_state["selected_drugs"] = ["Warfarin", "Aspirin"]
    else:
        st.session_state["selected_drugs"] = [
            d for d in st.session_state["selected_drugs"] if d in available
        ]
    if "active_scenario" not in st.session_state:
        st.session_state["active_scenario"] = "Warfarin + Aspirin"

    # Top header row with inline academic badge/disclaimer popover + top-right theme switcher
    header_left, header_right = st.columns([4.2, 1.3], vertical_alignment="center")
    with header_left:
        st.title("Medication error prevention")
        st.caption(
            "Severity-aware DDI prediction, WHO ATC duplicate-therapy and ISMP LASA guardrails, "
            "safer-alternative swap simulation, and RDKit substructure XAI."
        )
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("Academic prototype", color="orange", icon=":material/science:")
            with st.popover("Disclaimer", icon=":material/info:"):
                st.markdown(DISCLAIMER_TEXT)

    with header_right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            theme_mode = st.segmented_control(
                "Theme",
                options=["System", "Light"],
                default="System",
                required=True,
                key="ui_theme_mode",
                label_visibility="collapsed",
            )

    force_light = theme_mode == "Light"
    if force_light:
        st.html(LIGHT_THEME_OVERRIDE_HTML)

    # Sidebar: Demo scenarios, prescription regimen, custom SMILES, and model configuration
    with st.sidebar:
        st.subheader("Demo scenarios")
        active_scenario = st.pills(
            "Demo scenarios",
            options=list(SCENARIO_SPECS.keys()),
            selection_mode="single",
            key="active_scenario",
            on_change=_on_scenario_change,
            label_visibility="collapsed",
        )
        if active_scenario in SCENARIO_SPECS:
            _, scenario_caption = SCENARIO_SPECS[active_scenario]
            st.caption(scenario_caption)

        st.divider()
        st.subheader("Prescription regimen (2–5 drugs)")
        selected_drugs = st.multiselect(
            "Medications",
            options=available,
            max_selections=5,
            key="selected_drugs",
            on_change=_on_regimen_change,
            help="Choose 2 to 5 distinct medications to screen all unordered drug pairs.",
        )
        st.button(
            "Reset",
            icon=":material/restart_alt:",
            on_click=_on_reset_regimen,
            width="content",
        )

        with st.expander("Add custom SMILES", icon=":material/science:", expanded=False):
            if len(selected_drugs) >= 5:
                st.warning(
                    "Regimen already has 5 of 5 medications. Remove one before adding a custom compound."
                )
            custom_name = st.text_input("Compound name", placeholder="e.g., NovelNSAID-01")
            custom_smiles = st.text_input(
                "Canonical SMILES",
                placeholder="e.g., CC(=O)Oc1ccc(F)cc1C(=O)O",
            )
            if st.button("Register and add", icon=":material/add:", width="stretch"):
                try:
                    badge = engine.register_custom_smiles(custom_name, custom_smiles)
                    current = list(st.session_state["selected_drugs"])
                    if badge.drug_name in current:
                        st.toast(
                            f"Updated {badge.drug_name} in catalog as unseen S2 drug.",
                            icon=":material/check_circle:",
                        )
                        st.rerun()
                    elif len(current) >= 5:
                        st.warning(
                            f"Registered {badge.drug_name} in catalog, but regimen already has 5 of 5 drugs. "
                            "Remove one medication to add it."
                        )
                    else:
                        current.append(badge.drug_name)
                        st.session_state["selected_drugs"] = current
                        st.session_state["active_scenario"] = None
                        st.toast(
                            f"Registered and added {badge.drug_name} as unseen S2 drug.",
                            icon=":material/check_circle:",
                        )
                        st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        st.divider()
        st.subheader("Model")
        model_mode = st.selectbox(
            "Inference model",
            options=list(SUPPORTED_MODEL_MODES),
            index=SUPPORTED_MODEL_MODES.index(MODEL_MODE_HYBRID),
            help="Choose the calibrated ML backend used to compute pairwise P(DDI) and severity tiers.",
        )
        loaded_flags = engine.loaded_models
        if engine.has_trained_models:
            active_list = [k for k, v in loaded_flags.items() if v]
            st.caption(f"Loaded artifacts: {', '.join(active_list)}")
        else:
            st.caption("Runtime mode: clinical reference fallback.")

        st.divider()
        st.caption(DISCLAIMER_TEXT)

    tab1, tab2, tab3 = st.tabs(
        [
            ":material/shield: Safety screening",
            ":material/biotech: Substructure XAI",
            ":material/analytics: Benchmarks & audit",
        ]
    )

    screening_result: RegimenScreeningResult | None = None
    regimen_error: str | None = None
    if len(selected_drugs) < 2:
        regimen_error = (
            "Select at least 2 distinct medications (up to 5) in the sidebar or pick a demo scenario."
        )
    else:
        try:
            screening_result = engine.screen_regimen(
                selected_drugs,
                model_mode=model_mode,
                compute_recommendations=True,
            )
        except ValueError as exc:
            regimen_error = str(exc)

    with tab1:
        if regimen_error or screening_result is None:
            st.warning(
                regimen_error or "Unable to screen regimen.",
                title="Regimen incomplete",
                icon=":material/info:",
            )
        else:
            _render_tab_screening(
                engine,
                screening_result,
                model_mode=model_mode,
                force_light=force_light,
            )

    with tab2:
        if regimen_error or screening_result is None:
            st.warning(
                regimen_error or "Select 2 to 5 drugs to inspect substructure explanations.",
                title="Regimen incomplete",
                icon=":material/info:",
            )
        else:
            _render_tab_xai(engine, screening_result)

    with tab3:
        _render_tab_benchmarks(force_light=force_light)


if __name__ == "__main__":
    main()
