"""Interactive Clinical Decision-Support Web Application for IMEP."""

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
import streamlit.components.v1 as components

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

# High-contrast accessible clinical palette (WCAG AA on white/light-neutral surfaces)
COLOR_MAJOR = "#DC2626"
COLOR_MODERATE = "#D97706"
COLOR_MINOR = "#2563EB"
COLOR_SAFE = "#059669"
COLOR_NEUTRAL = "#475569"
COLOR_SLATE = "#0F172A"

DISCLAIMER_TEXT = (
    "Academic Research Prototype Only — Not a Certified Medical Device. "
    "Outputs are strictly for ML Lab evaluation and educational demonstration; "
    "do not use for clinical prescribing."
)

CLINICAL_CSS = """
<style>
  .stApp {
    background-color: #F8FAFC;
    color: #0F172A;
  }
  .imep-disclaimer {
    background-color: #FFFBEB;
    border: 1px solid #F59E0B;
    border-left: 5px solid #D97706;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin-bottom: 1rem;
    color: #78350F;
    font-size: 0.9rem;
    line-height: 1.45;
  }
  .imep-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-bottom: 0.5rem;
  }
  .imep-title {
    font-size: 1.65rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0;
  }
  .imep-subtitle {
    font-size: 0.92rem;
    color: #475569;
    margin: 0 0 0.75rem 0;
  }
  .imep-badge-grid {
    display: flex;
    flex-wrap: wrap;
    gap: 0.6rem;
    margin: 0.4rem 0 1rem 0;
  }
  .imep-drug-badge {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.55rem 0.8rem;
    min-width: 175px;
    flex: 1 1 180px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .imep-pill {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    padding: 0.14rem 0.5rem;
    border-radius: 999px;
    margin-left: 0.35rem;
  }
  .imep-alert-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.65rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .imep-kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.7rem 0.9rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  .imep-kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.03em;
    color: #64748B;
  }
  .imep-kpi-value {
    font-size: 1.45rem;
    font-weight: 700;
    margin-top: 0.2rem;
    color: #0F172A;
  }
  .imep-swap-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 8px;
    padding: 0.9rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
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


def _split_badge_style(split: str) -> tuple[str, str, str]:
    """Return `(label, bg_hex, fg_hex)` for a drug's training split status."""
    if split == "train":
        return ("In-Distribution (S0)", "#ECFDF5", "#047857")
    if split == "val":
        return ("Validation Holdout", "#EFF6FF", "#1D4ED8")
    if split == "test":
        return ("Cold-Start Test (S1/S2)", "#FFFBEB", "#B45309")
    return ("Novel / Unseen (S2)", "#FEF2F2", "#B91C1C")


def _build_network_risk_figure(result: RegimenScreeningResult) -> go.Figure:
    """Build an interactive Plotly prescription risk graph with colored severity edges."""
    badges = result.drug_badges
    n = len(badges)
    positions: dict[str, tuple[float, float]] = {}
    for idx, badge in enumerate(badges):
        angle = (math.pi / 2.0) + (2.0 * math.pi * idx / max(n, 1))
        positions[badge.drug_name] = (math.cos(angle), math.sin(angle))

    fig = go.Figure()

    # Draw pairwise risk edges + invisible midpoint hover markers for rich tooltips
    mid_x: list[float] = []
    mid_y: list[float] = []
    mid_hover: list[str] = []
    mid_colors: list[str] = []

    for pair in result.pair_analyses:
        x0, y0 = positions[pair.drug_a]
        x1, y1 = positions[pair.drug_b]
        color = _severity_color(pair.severity_label, pair.risk_index)
        width = 2.0 + 7.0 * float(pair.risk_index)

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
            f"Severity Tier: <b>{pair.severity_label}</b><br>"
            f"Risk Index: <b>{pair.risk_index:.3f}</b><br>"
            f"Calibrated P(DDI): {pair.ddi_prob:.3f}<br>"
            f"P(Minor/Mod/Major): {pair.severity_probs[0]:.2f} / "
            f"{pair.severity_probs[1]:.2f} / {pair.severity_probs[2]:.2f}<br>"
            f"Regime: {pair.regime_badge}<br>"
            f"DDInter Ref: {ref_note}"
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
                    "size": 26,
                    "color": mid_colors,
                    "line": {"color": "#FFFFFF", "width": 1.5},
                },
                hovertext=mid_hover,
                hoverinfo="text",
                showlegend=False,
            )
        )

    # Draw drug nodes colored by S0/Train vs Cold-Start/Unseen status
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
            node_colors.append("#0F766E")
        elif badge.split == "val":
            node_colors.append(COLOR_MINOR)
        elif badge.split == "test":
            node_colors.append(COLOR_MODERATE)
        else:
            node_colors.append(COLOR_MAJOR)

        atc_str = ", ".join(badge.atc_codes) if badge.atc_codes else "Unmapped"
        split_label, _, _ = _split_badge_style(badge.split)
        node_hover.append(
            f"<b>{html.escape(badge.drug_name)}</b><br>"
            f"Split Status: {split_label}<br>"
            f"Train Degree: {badge.train_degree}<br>"
            f"WHO ATC: {html.escape(atc_str)}<br>"
            f"SMILES: {html.escape(badge.canonical_smiles[:48])}"
        )

    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            textfont={"size": 13, "color": COLOR_SLATE, "family": "sans-serif"},
            marker={
                "size": 30,
                "color": node_colors,
                "line": {"color": "#FFFFFF", "width": 2.5},
            },
            hovertext=node_hover,
            hoverinfo="text",
            showlegend=False,
        )
    )

    fig.update_layout(
        height=390,
        margin={"l": 20, "r": 20, "t": 20, "b": 20},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        xaxis={"visible": False, "range": [-1.45, 1.45]},
        yaxis={"visible": False, "range": [-1.35, 1.45], "scaleanchor": "x", "scaleratio": 1},
    )
    return fig


def _render_kpi_card(label: str, value: str, accent_color: str = COLOR_SLATE) -> None:
    """Render a clean bordered clinical KPI card."""
    st.markdown(
        f"""
        <div class="imep-kpi-card" style="border-top: 3px solid {accent_color};">
          <div class="imep-kpi-label">{html.escape(label)}</div>
          <div class="imep-kpi-value" style="color: {accent_color};">{html.escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_drug_badges(badges: list[DrugRegimeBadge]) -> None:
    """Render the S0/S1/S2 seen-vs-unseen confidence badge strip for every drug in the regimen."""
    cards: list[str] = []
    for badge in badges:
        label, bg_hex, fg_hex = _split_badge_style(badge.split)
        atc_str = ", ".join(badge.atc_codes[:3]) if badge.atc_codes else "No ATC code"
        cards.append(
            f"""
            <div class="imep-drug-badge">
              <div style="font-weight: 700; font-size: 0.95rem; color: #0F172A;">
                {html.escape(badge.drug_name)}
                <span class="imep-pill" style="background: {bg_hex}; color: {fg_hex};">
                  {html.escape(label)}
                </span>
              </div>
              <div style="font-size: 0.78rem; color: #475569; margin-top: 0.3rem;">
                Train Degree: <b>{badge.train_degree}</b> &middot; ATC: <code>{html.escape(atc_str)}</code>
              </div>
            </div>
            """
        )
    st.markdown(f'<div class="imep-badge-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _render_svg_card(title: str, canonical_smiles: str, svg_xml: str, height: int = 305) -> None:
    """Embed a crisp RDKit 2D molecular SVG inside a neutral framed card."""
    st.markdown(f"**{title}**")
    st.caption(f"Canonical SMILES: `{canonical_smiles}`")
    framed_html = (
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:8px;'
        'padding:8px;display:flex;justify-content:center;align-items:center;">'
        f"{svg_xml}</div>"
    )
    components.html(framed_html, height=height, scrolling=False)


def _render_tab_screening(
    engine: IMEPInferenceEngine,
    result: RegimenScreeningResult,
    model_mode: str,
) -> None:
    """Tab 1: Prescription Safety Screening, Risk Network, Guardrails, and Swap Simulator."""
    max_risk = max((p.risk_index for p in result.pair_analyses), default=0.0)
    major_count = sum(1 for p in result.pair_analyses if p.severity_label == "Major")
    dup_count = len(result.guardrails.atc_duplicates)
    lasa_regimen_count = len(result.guardrails.lasa_alerts)
    lasa_catalog_count = len(result.guardrails.catalog_lasa_warnings)

    # Top KPI strip
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        risk_color = (
            COLOR_MAJOR if max_risk >= 0.60 else COLOR_MODERATE if max_risk >= 0.35 else COLOR_SAFE
        )
        _render_kpi_card("Max Risk Index", f"{max_risk:.3f}", risk_color)
    with k2:
        _render_kpi_card("Major DDIs", str(major_count), COLOR_MAJOR if major_count else COLOR_SAFE)
    with k3:
        _render_kpi_card("ATC Duplicates", str(dup_count), COLOR_MODERATE if dup_count else COLOR_SAFE)
    with k4:
        lasa_label = f"{lasa_regimen_count} (+{lasa_catalog_count} ref)"
        _render_kpi_card(
            "LASA Alerts",
            lasa_label,
            COLOR_MAJOR if lasa_regimen_count else COLOR_MINOR if lasa_catalog_count else COLOR_SAFE,
        )
    with k5:
        lat_color = COLOR_SAFE if result.latency_ms < 2000.0 else COLOR_MAJOR
        _render_kpi_card("CPU Latency", f"{result.latency_ms:.1f} ms", lat_color)

    st.markdown("#### Drug Generalization Status ($S_0$ Warm vs. $S_1/S_2$ Cold-Start)")
    _render_drug_badges(result.drug_badges)

    # Interactive Risk Graph + Guardrails Panel
    col_graph, col_guard = st.columns([1.35, 1.0], gap="large")
    with col_graph:
        st.markdown("#### Prescription Interaction Risk Graph")
        st.caption(
            "Edge color indicates severity tier (Red = Major, Amber = Moderate, Blue = Minor, Green = Low Risk); "
            "edge thickness and midpoint badge show composite Risk Index."
        )
        fig = _build_network_risk_figure(result)
        st.plotly_chart(fig, use_container_width=True)

    with col_guard:
        st.markdown("#### Clinical Guardrails (ATC & ISMP LASA)")
        has_primary_alert = bool(
            result.guardrails.atc_duplicates or result.guardrails.lasa_alerts
        )
        if not has_primary_alert:
            st.markdown(
                f"""
                <div class="imep-alert-card" style="border-left: 4px solid {COLOR_SAFE};">
                  <b style="color:{COLOR_SAFE};">No Intra-Regimen ATC Duplicate or LASA Conflict</b>
                  <div style="font-size:0.85rem;color:#475569;margin-top:0.25rem;">
                    Entered medications belong to distinct WHO ATC subgroups and do not match high-risk LASA confusion pairs.
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for dup in result.guardrails.atc_duplicates:
            accent = COLOR_MAJOR if dup.level == 4 else COLOR_MODERATE
            st.markdown(
                f"""
                <div class="imep-alert-card" style="border-left: 4px solid {accent};">
                  <b style="color:{accent};">ATC Level-{dup.level} Duplicate Therapy ({html.escape(dup.shared_code)})</b>
                  <div style="font-size:0.86rem;color:#0F172A;margin-top:0.2rem;">
                    <b>{html.escape(dup.drug_a)}</b> &amp; <b>{html.escape(dup.drug_b)}</b>
                  </div>
                  <div style="font-size:0.82rem;color:#475569;margin-top:0.15rem;">
                    {html.escape(dup.class_description)} &middot; Severity: <b>{html.escape(dup.severity)}</b>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        for lasa in result.guardrails.lasa_alerts:
            accent = COLOR_MAJOR if lasa.risk_tier == "High" else COLOR_MODERATE
            ismp_tag = "ISMP Listed" if lasa.ismp_listed else "Phonetic/Orthographic Flag"
            st.markdown(
                f"""
                <div class="imep-alert-card" style="border-left: 4px solid {accent};">
                  <b style="color:{accent};">ISMP LASA Name-Confusion Alert ({ismp_tag})</b>
                  <div style="font-size:0.86rem;color:#0F172A;margin-top:0.2rem;">
                    <b>{html.escape(lasa.drug_a)}</b> vs. <b>{html.escape(lasa.drug_b)}</b>
                    (Levenshtein: {lasa.levenshtein_similarity:.2f}, Phonetic: {lasa.phonetic_match})
                  </div>
                  <div style="font-size:0.82rem;color:#475569;margin-top:0.15rem;">
                    {html.escape(lasa.note)}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if result.guardrails.catalog_lasa_warnings:
            with st.expander(
                f"External ISMP Dispensing Look-Alike Warnings ({len(result.guardrails.catalog_lasa_warnings)})",
                expanded=False,
            ):
                for warn in result.guardrails.catalog_lasa_warnings:
                    st.markdown(
                        f"- **{warn.drug_a}** may be confused with **{warn.drug_b}** "
                        f"*(sim={warn.levenshtein_similarity:.2f})* — {warn.note}"
                    )

    # Pairwise Severity & Risk Table
    st.markdown("#### Pairwise Severity & Risk Breakdown")
    pair_rows = [
        {
            "Drug Pair": f"{p.drug_a} + {p.drug_b}",
            "Regime": p.regime_badge,
            "P(DDI)": round(p.ddi_prob, 4),
            "P(Minor)": round(p.severity_probs[0], 3),
            "P(Moderate)": round(p.severity_probs[1], 3),
            "P(Major)": round(p.severity_probs[2], 3),
            "Severity Tier": p.severity_label,
            "Risk Index": round(p.risk_index, 4),
            "DDInter Reference": p.known_ddinter_severity or "—",
            "Model Used": p.model_used,
        }
        for p in result.pair_analyses
    ]
    st.dataframe(pd.DataFrame(pair_rows), use_container_width=True, hide_index=True)

    # Safer Alternative Swap Simulator
    st.markdown("#### Safer Alternative Swap Simulator")
    if not result.recommendations:
        st.success(
            "No Major DDI (Risk Index >= 0.45) or ATC Duplicate Therapy triggered automatic substitution for this regimen."
        )
        return

    offending_drugs = list(result.recommendations.keys())
    c_sel1, c_sel2 = st.columns(2)
    with c_sel1:
        selected_target = st.selectbox(
            "Offending Drug to Replace",
            options=offending_drugs,
            key="swap_target_drug",
        )
    recs = result.recommendations[selected_target]
    rec_labels = [
        (
            f"{rec.candidate_drug} ({rec.match_level}: {rec.shared_atc_code} | "
            f"Delta Max Risk: {rec.delta_max_risk:+.3f})"
        )
        for rec in recs
    ]
    with c_sel2:
        selected_rec_idx = st.selectbox(
            "Recommended Safer ATC Substitute",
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
    before_mean = sum(p.risk_index for p in before_res.pair_analyses) / len(before_res.pair_analyses)
    after_max = max(p.risk_index for p in after_res.pair_analyses)
    after_mean = sum(p.risk_index for p in after_res.pair_analyses) / len(after_res.pair_analyses)
    delta_max = before_max - after_max
    delta_mean = before_mean - after_mean

    col_before, col_after = st.columns(2, gap="medium")
    with col_before:
        st.markdown(
            f"""
            <div class="imep-swap-card" style="border-left: 4px solid {COLOR_MAJOR};">
              <div style="font-size:0.8rem;font-weight:600;color:#64748B;">BEFORE SWAP</div>
              <div style="font-size:1rem;font-weight:700;margin:0.2rem 0;">
                {html.escape(" + ".join(before_res.drugs))}
              </div>
              <div style="font-size:0.9rem;color:#0F172A;">
                Max Risk Index: <b>{before_max:.3f}</b> &middot; Mean Risk: <b>{before_mean:.3f}</b><br>
                ATC Duplicates: <b>{len(before_res.guardrails.atc_duplicates)}</b>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_after:
        after_accent = COLOR_SAFE if delta_max >= 0.0 and not chosen_rec.introduces_atc_duplicate else COLOR_MODERATE
        st.markdown(
            f"""
            <div class="imep-swap-card" style="border-left: 4px solid {after_accent};">
              <div style="font-size:0.8rem;font-weight:600;color:#64748B;">
                AFTER SWAP ({html.escape(selected_target)} &rarr; {html.escape(chosen_rec.candidate_drug)})
              </div>
              <div style="font-size:1rem;font-weight:700;margin:0.2rem 0;">
                {html.escape(" + ".join(after_res.drugs))}
              </div>
              <div style="font-size:0.9rem;color:#0F172A;">
                Max Risk Index: <b>{after_max:.3f}</b>
                (<span style="color:{after_accent};font-weight:600;">&Delta; {delta_max:+.3f}</span>) &middot;
                Mean Risk: <b>{after_mean:.3f}</b> (&Delta; {delta_mean:+.3f})<br>
                ATC Duplicates: <b>{len(after_res.guardrails.atc_duplicates)}</b>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(f"**Clinical Guidance ({chosen_rec.candidate_drug}):** {chosen_rec.clinical_note}")

    rec_table = pd.DataFrame(
        [
            {
                "Candidate Substitute": r.candidate_drug,
                "Match Level": r.match_level,
                "ATC Code": r.shared_atc_code,
                "Orig Max Risk": round(r.original_regimen_max_risk, 3),
                "New Max Risk": round(r.new_regimen_max_risk, 3),
                "Delta Max Risk": round(r.delta_max_risk, 3),
                "Introduces Major DDI": r.introduces_major_ddi,
                "Introduces ATC Dup": r.introduces_atc_duplicate,
                "Clinical Note": r.clinical_note,
            }
            for r in recs
        ]
    )
    st.dataframe(rec_table, use_container_width=True, hide_index=True)


def _render_tab_xai(engine: IMEPInferenceEngine, result: RegimenScreeningResult) -> None:
    """Tab 2: RDKit 2D Substructure Explainability via TreeSHAP bitInfo or GATv2 attention."""
    st.markdown("#### RDKit 2D Molecular Substructure Attribution")
    st.caption(
        "Traces positive model attribution mass (XGBoost TreeSHAP Morgan bitInfo or Siamese GATv2 "
        "node attention) back onto exact RDKit atomic environments (amber = moderate, crimson = highest contribution)."
    )

    pair_options = result.pair_analyses
    pair_labels = [
        f"{p.drug_a} + {p.drug_b} — {p.severity_label} (Risk={p.risk_index:.3f}, {p.regime_badge})"
        for p in pair_options
    ]
    col_p, col_m = st.columns([1.4, 1.0])
    with col_p:
        selected_idx = st.selectbox(
            "Select Drug Pair to Explain",
            options=list(range(len(pair_options))),
            format_func=lambda i: pair_labels[i],
            key="xai_pair_idx",
        )
    with col_m:
        method_choice = st.radio(
            "Attribution Method",
            options=["XGBoost TreeSHAP (bitInfo)", "Siamese GATv2 Node Attention"],
            horizontal=True,
            key="xai_method_choice",
        )

    selected_pair: PairAnalysis = pair_options[selected_idx]
    method_key = "shap" if "TreeSHAP" in method_choice else "gatv2"
    explanation = engine.explain_pair(selected_pair.drug_a, selected_pair.drug_b, method=method_key)

    st.markdown(
        f"**Active Renderer:** `{explanation.method}` &middot; "
        f"**Pair Risk Index:** `{selected_pair.risk_index:.3f}` &middot; "
        f"**Calibrated P(DDI):** `{selected_pair.ddi_prob:.3f}`"
    )
    if explanation.method == "Fingerprint-Overlap":
        st.info(
            "Trained model weights for the selected XAI backend are not present in `artifacts/models/`; "
            "displaying symmetric RDKit ECFP4 substructure overlap highlighting as a fallback."
        )

    col_a, col_b = st.columns(2, gap="large")
    for col, sub_attr in ((col_a, explanation.drug_a), (col_b, explanation.drug_b)):
        with col:
            _render_svg_card(sub_attr.drug_name, sub_attr.canonical_smiles, sub_attr.svg)
            if sub_attr.top_bits:
                bits_df = pd.DataFrame(
                    [
                        {"Morgan ECFP4 Bit": int(bit_id), "Attribution Weight": round(float(score), 5)}
                        for bit_id, score in sub_attr.top_bits[:8]
                    ]
                )
                st.markdown(f"Top Contributing Morgan Bits — **{sub_attr.drug_name}**")
                st.dataframe(bits_df, use_container_width=True, hide_index=True)
            else:
                top_atoms = sorted(
                    sub_attr.atom_weights.items(), key=lambda kv: (-kv[1], kv[0])
                )[:8]
                atoms_df = pd.DataFrame(
                    [
                        {"Atom Index": int(a_idx), "Normalized Attention": round(float(w), 4)}
                        for a_idx, w in top_atoms
                    ]
                )
                st.markdown(f"Top Attended Atoms — **{sub_attr.drug_name}**")
                st.dataframe(atoms_df, use_container_width=True, hide_index=True)


def _render_tab_benchmarks() -> None:
    """Tab 3: Dynamic S0/S1/S2 Benchmarks, Calibration Drift, Ablations, PyTDC, and Error Analysis."""
    st.markdown("#### Leakage-Free $S_0 / S_1 / S_2$ Evaluation & Calibration Audit")
    st.caption(
        "All charts load dynamically from exported Kaggle GPU benchmark artifacts in `artifacts/`."
    )

    eda_stats = _load_json_artifact(str(ARTIFACTS_DIR / "eda_stats.json"))
    bench_df = _load_csv_artifact(str(ARTIFACTS_DIR / "benchmark_table.csv"))
    cal_audit = _load_json_artifact(str(ARTIFACTS_DIR / "calibration_audit.json"))
    ablation = _load_json_artifact(str(ARTIFACTS_DIR / "ablation_neg_sampling.json"))
    pytdc_bench = _load_json_artifact(str(ARTIFACTS_DIR / "pytdc_secondary_benchmark.json"))
    err_cases = _load_json_artifact(str(ARTIFACTS_DIR / "error_analysis_s1_s2.json"))

    if not any([eda_stats, bench_df is not None, cal_audit, ablation, pytdc_bench, err_cases]):
        st.info(
            "Benchmark artifacts have not been downloaded into `artifacts/` yet. "
            "Run the Kaggle GPU pipeline (`kaggle_pipeline/run_pipeline.py`) and place exported files "
            "into `artifacts/` to populate live S0/S1/S2 charts, calibration diagrams, and error cases."
        )
        return

    # 1. EDA Summary
    if eda_stats:
        st.markdown("##### 1. Dataset Coverage & Structural Diversity (DDInter)")
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            _render_kpi_card("Filtered DDI Pairs", f"{int(eda_stats.get('filtered_pairs', 0)):,}")
        with e2:
            _render_kpi_card("Catalog Drugs", f"{int(eda_stats.get('filtered_unique_drugs', 0)):,}")
        with e3:
            _render_kpi_card("SMILES Coverage", f"{float(eda_stats.get('smiles_coverage_pct', 0.0)):.1f}%")
        with e4:
            _render_kpi_card("Murcko Scaffolds", f"{int(eda_stats.get('unique_murcko_scaffolds', 0)):,}")

    # 2. S0 / S1 / S2 Benchmark Table & Grouped Bar Charts
    if bench_df is not None and not bench_df.empty:
        st.markdown("##### 2. Multi-Paradigm $S_0 / S_1 / S_2$ Benchmark")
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
                title="AUPRC across S0 (Warm), S1 (Half-Cold), S2 (Full-Cold)",
                barmode="group",
                yaxis={"range": [0.0, 1.02], "title": "AUPRC"},
                height=360,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_auprc, use_container_width=True)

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
                title="Clinical Alert-Fatigue Metric: Recall @ 5% FPR",
                barmode="group",
                yaxis={"range": [0.0, 1.02], "title": "Recall @ 5% FPR"},
                height=360,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_rec, use_container_width=True)

        st.dataframe(bench_df, use_container_width=True, hide_index=True)

    # 3. Warm-vs-Cold Calibration Diagrams & ECE Drift
    if cal_audit:
        st.markdown("##### 3. Warm-vs-Cold ($S_0 \\to S_2$) Calibration & ECE Drift")
        model_names = list(cal_audit.keys())
        default_idx = model_names.index("XGBoost") if "XGBoost" in model_names else 0
        sel_model = st.selectbox(
            "Select Model for Calibration Reliability Diagrams",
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
                    name="Perfect Calibration",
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
                title=f"Reliability Diagrams — {sel_model}",
                xaxis={"title": "Mean Predicted Confidence", "range": [0, 1]},
                yaxis={"title": "Empirical Positive Fraction", "range": [0, 1]},
                height=370,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_rel, use_container_width=True)

        with col_ece:
            ece_regimes = [r for r in ("S0", "S1", "S2") if r in splits_data]
            fig_ece = go.Figure()
            fig_ece.add_trace(
                go.Bar(
                    name="ECE (Raw)",
                    x=ece_regimes,
                    y=[splits_data[r].get("ece_raw", 0.0) for r in ece_regimes],
                    marker_color="#94A3B8",
                )
            )
            fig_ece.add_trace(
                go.Bar(
                    name="ECE (Calibrated)",
                    x=ece_regimes,
                    y=[splits_data[r].get("ece_cal", 0.0) for r in ece_regimes],
                    marker_color=COLOR_MINOR,
                )
            )
            fig_ece.update_layout(
                title=f"Calibration Drift (ECE) — {sel_model}",
                barmode="group",
                yaxis={"title": "Expected Calibration Error (lower is better)"},
                height=370,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_ece, use_container_width=True)

    # 4. PU Negative Sampling Ablation
    if ablation:
        st.markdown("##### 4. PU Negative-Sampling Ablation (Uniform vs. Degree-Matched)")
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
                        go.Bar(name=f"XGBoost ({cfg_name})", x=sub["Regime"], y=sub["AUPRC"], marker_color=color)
                    )
            fig_abl.update_layout(
                title="XGBoost AUPRC Sensitivity Across PU Negative-Sampling Regimes",
                barmode="group",
                yaxis={"range": [0, 1.02], "title": "AUPRC"},
                height=340,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
            )
            st.plotly_chart(fig_abl, use_container_width=True)
            st.dataframe(abl_df, use_container_width=True, hide_index=True)

    # 5. Secondary PyTDC DrugBank DDI Benchmark
    if pytdc_bench:
        st.markdown("##### 5. Secondary External Benchmark: PyTDC DrugBank DDI")
        if pytdc_bench.get("status") == "failed":
            st.warning(f"PyTDC secondary benchmark did not complete: {pytdc_bench.get('error')}")
        else:
            st.caption(
                f"Dataset: {pytdc_bench.get('dataset', 'PyTDC DrugBank')} | "
                f"Drugs: {pytdc_bench.get('n_drugs', 0):,} | "
                f"Positive Pairs: {pytdc_bench.get('n_positive_pairs', 0):,}"
            )
            pytdc_rows = [
                {"Model": mname, "Regime": reg, **metrics}
                for mname, reg_map in pytdc_bench.get("models", {}).items()
                for reg, metrics in reg_map.items()
            ]
            if pytdc_rows:
                st.dataframe(pd.DataFrame(pytdc_rows), use_container_width=True, hide_index=True)

    # 6. 10-Case S1/S2 Error Analysis Inspector
    if err_cases:
        st.markdown("##### 6. 10-Case $S_1 / S_2$ Failure Analysis Inspector (5 FP + 5 FN)")
        err_split = st.radio(
            "Inspect Cold-Start Split",
            options=[s for s in ("S1", "S2") if s in err_cases],
            horizontal=True,
            key="err_split_radio",
        )
        split_cases = err_cases.get(err_split, {})
        sub_fp, sub_fn = st.tabs(["Top 5 False Positives", "Top 5 False Negatives"])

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
                            "Pred Prob": round(float(it.get("predicted_prob", 0.0)), 4),
                            "True Label": it.get("label"),
                            "True Severity": it.get("severity_label", "None"),
                            "Tanimoto": it.get("tanimoto"),
                            "Train Deg A": it.get("train_deg_a"),
                            "Train Deg B": it.get("train_deg_b"),
                        }
                        for it in items
                    ]
                )
                st.dataframe(err_df, use_container_width=True, hide_index=True)

                case_labels = [
                    f"{it.get('drug_a')} + {it.get('drug_b')} (p={float(it.get('predicted_prob', 0.0)):.3f})"
                    for it in items
                ]
                chosen_i = st.selectbox(
                    "Preview Molecular Structures",
                    options=list(range(len(items))),
                    format_func=lambda i: case_labels[i],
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
                            height=255,
                        )
                    with cb:
                        _render_svg_card(
                            str(chosen_case.get("drug_b")),
                            str(smi_b),
                            render_highlighted_svg(str(smi_b), {}, width=360, height=230),
                            height=255,
                        )


def main() -> None:
    """Entry point for the IMEP Streamlit clinical decision-support application."""
    st.set_page_config(
        page_title="IMEP — Intelligent Medication Error Prevention",
        page_icon="⚕️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CLINICAL_CSS, unsafe_allow_html=True)

    engine = load_engine()

    # Initialize session state defaults cleanly
    if "selected_drugs" not in st.session_state:
        st.session_state["selected_drugs"] = ["Warfarin", "Aspirin"]

    # Sidebar: Clinical Presets, Regimen Selector, Custom SMILES, Model Mode
    with st.sidebar:
        st.markdown("### Clinical Presets")
        st.caption("One-click scenarios from PRD Section 8:")
        for preset_name, preset_meta in CLINICAL_PRESETS.items():
            if st.button(preset_name, use_container_width=True, key=f"preset_{preset_name}"):
                st.session_state["selected_drugs"] = list(preset_meta["drugs"])

        st.divider()
        st.markdown("### Prescription Regimen (2–5 Drugs)")
        available = engine.available_drugs()
        # Keep any previously selected drugs that exist in the catalog
        valid_defaults = [d for d in st.session_state["selected_drugs"] if d in available]
        selected_drugs = st.multiselect(
            "Select Medications",
            options=available,
            default=valid_defaults,
            max_selections=5,
            help="Choose 2 to 5 distinct medications to screen all pairwise interactions.",
        )
        st.session_state["selected_drugs"] = selected_drugs

        with st.expander("Add Custom SMILES (Cold-Start S2)", expanded=False):
            custom_name = st.text_input("Compound Name", placeholder="e.g., NovelNSAID-01")
            custom_smiles = st.text_input("Canonical SMILES", placeholder="e.g., CC(=O)Oc1ccc(F)cc1C(=O)O")
            if st.button("Register & Add to Regimen", use_container_width=True):
                try:
                    badge = engine.register_custom_smiles(custom_name, custom_smiles)
                    current = list(st.session_state["selected_drugs"])
                    if badge.drug_name not in current and len(current) < 5:
                        current.append(badge.drug_name)
                        st.session_state["selected_drugs"] = current
                    st.success(f"Registered {badge.drug_name} as Unseen (S2).")
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))

        st.divider()
        st.markdown("### Model Configuration")
        model_mode = st.selectbox(
            "Inference Model",
            options=list(SUPPORTED_MODEL_MODES),
            index=SUPPORTED_MODEL_MODES.index(MODEL_MODE_HYBRID),
        )
        loaded_flags = engine.loaded_models
        if engine.has_trained_models:
            active_list = [k for k, v in loaded_flags.items() if v]
            st.caption(f"Loaded artifacts: {', '.join(active_list)}")
        else:
            st.caption("Runtime mode: Clinical Reference Fallback (awaiting trained Kaggle artifacts).")

    # Main Header + Prominent Academic Disclaimer Banner (visible on ALL tabs)
    st.markdown(
        """
        <div class="imep-header">
          <div class="imep-title">IMEP — Intelligent Medication Error Prevention</div>
        </div>
        <div class="imep-subtitle">
          Severity-aware DDI prediction, WHO ATC duplicate-therapy &amp; ISMP LASA guardrails,
          active safer-alternative swap simulation, and RDKit substructure explainability.
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="imep-disclaimer"><strong>Disclaimer:</strong> {html.escape(DISCLAIMER_TEXT)}</div>',
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Prescription Safety Screening & Swap Simulator",
            "2. RDKit Substructure Explainability (XAI)",
            "3. S0/S1/S2 Benchmarks, Calibration & Error Analysis",
        ]
    )

    screening_result: RegimenScreeningResult | None = None
    regimen_error: str | None = None
    if len(selected_drugs) < 2:
        regimen_error = "Select at least **2** distinct medications (up to 5) in the sidebar or click a clinical preset."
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
            st.warning(regimen_error or "Unable to screen regimen.")
        else:
            _render_tab_screening(engine, screening_result, model_mode=model_mode)

    with tab2:
        if regimen_error or screening_result is None:
            st.warning(regimen_error or "Select 2 to 5 drugs to inspect substructure explanations.")
        else:
            _render_tab_xai(engine, screening_result)

    with tab3:
        _render_tab_benchmarks()


if __name__ == "__main__":
    main()
