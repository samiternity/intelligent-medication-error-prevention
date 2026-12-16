"""Ultra-clean clinical decision-support web application for IMEP (Variation A+)."""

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
from src.recommender import AlternativeRecommendation  # noqa: E402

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
    "Outputs are for ML evaluation and demonstration; do not use for clinical prescribing."
)

# 4 concise 1-line viva demo chips mapped to canonical CLINICAL_PRESETS keys
SCENARIO_CHIPS: dict[str, str] = {
    "Warfarin + Aspirin": "Warfarin + Aspirin (Major Bleeding DDI)",
    "Sildenafil + Nitroglycerin": "Sildenafil + Nitroglycerin (Severe Hypotension DDI)",
    "Ibuprofen + Naproxen": "Ibuprofen + Naproxen (ATC M01AE Duplicate Therapy)",
    "Hydralazine + Hydroxyzine": "Hydralazine + Hydroxyzine (ISMP LASA Name-Confusion)",
}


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


def _render_verdict_panel(result: RegimenScreeningResult) -> None:
    """Render the single focused verdict panel with highest-priority finding and primary swap action."""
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

        # Secondary guardrail alerts concisely as 1-line captions inside the same panel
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

        # Single concise OOD / regime trust caption for the top pair
        st.caption(_format_confidence_caption(top_pair))
        if top_pair.confidence_tier.startswith("Clinical Rule") and top_pair.ddi_prob < 0.30:
            st.caption(
                f"Deterministic clinical pharmacology rule overrode the 2D structural ML model "
                f"(ML prob {top_pair.ddi_prob * 100:.0f}% — electrolyte/transporter/PD risk is not captured by 2D graph alone)."
            )

        # One Primary Action: Swap to <Top Candidate> (strictly safer swaps only)
        has_warfarin = any(d.lower() == "warfarin" for d in result.drugs)
        ranked_swaps: list[tuple[str, AlternativeRecommendation]] = [
            (target, rec)
            for target, recs in result.recommendations.items()
            for rec in recs
            if not rec.introduces_major_ddi
            and not rec.introduces_atc_duplicate
            and rec.delta_max_risk >= 0.05
        ]
        if ranked_swaps:
            ranked_swaps.sort(
                key=lambda item: (
                    item[1].introduces_major_ddi,
                    item[1].introduces_atc_duplicate,
                    # Prefer non-NSAID Acetaminophen over COX-2 NSAIDs when Warfarin is co-prescribed
                    0
                    if (has_warfarin and item[1].candidate_drug.lower() == "acetaminophen")
                    else 1,
                    item[1].therapeutic_priority_rank,
                    -round(item[1].delta_max_risk, 2),
                    round(item[1].new_regimen_max_risk, 4),
                    item[1].candidate_drug.lower(),
                )
            )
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
    """Render frameless side-by-side RDKit 2D molecules with SHAP/GATv2 switcher."""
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


def _render_screening_view(
    engine: IMEPInferenceEngine,
    available_drugs: list[str],
    model_mode: str,
) -> None:
    """View 1: Centered prescription screening, live swap confirmation, verdict, and XAI."""
    selected_drugs = st.multiselect(
        "Medications",
        options=available_drugs,
        key="selected_drugs",
        max_selections=5,
        format_func=_format_drug_option,
        on_change=_on_regimen_change,
        label_visibility="collapsed",
        placeholder="Select 2 to 5 medications...",
    )

    st.pills(
        "Scenarios",
        options=list(SCENARIO_CHIPS.keys()),
        selection_mode="single",
        key="active_scenario",
        on_change=_on_scenario_change,
        label_visibility="collapsed",
    )

    if len(selected_drugs) < 2:
        st.info(
            "Select at least two medications above or click a scenario to run a safety check.",
            icon=":material/medication:",
        )
        return

    # Live Swap Confirmation Banner
    last_swap = st.session_state.get("last_swap")
    if isinstance(last_swap, dict):
        with st.container(border=True):
            st.success(
                f"Swapped {last_swap['from']} → {last_swap['to']} · "
                f"Risk dropped {last_swap['before_risk']:.2f} → {last_swap['after_risk']:.2f}",
                icon=":material/check_circle:",
            )
            if last_swap.get("note"):
                st.caption(str(last_swap["note"]))
            st.button(
                "Undo swap",
                icon=":material/undo:",
                key="undo_swap_btn",
                on_click=_on_undo_swap,
            )

    try:
        result = engine.screen_regimen(
            selected_drugs,
            model_mode=model_mode,
            compute_recommendations=True,
        )
    except ValueError as exc:
        st.error(str(exc))
        return

    _render_verdict_panel(result)

    # Adaptive 2-drug vs. 3–5 drug switcher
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


def _render_benchmarks_view() -> None:
    """View 2: Dynamic S0/S1/S2 benchmarks, calibration, ablations, PyTDC, and error analysis."""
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
                st.metric("SMILES coverage", f"{float(eda_stats.get('smiles_coverage_pct', 0.0)):.1f}%")
            with e4:
                st.metric("Murcko scaffolds", f"{int(eda_stats.get('unique_murcko_scaffolds', 0)):,}")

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
                bucket_label = "false positive" if bucket_key == "false_positives" else "false negative"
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


def _sync_scenario_pill() -> None:
    """Sync the scenario pill selection with the current medication list."""
    current_set = set(st.session_state.get("selected_drugs", []))
    matched: str | None = None
    for chip_label, preset_key in SCENARIO_CHIPS.items():
        if set(CLINICAL_PRESETS[preset_key]["drugs"]) == current_set:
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


def main() -> None:
    """Entry point for the IMEP Streamlit clinical decision-support application."""
    st.set_page_config(
        page_title="Medication check — IMEP",
        page_icon=":material/medication:",
        layout="centered",
        initial_sidebar_state="collapsed",
    )

    engine = load_engine()
    available = engine.available_drugs()

    # Initialize session state cleanly before instantiating widgets
    if "selected_drugs" not in st.session_state:
        st.session_state["selected_drugs"] = ["Warfarin", "Aspirin"]
    else:
        st.session_state["selected_drugs"] = [
            d for d in st.session_state["selected_drugs"] if d in available
        ]
    current_drug_set = {d.lower() for d in st.session_state["selected_drugs"]}
    matched_scenario = next(
        (
            label
            for label, preset_key in SCENARIO_CHIPS.items()
            if {d.lower() for d in CLINICAL_PRESETS[preset_key]["drugs"]} == current_drug_set
        ),
        None,
    )
    st.session_state["active_scenario"] = matched_scenario
    if "model_mode" not in st.session_state:
        st.session_state["model_mode"] = MODEL_MODE_HYBRID
    if "last_swap" not in st.session_state:
        st.session_state["last_swap"] = None

    qp_theme = st.query_params.get("theme", "system")
    initial_mode = "Light" if str(qp_theme).lower() == "light" else "System"
    if "ui_theme_mode" not in st.session_state:
        st.session_state["ui_theme_mode"] = initial_mode

    # Single clean top bar (zero sidebar, zero footer)
    left, right = st.columns([1.8, 3.2], vertical_alignment="center")
    with left:
        st.title("Medication check")
        st.badge("Research prototype", color="gray", icon=":material/science:")
    with right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            active_view = st.segmented_control(
                "View",
                options=["Screening", "Benchmarks"],
                default="Screening",
                required=True,
                key="active_view",
                label_visibility="collapsed",
            )
            with st.popover("", icon=":material/tune:"):
                model_mode = st.selectbox(
                    "Inference model",
                    options=list(SUPPORTED_MODEL_MODES),
                    key="model_mode",
                )
                st.divider()
                st.markdown("**Add custom SMILES**")
                if len(st.session_state["selected_drugs"]) >= 5:
                    st.warning("5 of 5 medications selected. Remove one before adding.")
                custom_name = st.text_input("Name", placeholder="e.g., NovelNSAID-01")
                custom_smiles = st.text_input(
                    "SMILES",
                    placeholder="e.g., CC(=O)Oc1ccc(F)cc1C(=O)O",
                )
                if st.button("Add", icon=":material/add:", width="stretch"):
                    try:
                        badge = engine.register_custom_smiles(custom_name, custom_smiles)
                        current = list(st.session_state["selected_drugs"])
                        if badge.drug_name in current:
                            st.toast(f"Updated {badge.drug_name}.", icon=":material/check_circle:")
                            st.rerun()
                        elif len(current) >= 5:
                            st.warning(
                                f"Registered {badge.drug_name}, but 5 of 5 drugs are already selected."
                            )
                        else:
                            current.append(badge.drug_name)
                            st.session_state["selected_drugs"] = current
                            st.session_state["active_scenario"] = None
                            st.session_state["last_swap"] = None
                            st.toast(
                                f"Added {badge.drug_name} as unseen S2 drug.",
                                icon=":material/check_circle:",
                            )
                            st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
                st.divider()
                st.caption(DISCLAIMER_TEXT)

            st.segmented_control(
                "Theme",
                options=["System", "Light"],
                required=True,
                key="ui_theme_mode",
                on_change=_on_theme_change,
                label_visibility="collapsed",
            )

    target_theme = "Light" if st.session_state["ui_theme_mode"] == "Light" else "System"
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

    if active_view == "Benchmarks":
        _render_benchmarks_view()
    else:
        _render_screening_view(engine, available, model_mode=str(model_mode))


if __name__ == "__main__":
    main()
