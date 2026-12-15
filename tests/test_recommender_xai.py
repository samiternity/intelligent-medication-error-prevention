"""Tests for ATC safer-alternative recommender and RDKit substructure explainability."""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

import numpy as np
import pytest
import xgboost as xgb
from rdkit import Chem

from src.explainability import (
    PairExplanation,
    SubstructureAttribution,
    explain_pair_gnn_attention,
    explain_pair_shap,
    map_feature_attributions_to_atoms,
    render_highlighted_svg,
    render_pair_explanation_svgs,
)
from src.features import combine_pair_features, compute_drug_features, featurize_pairs_batch
from src.guardrails import check_atc_duplicates
from src.recommender import (
    ANALGESIC_FALLBACK_BRIDGE,
    AlternativeRecommendation,
    PairRiskPrediction,
    find_atc_candidates,
    recommend_safer_alternatives,
)

# Canonical SMILES for clinically grounded test drugs
WARFARIN_SMILES = "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O"
ASPIRIN_SMILES = "CC(=O)Oc1ccccc1C(=O)O"
ACETAMINOPHEN_SMILES = "CC(=O)Nc1ccc(O)cc1"
IBUPROFEN_SMILES = "CC(C)Cc1ccc(C(C)C(=O)O)cc1"
NAPROXEN_SMILES = "COc1ccc2cc(C(C)C(=O)O)ccc2c1"
METOPROLOL_SMILES = "COCCc1ccc(OCC(O)CNC(C)C)cc1"
CLOPIDOGREL_SMILES = "COC(=O)C(c1ccccc1Cl)N1CCc2sccc2C1"
CELECOXIB_SMILES = "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1"


def _make_pred(
    drug_a: str,
    drug_b: str,
    risk_index: float,
    severity_label: str = "Moderate",
    ddi_prob: float | None = None,
) -> PairRiskPrediction:
    """Create a symmetric PairRiskPrediction fixture for recommender tests."""
    prob = risk_index if ddi_prob is None else ddi_prob
    if severity_label == "Major":
        sev_probs = (0.05, 0.15, 0.80)
    elif severity_label == "Moderate":
        sev_probs = (0.15, 0.70, 0.15)
    else:
        sev_probs = (0.80, 0.15, 0.05)
    return PairRiskPrediction(
        drug_a=drug_a,
        drug_b=drug_b,
        ddi_prob=prob,
        severity_probs=sev_probs,
        severity_label=severity_label,
        risk_index=risk_index,
    )


def _table_scorer(
    risk_table: dict[frozenset[str], tuple[float, str]],
    default: tuple[float, str] = (0.10, "Minor"),
    call_log: list[tuple[str, str]] | None = None,
):
    """Build a symmetric lookup PairScorer that optionally logs scored pairs."""

    def _score(drug_a: str, drug_b: str) -> PairRiskPrediction:
        if call_log is not None:
            call_log.append((drug_a, drug_b))
        risk, label = risk_table.get(frozenset((drug_a, drug_b)), default)
        return _make_pred(drug_a, drug_b, risk_index=risk, severity_label=label)

    return _score


class TestRecommender:
    """Behavioral tests for ATC candidate discovery and full-regimen re-scoring."""

    def test_full_regimen_rescoring_penalizes_third_drug_major_ddi(self) -> None:
        """A candidate safe against Drug A but introducing Major DDI with Drug C ranks below
        a candidate safe against both Drug A and Drug C."""
        catalog_atc = {
            "DrugA": ["C07AB02"],
            "DrugB": ["C10AA01"],
            "DrugC": ["J01FA09"],
            "CandUnsafeWithC": ["C10AA05"],
            "CandSafeAll": ["C10AA07"],
        }
        risk_table = {
            frozenset(("DrugA", "DrugB")): (0.90, "Major"),
            frozenset(("DrugA", "DrugC")): (0.10, "Minor"),
            frozenset(("DrugB", "DrugC")): (0.20, "Minor"),
            # CandUnsafeWithC looks great against DrugA, but creates Major DDI with DrugC
            frozenset(("DrugA", "CandUnsafeWithC")): (0.05, "Minor"),
            frozenset(("DrugC", "CandUnsafeWithC")): (0.85, "Major"),
            # CandSafeAll is moderately safe with both DrugA and DrugC
            frozenset(("DrugA", "CandSafeAll")): (0.20, "Minor"),
            frozenset(("DrugC", "CandSafeAll")): (0.15, "Minor"),
        }
        scored_pairs: list[tuple[str, str]] = []
        scorer = _table_scorer(risk_table, call_log=scored_pairs)

        recs = recommend_safer_alternatives(
            regimen=["DrugA", "DrugB", "DrugC"],
            target_drug="DrugB",
            pair_scorer=scorer,
            catalog_atc=catalog_atc,
            top_k=5,
        )

        assert len(recs) == 2
        assert all(isinstance(rec, AlternativeRecommendation) for rec in recs)
        assert recs[0].candidate_drug == "CandSafeAll"
        assert recs[1].candidate_drug == "CandUnsafeWithC"

        # Verify full-regimen metrics and Major DDI flag
        assert recs[0].introduces_major_ddi is False
        assert recs[0].new_regimen_max_risk == pytest.approx(0.20, abs=1e-6)
        assert recs[0].delta_max_risk == pytest.approx(0.70, abs=1e-6)

        assert recs[1].introduces_major_ddi is True
        assert recs[1].new_regimen_max_risk == pytest.approx(0.85, abs=1e-6)

        # Verify DrugC was actually re-scored against both candidates
        scored_sets = {frozenset(pair) for pair in scored_pairs}
        assert frozenset(("DrugC", "CandUnsafeWithC")) in scored_sets
        assert frozenset(("DrugC", "CandSafeAll")) in scored_sets

    def test_warfarin_aspirin_recommends_acetaminophen_with_dose_note(self) -> None:
        """Swapping Aspirin out of Warfarin + Aspirin recommends Acetaminophen via
        the analgesic fallback bridge with positive delta_max_risk and dose guidance."""
        assert "N02BA" in ANALGESIC_FALLBACK_BRIDGE
        assert "B01AC06" in ANALGESIC_FALLBACK_BRIDGE

        catalog_atc = {
            "Warfarin": ["B01AA03"],
            "Aspirin": ["B01AC06", "N02BA01"],
            "Acetaminophen": ["N02BE01"],
            "Clopidogrel": ["B01AC04"],
            "Prasugrel": ["B01AC22"],
            "Ticagrelor": ["B01AC24"],
            "Celecoxib": ["M01AH01"],
            "Meloxicam": ["M01AC06"],
        }
        risk_table = {
            frozenset(("Warfarin", "Aspirin")): (0.92, "Major"),
            frozenset(("Warfarin", "Clopidogrel")): (0.86, "Major"),
            frozenset(("Warfarin", "Prasugrel")): (0.88, "Major"),
            frozenset(("Warfarin", "Ticagrelor")): (0.84, "Major"),
            frozenset(("Warfarin", "Meloxicam")): (0.72, "Major"),
            frozenset(("Warfarin", "Celecoxib")): (0.45, "Moderate"),
            frozenset(("Warfarin", "Acetaminophen")): (0.14, "Minor"),
        }
        scorer = _table_scorer(risk_table)

        recs = recommend_safer_alternatives(
            regimen=["Warfarin", "Aspirin"],
            target_drug="Aspirin",
            pair_scorer=scorer,
            catalog_atc=catalog_atc,
            top_k=3,
        )

        assert len(recs) >= 1
        top = recs[0]
        assert top.original_drug == "Aspirin"
        assert top.candidate_drug == "Acetaminophen"
        assert top.match_level == "Therapeutic-Bridge"
        assert top.delta_max_risk == pytest.approx(0.92 - 0.14, abs=1e-6)
        assert top.delta_max_risk > 0.0
        assert top.introduces_major_ddi is False
        assert top.introduces_atc_duplicate is False
        assert "2–3 g/day" in top.clinical_note
        assert "warfarin" in top.clinical_note.lower()

        # Small catalog where L3 (N02B) also matches still preserves the warfarin dose-limit note
        small_catalog = {
            "Warfarin": ["B01AA03"],
            "Aspirin": ["N02BA01"],
            "Acetaminophen": ["N02BE01"],
        }
        small_recs = recommend_safer_alternatives(
            regimen=["Warfarin", "Aspirin"],
            target_drug="Aspirin",
            pair_scorer=scorer,
            catalog_atc=small_catalog,
            top_k=3,
        )
        assert len(small_recs) == 1
        assert small_recs[0].candidate_drug == "Acetaminophen"
        assert "2–3 g/day" in small_recs[0].clinical_note

    def test_ibuprofen_naproxen_flags_duplicate_and_recommends_non_duplicating_swap(self) -> None:
        """Ibuprofen + Naproxen triggers an ATC duplicate alert; swapping Ibuprofen prioritizes
        a non-duplicating analgesic over NSAIDs that keep duplicating Naproxen's ATC class."""
        catalog_atc = {
            "Ibuprofen": ["M01AE01"],
            "Naproxen": ["M01AE02"],
            "Ketoprofen": ["M01AE03"],
            "Meloxicam": ["M01AC06"],
            "Celecoxib": ["M01AH01"],
            "Acetaminophen": ["N02BE01"],
        }
        # Confirm baseline ATC duplicate detection via guardrails
        baseline_dups = check_atc_duplicates(["Ibuprofen", "Naproxen"], catalog_atc)
        assert len(baseline_dups) == 1
        assert baseline_dups[0].shared_code == "M01AE"

        risk_table = {
            frozenset(("Ibuprofen", "Naproxen")): (0.78, "Major"),
            # Even if Ketoprofen/Celecoxib/Meloxicam had low DDI risk, they duplicate M01A/M01AE
            frozenset(("Ketoprofen", "Naproxen")): (0.20, "Minor"),
            frozenset(("Meloxicam", "Naproxen")): (0.18, "Minor"),
            frozenset(("Celecoxib", "Naproxen")): (0.15, "Minor"),
            frozenset(("Acetaminophen", "Naproxen")): (0.22, "Minor"),
        }
        scorer = _table_scorer(risk_table)

        recs = recommend_safer_alternatives(
            regimen=["Ibuprofen", "Naproxen"],
            target_drug="Ibuprofen",
            pair_scorer=scorer,
            catalog_atc=catalog_atc,
            top_k=5,
        )

        assert len(recs) >= 2
        # Non-duplicating Acetaminophen must outrank all duplicating NSAIDs
        assert recs[0].candidate_drug == "Acetaminophen"
        assert recs[0].introduces_atc_duplicate is False

        by_name = {rec.candidate_drug: rec for rec in recs}
        assert by_name["Ketoprofen"].introduces_atc_duplicate is True
        assert by_name["Meloxicam"].introduces_atc_duplicate is True
        assert by_name["Celecoxib"].introduces_atc_duplicate is True

    def test_find_atc_candidates_l4_l3_fallback_and_exclusions(self) -> None:
        """find_atc_candidates uses L4 first, falls back to L3 when < 3 L4 matches exist,
        and excludes target and regimen drugs."""
        catalog_atc = {
            "Simvastatin": ["C10AA01"],
            "Atorvastatin": ["C10AA05"],
            "Rosuvastatin": ["C10AA07"],
            "Fenofibrate": ["C10AB05"],
            "Ezetimibe": ["C10AX09"],
            "Metoprolol": ["C07AB02"],
        }
        candidates = find_atc_candidates(
            target_drug="Simvastatin",
            catalog_atc=catalog_atc,
            exclude_drugs={"Simvastatin", "Atorvastatin"},
        )
        names = [c[0] for c in candidates]
        levels = {c[0]: c[2] for c in candidates}

        assert "Simvastatin" not in names
        assert "Atorvastatin" not in names
        assert "Metoprolol" not in names
        # Only 1 L4 candidate left (Rosuvastatin < 3), so L3 fallback adds C10A drugs
        assert levels["Rosuvastatin"] == "ATC-L4"
        assert levels["Fenofibrate"] == "ATC-L3"
        assert levels["Ezetimibe"] == "ATC-L3"

    def test_recommend_order_invariance_and_invalid_target(self) -> None:
        """Recommendations are strictly invariant to regimen drug ordering and reject missing targets."""
        catalog_atc = {
            "Warfarin": ["B01AA03"],
            "Aspirin": ["B01AC06", "N02BA01"],
            "Metoprolol": ["C07AB02"],
            "Acetaminophen": ["N02BE01"],
            "Celecoxib": ["M01AH01"],
        }
        risk_table = {
            frozenset(("Warfarin", "Aspirin")): (0.90, "Major"),
            frozenset(("Warfarin", "Metoprolol")): (0.15, "Minor"),
            frozenset(("Aspirin", "Metoprolol")): (0.20, "Minor"),
            frozenset(("Warfarin", "Acetaminophen")): (0.12, "Minor"),
            frozenset(("Metoprolol", "Acetaminophen")): (0.08, "Minor"),
            frozenset(("Warfarin", "Celecoxib")): (0.42, "Moderate"),
            frozenset(("Metoprolol", "Celecoxib")): (0.18, "Minor"),
        }
        scorer = _table_scorer(risk_table)

        recs_1 = recommend_safer_alternatives(
            regimen=["Warfarin", "Aspirin", "Metoprolol"],
            target_drug="Aspirin",
            pair_scorer=scorer,
            catalog_atc=catalog_atc,
            top_k=3,
        )
        recs_2 = recommend_safer_alternatives(
            regimen=["Metoprolol", "Aspirin", "Warfarin"],
            target_drug="Aspirin",
            pair_scorer=scorer,
            catalog_atc=catalog_atc,
            top_k=3,
        )
        assert recs_1 == recs_2

        with pytest.raises(ValueError, match="not in regimen"):
            recommend_safer_alternatives(
                regimen=["Warfarin", "Metoprolol"],
                target_drug="Aspirin",
                pair_scorer=scorer,
                catalog_atc=catalog_atc,
            )


class TestExplainability:
    """Behavioral tests for Morgan bit-to-atom attribution, TreeSHAP, GATv2 attention, and SVGs."""

    def test_map_feature_attributions_order_invariance_and_radius_expansion(self) -> None:
        """Swapping (feat_a, feat_b) swaps atom weight dicts and top bits identically."""
        feat_a = compute_drug_features(WARFARIN_SMILES)
        feat_b = compute_drug_features(ASPIRIN_SMILES)

        # Build a non-trivial attribution vector hitting sum, abs_diff, prod, and descriptor blocks
        pair_vec = combine_pair_features(feat_a, feat_b)
        rng = np.random.default_rng(42)
        attributions = rng.normal(loc=0.05, scale=0.25, size=pair_vec.shape).astype(np.float32)

        atoms_a, atoms_b, bits_a, bits_b = map_feature_attributions_to_atoms(
            attributions, feat_a, feat_b, top_k_bits=15
        )
        atoms_b_swapped, atoms_a_swapped, bits_b_swapped, bits_a_swapped = (
            map_feature_attributions_to_atoms(attributions, feat_b, feat_a, top_k_bits=15)
        )

        assert len(atoms_a) > 0
        assert len(atoms_b) > 0
        assert len(bits_a) > 0
        assert len(bits_b) > 0

        assert set(atoms_a.keys()) == set(atoms_a_swapped.keys())
        assert set(atoms_b.keys()) == set(atoms_b_swapped.keys())
        for atom_idx, weight in atoms_a.items():
            assert weight > 0.0
            assert weight == pytest.approx(atoms_a_swapped[atom_idx], abs=1e-6)
        for atom_idx, weight in atoms_b.items():
            assert weight > 0.0
            assert weight == pytest.approx(atoms_b_swapped[atom_idx], abs=1e-6)

        assert [b for b, _ in bits_a] == [b for b, _ in bits_a_swapped]
        assert [b for b, _ in bits_b] == [b for b, _ in bits_b_swapped]
        for (_, w1), (_, w2) in zip(bits_a, bits_a_swapped, strict=True):
            assert w1 == pytest.approx(w2, abs=1e-6)

        # Validate atom indices fall within RDKit molecule bounds
        mol_a = Chem.MolFromSmiles(feat_a.canonical_smiles)
        mol_b = Chem.MolFromSmiles(feat_b.canonical_smiles)
        assert mol_a is not None and mol_b is not None
        assert all(0 <= idx < mol_a.GetNumAtoms() for idx in atoms_a)
        assert all(0 <= idx < mol_b.GetNumAtoms() for idx in atoms_b)

    def test_render_highlighted_svg_valid_xml_fast_and_edge_cases(self) -> None:
        """render_highlighted_svg returns valid SVG XML under 200ms and handles edge cases."""
        start = time.perf_counter()
        svg = render_highlighted_svg(
            ASPIRIN_SMILES,
            atom_weights={0: 0.9, 1: 0.6, 2: 0.4, 3: 0.8},
            width=420,
            height=280,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        assert "<svg" in svg
        assert "<path" in svg
        assert "</svg>" in svg
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert elapsed_ms < 200.0

        # Empty atom weights still yields valid unhighlighted SVG
        empty_svg = render_highlighted_svg(ASPIRIN_SMILES, atom_weights={})
        assert "<svg" in empty_svg and "</svg>" in empty_svg
        ET.fromstring(empty_svg)

        # Invalid SMILES raises ValueError
        with pytest.raises(ValueError, match="Invalid SMILES"):
            render_highlighted_svg("not_a_valid_smiles", atom_weights={0: 1.0})

    def test_explain_pair_shap_end_to_end_and_order_invariance(self) -> None:
        """explain_pair_shap computes TreeSHAP attributions and SVGs with strict order invariance."""
        pairs = [
            (WARFARIN_SMILES, ASPIRIN_SMILES),
            (WARFARIN_SMILES, IBUPROFEN_SMILES),
            (WARFARIN_SMILES, NAPROXEN_SMILES),
            (WARFARIN_SMILES, CLOPIDOGREL_SMILES),
            (IBUPROFEN_SMILES, NAPROXEN_SMILES),
            (ASPIRIN_SMILES, CLOPIDOGREL_SMILES),
            (WARFARIN_SMILES, ACETAMINOPHEN_SMILES),
            (METOPROLOL_SMILES, ACETAMINOPHEN_SMILES),
            (METOPROLOL_SMILES, CELECOXIB_SMILES),
            (ACETAMINOPHEN_SMILES, NAPROXEN_SMILES),
            (ACETAMINOPHEN_SMILES, IBUPROFEN_SMILES),
            (METOPROLOL_SMILES, WARFARIN_SMILES),
        ]
        y = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.int32)
        X = featurize_pairs_batch(pairs)

        model = xgb.XGBClassifier(
            n_estimators=12,
            max_depth=3,
            learning_rate=0.2,
            random_state=42,
            n_jobs=1,
            eval_metric="logloss",
        )
        model.fit(X, y)

        exp_ab = explain_pair_shap(
            xgb_model=model,
            drug_a_name="Warfarin",
            smiles_a=WARFARIN_SMILES,
            drug_b_name="Aspirin",
            smiles_b=ASPIRIN_SMILES,
        )
        exp_ba = explain_pair_shap(
            xgb_model=model,
            drug_a_name="Aspirin",
            smiles_a=ASPIRIN_SMILES,
            drug_b_name="Warfarin",
            smiles_b=WARFARIN_SMILES,
        )

        assert isinstance(exp_ab, PairExplanation)
        assert isinstance(exp_ab.drug_a, SubstructureAttribution)
        assert exp_ab.method == "TreeSHAP"
        assert "<svg" in exp_ab.drug_a.svg and "</svg>" in exp_ab.drug_a.svg
        assert "<svg" in exp_ab.drug_b.svg and "</svg>" in exp_ab.drug_b.svg
        ET.fromstring(exp_ab.drug_a.svg)
        ET.fromstring(exp_ab.drug_b.svg)

        # Strict order invariance across swapped drugs
        assert exp_ab.drug_a.canonical_smiles == exp_ba.drug_b.canonical_smiles
        assert exp_ab.drug_b.canonical_smiles == exp_ba.drug_a.canonical_smiles
        assert exp_ab.drug_a.atom_weights.keys() == exp_ba.drug_b.atom_weights.keys()
        assert exp_ab.drug_b.atom_weights.keys() == exp_ba.drug_a.atom_weights.keys()
        for idx, weight in exp_ab.drug_a.atom_weights.items():
            assert weight == pytest.approx(exp_ba.drug_b.atom_weights[idx], abs=1e-6)
        for idx, weight in exp_ab.drug_b.atom_weights.items():
            assert weight == pytest.approx(exp_ba.drug_a.atom_weights[idx], abs=1e-6)

        # Convenience wrapper dispatches SHAP cleanly and supports 3-class severity XGBClassifier
        via_wrapper_shap = render_pair_explanation_svgs(
            drug_a_name="Warfarin",
            smiles_a=WARFARIN_SMILES,
            drug_b_name="Aspirin",
            smiles_b=ASPIRIN_SMILES,
            xgb_model=model,
        )
        assert via_wrapper_shap.method == "TreeSHAP"

        y_sev = np.array([2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int32)
        sev_model = xgb.XGBClassifier(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.2,
            random_state=42,
            n_jobs=1,
            eval_metric="mlogloss",
        ).fit(X, y_sev)
        sev_exp = explain_pair_shap(
            xgb_model=sev_model,
            drug_a_name="Warfarin",
            smiles_a=WARFARIN_SMILES,
            drug_b_name="Aspirin",
            smiles_b=ASPIRIN_SMILES,
        )
        assert sev_exp.method == "TreeSHAP"
        assert "<svg" in sev_exp.drug_a.svg and "</svg>" in sev_exp.drug_a.svg
        assert "<svg" in sev_exp.drug_b.svg and "</svg>" in sev_exp.drug_b.svg

    def test_explain_pair_gnn_attention_and_wrapper_dispatch(self) -> None:
        """explain_pair_gnn_attention normalizes attention scores to [0, 1] and renders valid SVGs;
        render_pair_explanation_svgs dispatches attention, SHAP, and fallback cleanly."""
        mol_a = Chem.MolFromSmiles(WARFARIN_SMILES)
        mol_b = Chem.MolFromSmiles(ASPIRIN_SMILES)
        assert mol_a is not None and mol_b is not None

        rng = np.random.default_rng(42)
        scores_a = rng.uniform(0.5, 5.0, size=mol_a.GetNumAtoms()).astype(np.float32)
        scores_b = rng.uniform(1.0, 8.0, size=mol_b.GetNumAtoms()).astype(np.float32)

        exp = explain_pair_gnn_attention(
            drug_a_name="Warfarin",
            smiles_a=WARFARIN_SMILES,
            atom_scores_a=scores_a,
            drug_b_name="Aspirin",
            smiles_b=ASPIRIN_SMILES,
            atom_scores_b=scores_b,
        )

        assert exp.method == "GATv2-Attention"
        assert len(exp.drug_a.atom_weights) == mol_a.GetNumAtoms()
        assert len(exp.drug_b.atom_weights) == mol_b.GetNumAtoms()
        assert min(exp.drug_a.atom_weights.values()) == pytest.approx(0.0, abs=1e-6)
        assert max(exp.drug_a.atom_weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert min(exp.drug_b.atom_weights.values()) == pytest.approx(0.0, abs=1e-6)
        assert max(exp.drug_b.atom_weights.values()) == pytest.approx(1.0, abs=1e-6)
        assert "<svg" in exp.drug_a.svg and "</svg>" in exp.drug_a.svg
        assert "<svg" in exp.drug_b.svg and "</svg>" in exp.drug_b.svg

        # Convenience wrapper: attention dispatch
        via_wrapper_gnn = render_pair_explanation_svgs(
            drug_a_name="Warfarin",
            smiles_a=WARFARIN_SMILES,
            drug_b_name="Aspirin",
            smiles_b=ASPIRIN_SMILES,
            atom_scores_a=scores_a,
            atom_scores_b=scores_b,
        )
        assert via_wrapper_gnn.method == "GATv2-Attention"

        # Convenience wrapper: fallback fingerprint overlap when no model/attention passed
        via_wrapper_fallback = render_pair_explanation_svgs(
            drug_a_name="Warfarin",
            smiles_a=WARFARIN_SMILES,
            drug_b_name="Aspirin",
            smiles_b=ASPIRIN_SMILES,
        )
        assert via_wrapper_fallback.method == "Fingerprint-Overlap"
        assert "<svg" in via_wrapper_fallback.drug_a.svg
        assert "<svg" in via_wrapper_fallback.drug_b.svg
        ET.fromstring(via_wrapper_fallback.drug_a.svg)
        ET.fromstring(via_wrapper_fallback.drug_b.svg)

        # Length mismatch raises ValueError
        with pytest.raises(ValueError, match="atom scores"):
            explain_pair_gnn_attention(
                drug_a_name="Warfarin",
                smiles_a=WARFARIN_SMILES,
                atom_scores_a=np.array([0.1, 0.2]),
                drug_b_name="Aspirin",
                smiles_b=ASPIRIN_SMILES,
                atom_scores_b=scores_b,
            )
