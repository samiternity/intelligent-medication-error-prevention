"""Clinical sanity, order-invariance, real-artifact, latency, and UI smoke tests for Ticket #8."""

from __future__ import annotations

import ast
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import SEED
from src.catalog import BUILTIN_CLINICAL_DRUGS, normalize_drug_name
from src.evaluate import PlattCalibrator
from src.features import combine_pair_features, compute_drug_features
from src.inference import (
    CLINICAL_PRESETS,
    MODEL_MODE_GATV2,
    MODEL_MODE_GIN,
    MODEL_MODE_HYBRID,
    MODEL_MODE_XGB,
    DrugRegimeBadge,
    IMEPInferenceEngine,
    PairAnalysis,
    RegimenScreeningResult,
)
from src.models_classical import XGBoostDDI
from src.models_gnn import (
    HybridEnsembleScorer,
    SiameseMolecularGNN,
    save_gnn_checkpoint,
    set_global_seed,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
STREAMLIT_APP_PATH = REPO_ROOT / "app" / "streamlit_app.py"


@pytest.fixture(scope="module")
def fallback_engine(tmp_path_factory: pytest.TempPathFactory) -> IMEPInferenceEngine:
    """Engine initialized against an empty artifacts dir to guarantee fallback-mode coverage."""
    empty_dir = tmp_path_factory.mktemp("empty_artifacts")
    return IMEPInferenceEngine(artifacts_dir=empty_dir)


@pytest.fixture(scope="module")
def active_engine() -> IMEPInferenceEngine:
    """Engine pointing at repository artifacts/ (uses trained models if present, else fallback)."""
    return IMEPInferenceEngine(artifacts_dir=ARTIFACTS_DIR)


@pytest.fixture(scope="module")
def trained_artifact_engine(tmp_path_factory: pytest.TempPathFactory) -> IMEPInferenceEngine:
    """Build a compact real-artifact directory (XGBoost + GATv2 + GIN + calibrators + parquet)."""
    set_global_seed(SEED)
    art_dir = tmp_path_factory.mktemp("trained_artifacts")
    models_dir = art_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Drug catalog parquet with explicit train/test split tags
    drug_names = sorted(BUILTIN_CLINICAL_DRUGS.keys())
    catalog_rows = []
    feats_by_name = {}
    for idx, name in enumerate(drug_names):
        meta = BUILTIN_CLINICAL_DRUGS[name]
        feat = compute_drug_features(str(meta["smiles"]))
        feats_by_name[name] = feat
        codes = sorted(set(meta["atc_codes"]))
        split = "test" if name == "Metoprolol" else "train"
        catalog_rows.append(
            {
                "drug_name": name,
                "normalized_name": normalize_drug_name(name),
                "ddinter_id": f"DD{idx:04d}",
                "smiles": feat.canonical_smiles,
                "atc_codes": "|".join(codes),
                "atc_l3": "|".join(sorted({c[:4] for c in codes if len(c) >= 4})),
                "atc_l4": "|".join(sorted({c[:5] for c in codes if len(c) >= 5})),
                "degree": 15 if split == "train" else 0,
                "split": split,
                "train_degree": 15 if split == "train" else 0,
            }
        )
    pd.DataFrame(catalog_rows).to_parquet(art_dir / "drug_catalog.parquet", index=False)

    # 2. Known DDInter reference lookup parquet
    known_df = pd.DataFrame(
        [
            {"drug_a": "Aspirin", "drug_b": "Warfarin", "severity_label": "Major", "severity_idx": 2},
            {"drug_a": "Nitroglycerin", "drug_b": "Sildenafil", "severity_label": "Major", "severity_idx": 2},
            {"drug_a": "Ibuprofen", "drug_b": "Naproxen", "severity_label": "Moderate", "severity_idx": 1},
            {"drug_a": "Acetaminophen", "drug_b": "Warfarin", "severity_label": "Minor", "severity_idx": 0},
        ]
    )
    known_df.to_parquet(art_dir / "known_ddi_lookup.parquet", index=False)

    # 3. Fit a compact real XGBoostDDI + PlattCalibrator
    pair_specs = [
        ("Warfarin", "Aspirin", 1, 2),
        ("Sildenafil", "Nitroglycerin", 1, 2),
        ("Warfarin", "Ibuprofen", 1, 2),
        ("Warfarin", "Naproxen", 1, 2),
        ("Warfarin", "Clopidogrel", 1, 2),
        ("Warfarin", "Amiodarone", 1, 2),
        ("Ibuprofen", "Naproxen", 1, 1),
        ("Aspirin", "Ibuprofen", 1, 1),
        ("Simvastatin", "Amlodipine", 1, 1),
        ("Omeprazole", "Warfarin", 1, 1),
        ("Acetaminophen", "Warfarin", 1, 0),
        ("Pantoprazole", "Warfarin", 1, 0),
        ("Pravastatin", "Warfarin", 1, 0),
        ("Rosuvastatin", "Warfarin", 1, 0),
        ("Metformin", "Acetaminophen", 0, -1),
        ("Metformin", "Lisinopril", 0, -1),
        ("Metformin", "Amlodipine", 0, -1),
        ("Metformin", "Pantoprazole", 0, -1),
        ("Hydralazine", "Acetaminophen", 0, -1),
        ("Hydroxyzine", "Acetaminophen", 0, -1),
        ("Hydroxyzine", "Metformin", 0, -1),
        ("Lisinopril", "Pantoprazole", 0, -1),
        ("Pravastatin", "Metformin", 0, -1),
        ("Rosuvastatin", "Pantoprazole", 0, -1),
    ]
    X_train = np.stack(
        [combine_pair_features(feats_by_name[a], feats_by_name[b]) for a, b, _, _ in pair_specs],
        axis=0,
    )
    y_bin = np.array([yb for _, _, yb, _ in pair_specs], dtype=np.int64)
    y_sev = np.array([ys for _, _, _, ys in pair_specs], dtype=np.int64)

    xgb_model = XGBoostDDI(n_estimators=10, max_depth=3, learning_rate=0.2, use_gpu=False, seed=SEED)
    xgb_model.fit(X_train, y_bin, y_sev)
    xgb_model.fit_calibrator(X_train, y_bin, method="platt")
    xgb_model.save(models_dir / "xgb_ddi.joblib")

    # 4. Save compact Siamese GATv2 & Siamese GIN checkpoints + calibrators + hybrid config
    gat_model = SiameseMolecularGNN(backbone="gatv2", hidden_dim=16, embed_dim=16, num_layers=2, heads=2)
    gin_model = SiameseMolecularGNN(backbone="gin", hidden_dim=16, embed_dim=16, num_layers=2)
    save_gnn_checkpoint(gat_model, models_dir / "siamese_gatv2.pt")
    save_gnn_checkpoint(gin_model, models_dir / "siamese_gin.pt")

    val_probs = np.linspace(0.1, 0.9, num=len(y_bin))
    val_labels = np.array([0] * (len(y_bin) // 2) + [1] * (len(y_bin) - len(y_bin) // 2), dtype=np.int64)
    platt = PlattCalibrator().fit(val_probs, val_labels)
    (models_dir / "gnn_calibrators.json").write_text(
        json.dumps(
            {
                "SiameseGATv2": {"platt": platt.to_dict()},
                "SiameseGIN": {"platt": platt.to_dict()},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (models_dir / "hybrid_ensemble.json").write_text(
        json.dumps(HybridEnsembleScorer(alpha=0.65).to_dict(), indent=2),
        encoding="utf-8",
    )

    return IMEPInferenceEngine(artifacts_dir=art_dir)


def test_clinical_presets_contain_four_required_prd_scenarios() -> None:
    """CLINICAL_PRESETS must expose all 4 exact PRD scenarios with expected drug lists."""
    expected = {
        "Warfarin + Aspirin (Major Bleeding DDI)": ["Warfarin", "Aspirin"],
        "Sildenafil + Nitroglycerin (Severe Hypotension DDI)": ["Sildenafil", "Nitroglycerin"],
        "Ibuprofen + Naproxen (ATC M01AE Duplicate Therapy)": ["Ibuprofen", "Naproxen"],
        "Hydralazine + Hydroxyzine (ISMP LASA Name-Confusion)": ["Hydralazine", "Hydroxyzine"],
    }
    for preset_name, expected_drugs in expected.items():
        assert preset_name in CLINICAL_PRESETS
        assert CLINICAL_PRESETS[preset_name]["drugs"] == expected_drugs


def test_warfarin_aspirin_flags_major_ddi_and_recommends_acetaminophen(
    active_engine: IMEPInferenceEngine,
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Scenario 1: Warfarin + Aspirin flags Major DDI and recommends Acetaminophen with dose note."""
    for engine in (fallback_engine, active_engine):
        result = engine.screen_regimen(["Warfarin", "Aspirin"])
        assert isinstance(result, RegimenScreeningResult)
        assert len(result.pair_analyses) == 1

        pair = result.pair_analyses[0]
        assert isinstance(pair, PairAnalysis)
        assert 0.0 <= pair.ddi_prob <= 1.0
        assert 0.0 <= pair.risk_index <= 1.0
        assert np.isclose(sum(pair.severity_probs), 1.0, atol=1e-5)

        if not engine.has_trained_models:
            assert pair.severity_label == "Major"
            assert pair.risk_index >= 0.45
        else:
            assert pair.severity_label == "Major" or pair.known_ddinter_severity == "Major"

        assert "Aspirin" in result.recommendations
        aspirin_recs = result.recommendations["Aspirin"]
        assert len(aspirin_recs) >= 1
        acetaminophen_recs = [
            rec for rec in aspirin_recs if rec.candidate_drug.lower() == "acetaminophen"
        ]
        assert acetaminophen_recs, f"Expected Acetaminophen in recommendations: {aspirin_recs}"
        note_lower = acetaminophen_recs[0].clinical_note.lower()
        assert "dose" in note_lower or "g/day" in note_lower


def test_sildenafil_nitroglycerin_flags_major_ddi(
    active_engine: IMEPInferenceEngine,
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Scenario 2: Sildenafil + Nitroglycerin flags Major severe hypotension DDI."""
    for engine in (fallback_engine, active_engine):
        result = engine.screen_regimen(["Sildenafil", "Nitroglycerin"])
        assert len(result.pair_analyses) == 1
        pair = result.pair_analyses[0]
        if not engine.has_trained_models:
            assert pair.severity_label == "Major"
            assert pair.risk_index >= 0.45
        else:
            assert pair.severity_label == "Major" or pair.known_ddinter_severity == "Major"


def test_ibuprofen_naproxen_flags_atc_duplicate_and_recommends_non_duplicating_alternative(
    active_engine: IMEPInferenceEngine,
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Scenario 3: Ibuprofen + Naproxen flags ATC M01AE duplicate therapy and recommends substitute."""
    for engine in (fallback_engine, active_engine):
        result = engine.screen_regimen(["Ibuprofen", "Naproxen"])
        dup_codes = {alert.shared_code for alert in result.guardrails.atc_duplicates}
        assert "M01AE" in dup_codes

        assert "Ibuprofen" in result.recommendations or "Naproxen" in result.recommendations
        target = "Ibuprofen" if "Ibuprofen" in result.recommendations else "Naproxen"
        recs = result.recommendations[target]
        assert len(recs) >= 1
        assert any(not rec.introduces_atc_duplicate for rec in recs)


def test_hydralazine_hydroxyzine_flags_ismp_lasa_warning(
    active_engine: IMEPInferenceEngine,
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Scenario 4: Hydralazine + Hydroxyzine triggers ISMP LASA Name-Confusion warning."""
    for engine in (fallback_engine, active_engine):
        result = engine.screen_regimen(["Hydralazine", "Hydroxyzine"])
        assert len(result.guardrails.lasa_alerts) >= 1
        pair_sets = {
            frozenset((alert.drug_a.lower(), alert.drug_b.lower()))
            for alert in result.guardrails.lasa_alerts
        }
        assert frozenset(("hydralazine", "hydroxyzine")) in pair_sets
        matching = [
            alert
            for alert in result.guardrails.lasa_alerts
            if {alert.drug_a.lower(), alert.drug_b.lower()} == {"hydralazine", "hydroxyzine"}
        ]
        assert matching[0].ismp_listed is True


@pytest.mark.parametrize(
    "model_mode",
    [MODEL_MODE_HYBRID, MODEL_MODE_XGB, MODEL_MODE_GATV2, MODEL_MODE_GIN],
)
def test_strict_order_invariance_across_modes(
    active_engine: IMEPInferenceEngine,
    trained_artifact_engine: IMEPInferenceEngine,
    model_mode: str,
) -> None:
    """f(A, B) == f(B, A) within 1e-6 across both fallback and trained-model engines."""
    for engine in (active_engine, trained_artifact_engine):
        pair_ab = engine.score_pair("Warfarin", "Aspirin", model_mode=model_mode)
        pair_ba = engine.score_pair("Aspirin", "Warfarin", model_mode=model_mode)

        assert np.isclose(pair_ab.ddi_prob, pair_ba.ddi_prob, atol=1e-6)
        assert np.isclose(pair_ab.risk_index, pair_ba.risk_index, atol=1e-6)
        assert np.allclose(pair_ab.severity_probs, pair_ba.severity_probs, atol=1e-6)
        assert pair_ab.severity_label == pair_ba.severity_label
        assert pair_ab.regime_badge == pair_ba.regime_badge

        reg_ab = engine.screen_regimen(["Warfarin", "Aspirin"], model_mode=model_mode)
        reg_ba = engine.screen_regimen(["Aspirin", "Warfarin"], model_mode=model_mode)

        assert len(reg_ab.pair_analyses) == len(reg_ba.pair_analyses) == 1
        assert np.isclose(
            reg_ab.pair_analyses[0].ddi_prob,
            reg_ba.pair_analyses[0].ddi_prob,
            atol=1e-6,
        )
        assert np.isclose(
            reg_ab.pair_analyses[0].risk_index,
            reg_ba.pair_analyses[0].risk_index,
            atol=1e-6,
        )
        assert np.allclose(
            reg_ab.pair_analyses[0].severity_probs,
            reg_ba.pair_analyses[0].severity_probs,
            atol=1e-6,
        )
        assert reg_ab.guardrails == reg_ba.guardrails
        assert set(reg_ab.recommendations.keys()) == set(reg_ba.recommendations.keys())


def test_custom_smiles_receives_cold_start_regime_badges(
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Custom SMILES drugs must receive S1 (Half-Cold) with train drug and S2 (Full-Cold) together."""
    badge_1 = fallback_engine.register_custom_smiles(
        "NovelCompoundAlpha", "CC(=O)Oc1ccc(F)cc1C(=O)O"
    )
    badge_2 = fallback_engine.register_custom_smiles(
        "NovelCompoundBeta", "CN1CCC(CC1)c2ccccc2"
    )
    assert isinstance(badge_1, DrugRegimeBadge)
    assert badge_1.split == "unseen"
    assert badge_1.train_degree == 0
    assert badge_2.split == "unseen"

    with pytest.raises(ValueError, match="Invalid SMILES"):
        fallback_engine.register_custom_smiles("BrokenDrug", "NOT_A_VALID_SMILES!!!")

    pair_s1 = fallback_engine.score_pair("Warfarin", "NovelCompoundAlpha")
    assert pair_s1.regime_badge == "S1 (Half-Cold)"

    pair_s2 = fallback_engine.score_pair("NovelCompoundAlpha", "NovelCompoundBeta")
    assert pair_s2.regime_badge == "S2 (Full-Cold / Novel)"


def test_trained_artifact_engine_loads_models_and_generates_shap_and_gatv2_xai(
    trained_artifact_engine: IMEPInferenceEngine,
) -> None:
    """Trained artifact engine exercises real XGBoost, GATv2, GIN, Hybrid, TreeSHAP, and GATv2 XAI."""
    assert trained_artifact_engine.has_trained_models is True
    assert all(trained_artifact_engine.loaded_models.values())
    assert np.isclose(trained_artifact_engine.hybrid_alpha, 0.65, atol=1e-6)

    # S0 vs S1 regime badges from drug_catalog.parquet
    pair_s0 = trained_artifact_engine.score_pair("Warfarin", "Aspirin")
    assert pair_s0.regime_badge == "S0 (In-Distribution)"
    assert pair_s0.known_ddinter_severity == "Major"

    pair_s1 = trained_artifact_engine.score_pair("Warfarin", "Metoprolol")
    assert pair_s1.regime_badge == "S1 (Half-Cold)"

    # TreeSHAP explainability + symmetry
    exp_shap_ab = trained_artifact_engine.explain_pair("Warfarin", "Aspirin", method="shap")
    exp_shap_ba = trained_artifact_engine.explain_pair("Aspirin", "Warfarin", method="shap")
    assert exp_shap_ab.method == "TreeSHAP"
    assert "<svg" in exp_shap_ab.drug_a.svg
    assert "<svg" in exp_shap_ab.drug_b.svg
    assert exp_shap_ab.drug_a.atom_weights == exp_shap_ba.drug_b.atom_weights

    # GATv2 node-attention explainability
    exp_gat = trained_artifact_engine.explain_pair("Warfarin", "Aspirin", method="gatv2")
    assert exp_gat.method == "GATv2-Attention"
    assert "<svg" in exp_gat.drug_a.svg
    assert "<svg" in exp_gat.drug_b.svg
    assert all(0.0 <= w <= 1.0 for w in exp_gat.drug_a.atom_weights.values())


def test_simulate_swap_and_regimen_validation(fallback_engine: IMEPInferenceEngine) -> None:
    """simulate_swap compares before/after regimens; invalid regimen sizes raise ValueError."""
    with pytest.raises(ValueError):
        fallback_engine.screen_regimen(["Warfarin"])
    with pytest.raises(ValueError):
        fallback_engine.screen_regimen(
            ["Warfarin", "Aspirin", "Ibuprofen", "Naproxen", "Simvastatin", "Omeprazole"]
        )

    before, after = fallback_engine.simulate_swap(
        ["Warfarin", "Aspirin"],
        original_drug="Aspirin",
        replacement_drug="Acetaminophen",
    )
    assert before.pair_analyses[0].risk_index > after.pair_analyses[0].risk_index


def test_five_drug_cpu_latency_budget_including_alternatives_and_svg(
    active_engine: IMEPInferenceEngine,
    trained_artifact_engine: IMEPInferenceEngine,
) -> None:
    """5 drugs (10 pairs) + ATC substitute search + RDKit SVG rendering completes in < 2.0s on CPU."""
    five_drugs = ["Warfarin", "Aspirin", "Ibuprofen", "Simvastatin", "Omeprazole"]

    for engine in (active_engine, trained_artifact_engine):
        # Warm up one call so one-time explainer initialization reflects interactive inference
        _ = engine.screen_regimen(five_drugs[:2], compute_recommendations=False)

        t0 = time.perf_counter()
        result = engine.screen_regimen(five_drugs, compute_recommendations=True)
        top_pair = max(result.pair_analyses, key=lambda p: p.risk_index)
        explanation = engine.explain_pair(top_pair.drug_a, top_pair.drug_b, method="auto")
        elapsed_s = time.perf_counter() - t0

        assert len(result.pair_analyses) == 10
        assert "<svg" in explanation.drug_a.svg
        assert "<svg" in explanation.drug_b.svg
        assert elapsed_s < 2.0, f"5-drug screening + alternatives + SVG took {elapsed_s:.3f}s (>= 2.0s)"


def test_brand_alias_resolution_in_inference_engine(
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Brand aliases (Advil, Coumadin, Tylenol) resolve to canonical generic catalog entries."""
    assert fallback_engine.get_drug_badge("Advil").drug_name == "Ibuprofen"
    assert fallback_engine.get_drug_badge("Coumadin").drug_name == "Warfarin"
    assert fallback_engine.get_drug_badge("Tylenol").drug_name == "Acetaminophen"

    pair_brand = fallback_engine.score_pair("Coumadin", "Advil")
    pair_generic = fallback_engine.score_pair("Warfarin", "Ibuprofen")
    assert pair_brand.drug_a == pair_generic.drug_a
    assert pair_brand.drug_b == pair_generic.drug_b
    assert np.isclose(pair_brand.risk_index, pair_generic.risk_index, atol=1e-6)


def test_ood_confidence_tier_and_min_train_tanimoto_warm_vs_cold(
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Warm (S0) pairs get min_train_tanimoto=1.0; S1/S2 custom SMILES compute OOD similarity & tier."""
    warm_known = fallback_engine.score_pair("Warfarin", "Aspirin")
    assert warm_known.min_train_tanimoto == 1.0
    assert warm_known.confidence_tier == "Known DDInter"

    warm_unlisted = fallback_engine.score_pair("Metformin", "Lisinopril")
    assert warm_unlisted.min_train_tanimoto == 1.0
    assert warm_unlisted.confidence_tier == "Warm (S0)"

    fallback_engine.register_custom_smiles("OODCompoundOne", "CC(=O)Oc1ccc(F)cc1C(=O)O")
    fallback_engine.register_custom_smiles("OODCompoundTwo", "CN1CCC(CC1)c2ccccc2")

    s1_pair = fallback_engine.score_pair("Warfarin", "OODCompoundOne")
    assert 0.0 <= s1_pair.min_train_tanimoto <= 1.0
    assert s1_pair.confidence_tier == "Half-Cold (S1)"

    s2_pair = fallback_engine.score_pair("OODCompoundOne", "OODCompoundTwo")
    assert 0.0 <= s2_pair.min_train_tanimoto <= 1.0
    assert s2_pair.confidence_tier == "Cold (S2) — verify manually"


def test_triple_whammy_stacking_alert_surfaces_in_screen_regimen(
    fallback_engine: IMEPInferenceEngine,
) -> None:
    """Ibuprofen + Lisinopril + Furosemide triggers the Triple Whammy stacking alert."""
    result = fallback_engine.screen_regimen(
        ["Ibuprofen", "Lisinopril", "Furosemide"],
        compute_recommendations=False,
    )
    rule_ids = {alert.rule_id for alert in result.guardrails.stacking_alerts}
    assert "triple_whammy" in rule_ids
    tw = next(a for a in result.guardrails.stacking_alerts if a.rule_id == "triple_whammy")
    assert tw.severity == "High"
    assert {"Ibuprofen", "Lisinopril", "Furosemide"} <= set(tw.drugs)


def test_streamlit_app_parses_cleanly() -> None:
    """app/streamlit_app.py must exist and parse cleanly as valid Python syntax."""
    assert STREAMLIT_APP_PATH.exists(), f"Missing {STREAMLIT_APP_PATH}"
    source = STREAMLIT_APP_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(STREAMLIT_APP_PATH))
    assert tree is not None
    assert "Academic Research Prototype Only" in source
