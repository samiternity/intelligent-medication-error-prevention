"""Regression tests for v3 pro-doctor clinical audit fixes."""

from __future__ import annotations

import pytest

from src.inference import IMEPInferenceEngine


@pytest.fixture(scope="module")
def engine() -> IMEPInferenceEngine:
    return IMEPInferenceEngine()


def test_lisinopril_spironolactone_major_hyperkalemia(engine: IMEPInferenceEngine) -> None:
    res = engine.screen_regimen(["Lisinopril", "Spironolactone"])
    pair = res.pair_analyses[0]
    assert pair.severity_label == "Major"
    assert pair.risk_index >= 0.60
    assert pair.confidence_tier.startswith("Clinical Rule Override")
    assert pair.clinical_mechanism is not None
    assert "hyperkalemia" in pair.clinical_mechanism.lower()


def test_digoxin_amiodarone_major_pgp_toxicity_and_no_withdrawn_swaps(
    engine: IMEPInferenceEngine,
) -> None:
    res = engine.screen_regimen(["Digoxin", "Amiodarone"])
    pair = res.pair_analyses[0]
    assert pair.severity_label == "Major"
    assert pair.risk_index >= 0.60
    assert pair.confidence_tier.startswith("Clinical Rule Override")
    assert pair.clinical_mechanism is not None
    assert "digoxin" in pair.clinical_mechanism.lower()
    all_cands = {
        rec.candidate_drug.lower()
        for recs in res.recommendations.values()
        for rec in recs
    }
    assert all_cands.isdisjoint({"moricizine", "digitoxin", "mexiletine", "propafenone"})


def test_warfarin_fluconazole_mechanism_and_safe_swaps(engine: IMEPInferenceEngine) -> None:
    res = engine.screen_regimen(["Warfarin", "Fluconazole"])
    pair = res.pair_analyses[0]
    assert pair.severity_label == "Major"
    assert pair.clinical_mechanism is not None
    assert "cyp2c9" in pair.clinical_mechanism.lower()
    all_cands = [
        rec.candidate_drug.lower()
        for recs in res.recommendations.values()
        for rec in recs
    ]
    assert "thiabendazole" not in all_cands
    assert "aspirin" not in all_cands
    assert "acetylsalicylic acid" not in all_cands


def test_duplicate_ace_inhibitor_suppresses_third_acei_swap(engine: IMEPInferenceEngine) -> None:
    res = engine.screen_regimen(["Lisinopril", "Enalapril"])
    assert res.guardrails.atc_duplicates
    all_cands = [
        rec.candidate_drug.lower()
        for recs in res.recommendations.values()
        for rec in recs
    ]
    assert "captopril" not in all_cands


def test_brand_and_usan_aliases_resolve(engine: IMEPInferenceEngine) -> None:
    badge_biaxin = engine.get_drug_badge("Biaxin")
    assert badge_biaxin.drug_name.lower() == "clarithromycin"
    badge_lipitor = engine.get_drug_badge("Lipitor")
    assert badge_lipitor.drug_name.lower() == "atorvastatin"
