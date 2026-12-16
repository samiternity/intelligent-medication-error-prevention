"""Automated 7-case clinical stress-test regression suite for IMEP."""

from __future__ import annotations

import pytest

from src.catalog import ROUTE_ORAL, ROUTE_PARENTERAL, get_drug_route
from src.features import extract_polyvalent_cations, is_inorganic_salt_or_metal, sanitize_smiles
from src.inference import IMEPInferenceEngine


@pytest.fixture(scope="module")
def engine() -> IMEPInferenceEngine:
    """Shared IMEP inference engine backed by repository v2 artifacts."""
    return IMEPInferenceEngine()


def test_case1_clarithromycin_simvastatin_major_and_pravastatin_swap(
    engine: IMEPInferenceEngine,
) -> None:
    """Case 1: Clarithromycin + Simvastatin remains Major with safer oral statin swap."""
    res = engine.screen_regimen(["Clarithromycin", "Simvastatin"])
    pair = res.pair_analyses[0]
    assert pair.severity_label == "Major"
    assert pair.risk_index >= 0.55
    simva_recs = res.recommendations.get("Simvastatin", [])
    assert simva_recs, "Expected safer statin alternatives for Simvastatin"
    assert any(rec.candidate_drug == "Pravastatin" for rec in simva_recs)


def test_case2_triple_whammy_polypharmacy(engine: IMEPInferenceEngine) -> None:
    """Case 2: Hydrochlorothiazide + Ibuprofen + Lisinopril triggers Triple Whammy AKI."""
    res = engine.screen_regimen(["Hydrochlorothiazide", "Ibuprofen", "Lisinopril"])
    rule_ids = {alert.rule_id for alert in res.guardrails.stacking_alerts}
    assert "triple_whammy" in rule_ids
    tw = next(a for a in res.guardrails.stacking_alerts if a.rule_id == "triple_whammy")
    assert tw.severity == "High"


def test_case3_acetaminophen_amoxicillin_true_negative(engine: IMEPInferenceEngine) -> None:
    """Case 3: Acetaminophen + Amoxicillin maps to None/Low tier, never Moderate."""
    res = engine.screen_regimen(["Acetaminophen", "Amoxicillin"])
    pair = res.pair_analyses[0]
    assert pair.severity_label in ("None", "Low")
    assert pair.risk_index < 0.10
    assert pair.known_ddinter_severity is None


def test_case4_clopidogrel_omeprazole_oral_ppi_swap_and_no_cangrelor(
    engine: IMEPInferenceEngine,
) -> None:
    """Case 4: Clopidogrel + Omeprazole never recommends IV Cangrelor and prioritizes oral PPI swap."""
    assert get_drug_route("Cangrelor") == ROUTE_PARENTERAL
    assert get_drug_route("Clopidogrel") == ROUTE_ORAL
    assert get_drug_route("Omeprazole") == ROUTE_ORAL

    res = engine.screen_regimen(["Clopidogrel", "Omeprazole"])
    pair = res.pair_analyses[0]
    assert pair.severity_label == "Major"
    assert pair.risk_index >= 0.60

    all_recs = [
        (target, rec)
        for target, recs in res.recommendations.items()
        for rec in recs
    ]
    assert all_recs, "Expected oral swap recommendations for Clopidogrel + Omeprazole"
    assert all(rec.candidate_drug.lower() != "cangrelor" for _, rec in all_recs)

    # Sort using the same priority key as the UI: therapeutic_priority_rank favors PPI over antiplatelet
    all_recs.sort(
        key=lambda item: (
            item[1].introduces_major_ddi,
            item[1].introduces_atc_duplicate,
            item[1].therapeutic_priority_rank,
            -round(item[1].delta_max_risk, 2),
            round(item[1].new_regimen_max_risk, 4),
            item[1].candidate_drug.lower(),
        )
    )
    top_target, top_rec = all_recs[0]
    assert top_target == "Omeprazole"
    assert get_drug_route(top_rec.candidate_drug) == ROUTE_ORAL


def test_case5_levothyroxine_calcium_carbonate_preserves_ca2_and_score_monotonicity(
    engine: IMEPInferenceEngine,
) -> None:
    """Case 5: Calcium carbonate retains Ca2+ ion and Moderate score stays below Major score."""
    assert is_inorganic_salt_or_metal("[Ca+2].O=C([O-])[O-]")
    sanitized = sanitize_smiles("[Ca+2].O=C([O-])[O-]")
    assert sanitized is not None and "[Ca+2]" in sanitized
    assert "Ca2+" in extract_polyvalent_cations(sanitized)

    ca_badge = engine.get_drug_badge("Calcium carbonate")
    assert "[Ca+2]" in ca_badge.canonical_smiles

    ca_levo = engine.score_pair("Levothyroxine", "Calcium carbonate")
    clop_omep = engine.score_pair("Clopidogrel", "Omeprazole")
    assert ca_levo.severity_label == "Moderate"
    assert clop_omep.severity_label == "Major"
    assert clop_omep.risk_index > ca_levo.risk_index
    assert ca_levo.clinical_mechanism is not None
    assert "Ca2+" in ca_levo.clinical_mechanism


def test_case6_metformin_atorvastatin_ood_low_confidence(engine: IMEPInferenceEngine) -> None:
    """Case 6: Metformin + Atorvastatin does not trigger Moderate alert; flagged low-confidence OOD."""
    res = engine.screen_regimen(["Metformin", "Atorvastatin"])
    pair = res.pair_analyses[0]
    assert pair.severity_label != "Moderate"
    assert pair.severity_label != "Major"
    assert pair.ood_low_confidence is True
    assert "insufficient evidence" in pair.confidence_tier.lower()


def test_case7_linezolid_sertraline_serotonin_syndrome_major(engine: IMEPInferenceEngine) -> None:
    """Case 7: Linezolid + Sertraline is flagged Major with serotonin syndrome explanation."""
    res = engine.screen_regimen(["Linezolid", "Sertraline"])
    pair = res.pair_analyses[0]
    assert pair.severity_label == "Major"
    assert pair.risk_index >= 0.60
    assert pair.clinical_mechanism is not None
    assert "serotonin" in pair.clinical_mechanism.lower()
