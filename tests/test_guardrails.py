"""Tests for ATC duplicate-therapy and ISMP LASA guardrails."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src.catalog import (
    BRAND_TO_GENERIC_ALIASES,
    BUILTIN_CLINICAL_DRUGS,
    GENERIC_TO_BRANDS,
    resolve_brand_alias,
)
from src.guardrails import (
    TALL_MAN_NAMES,
    ATCDuplicateAlert,
    GuardrailReport,
    LASAAlert,
    RegimenStackingAlert,
    analyze_regimen_guardrails,
    check_atc_duplicates,
    check_lasa_risks,
    check_regimen_stacking,
    compute_lasa_similarity,
    format_tall_man,
    load_ismp_lasa_pairs,
)

SAMPLE_ATC_LOOKUP: dict[str, list[str]] = {
    "Ibuprofen": ["M01AE01"],
    "Naproxen": ["M01AE02"],
    "Diclofenac": ["M01AB05"],
    "Atorvastatin": ["C10AA05"],
    "Simvastatin": ["C10AA01"],
    "Warfarin": ["B01AA03"],
    "Metformin": ["A10BA02"],
    "Hydralazine": ["C02DB02"],
    "Hydroxyzine": ["N05BB01"],
    "Omeprazole": ["A02BC01"],
    "Lisinopril": ["C09AA03"],
    "Metoprolol": ["C07AB02"],
}


class TestISMPLASADataset:
    """Validate curated ISMP LASA pairs JSON resource."""

    def test_loads_at_least_60_unique_valid_pairs(self) -> None:
        pairs = load_ismp_lasa_pairs()
        assert len(pairs) >= 60

        seen: set[tuple[str, str]] = set()
        for entry in pairs:
            assert set(entry.keys()) == {"drug_a", "drug_b", "risk_note"}
            drug_a = entry["drug_a"].strip()
            drug_b = entry["drug_b"].strip()
            risk_note = entry["risk_note"].strip()
            assert drug_a and drug_b and risk_note
            assert drug_a.lower() != drug_b.lower()
            canonical = tuple(sorted((drug_a.lower(), drug_b.lower())))
            assert canonical not in seen, f"Duplicate ISMP pair found: {canonical}"
            seen.add(canonical)

        required_pairs = {
            tuple(sorted(pair))
            for pair in [
                ("hydralazine", "hydroxyzine"),
                ("celebrex", "celexa"),
                ("prednisone", "prednisolone"),
                ("glipizide", "glyburide"),
                ("clonidine", "clonazepam"),
                ("morphine", "hydromorphone"),
                ("dopamine", "dobutamine"),
                ("warfarin", "xarelto"),
                ("acetohexamide", "acetazolamide"),
            ]
        }
        assert required_pairs.issubset(seen)

    def test_load_custom_json_path(self, tmp_path: Path) -> None:
        custom_file = tmp_path / "custom_lasa.json"
        payload = [
            {
                "drug_a": "DrugAlpha",
                "drug_b": "DrugAlpho",
                "risk_note": "Custom test risk note",
            }
        ]
        custom_file.write_text(json.dumps(payload), encoding="utf-8")
        loaded = load_ismp_lasa_pairs(custom_file)
        assert loaded == payload

    def test_malformed_json_raises_value_error(self, tmp_path: Path) -> None:
        bad_file = tmp_path / "bad_lasa.json"
        bad_file.write_text(json.dumps([{"drug_a": "OnlyA"}]), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid ISMP LASA entry"):
            load_ismp_lasa_pairs(bad_file)


class TestATCDuplicateChecks:
    """Validate WHO ATC Level-4 and Level-3 duplicate-therapy detection."""

    def test_ibuprofen_naproxen_triggers_level4_m01ae_without_level3_duplicate(self) -> None:
        alerts = check_atc_duplicates(["Ibuprofen", "Naproxen"], SAMPLE_ATC_LOOKUP)
        assert len(alerts) == 1
        alert = alerts[0]
        assert isinstance(alert, ATCDuplicateAlert)
        assert {alert.drug_a, alert.drug_b} == {"Ibuprofen", "Naproxen"}
        assert alert.shared_code == "M01AE"
        assert alert.level == 4
        assert alert.severity == "High"
        assert "propionic" in alert.class_description.lower()

    def test_level3_fallback_when_level4_differs(self) -> None:
        # Ibuprofen (M01AE01) + Diclofenac (M01AB05) share M01A but differ at Level-4
        alerts = check_atc_duplicates(["Ibuprofen", "Diclofenac"], SAMPLE_ATC_LOOKUP)
        assert len(alerts) == 1
        alert = alerts[0]
        assert {alert.drug_a, alert.drug_b} == {"Ibuprofen", "Diclofenac"}
        assert alert.shared_code == "M01A"
        assert alert.level == 3
        assert alert.severity == "Moderate"
        assert "antiinflammatory" in alert.class_description.lower()

    def test_unrelated_drugs_produce_zero_atc_duplicates(self) -> None:
        alerts = check_atc_duplicates(["Warfarin", "Metformin"], SAMPLE_ATC_LOOKUP)
        assert alerts == []

    def test_duplicate_drug_string_produces_zero_self_pair_alerts(self) -> None:
        alerts = check_atc_duplicates(["Ibuprofen", "Ibuprofen", "ibuprofen"], SAMPLE_ATC_LOOKUP)
        assert alerts == []

    def test_custom_class_description_overrides_default(self) -> None:
        alerts = check_atc_duplicates(
            ["Ibuprofen", "Naproxen"],
            SAMPLE_ATC_LOOKUP,
            class_descriptions={"M01AE": "Custom NSAID Class"},
        )
        assert len(alerts) == 1
        assert alerts[0].class_description == "Custom NSAID Class"

    def test_atc_duplicate_order_invariance(self) -> None:
        forward = check_atc_duplicates(["Ibuprofen", "Naproxen", "Diclofenac"], SAMPLE_ATC_LOOKUP)
        reverse = check_atc_duplicates(["Diclofenac", "Naproxen", "Ibuprofen"], SAMPLE_ATC_LOOKUP)
        assert forward == reverse


class TestLASASimilarityAndScreening:
    """Validate phonetic + orthographic LASA scoring and alerting."""

    def test_hydralazine_hydroxyzine_similarity_high_with_phonetic_match(self) -> None:
        phonetic_match, lev_sim, composite = compute_lasa_similarity("Hydralazine", "Hydroxyzine")
        assert phonetic_match is True
        assert lev_sim >= 0.72
        assert composite >= 0.72

    def test_unrelated_drugs_low_similarity(self) -> None:
        phonetic_match, lev_sim, composite = compute_lasa_similarity("Warfarin", "Metformin")
        assert phonetic_match is False
        assert lev_sim < 0.60
        assert composite < 0.60

    @pytest.mark.parametrize(
        ("drug_a", "drug_b"),
        [
            ("Hydralazine", "Hydroxyzine"),
            ("Warfarin", "Metformin"),
            ("Prednisone", "Prednisolone"),
            ("Dopamine", "Dobutamine"),
            ("Celebrex", "Celexa"),
        ],
    )
    def test_lasa_similarity_strict_order_invariance(self, drug_a: str, drug_b: str) -> None:
        ab = compute_lasa_similarity(drug_a, drug_b)
        ba = compute_lasa_similarity(drug_b, drug_a)
        assert ab[0] == ba[0]
        assert math.isclose(ab[1], ba[1], abs_tol=1e-6)
        assert math.isclose(ab[2], ba[2], abs_tol=1e-6)

    def test_hydralazine_hydroxyzine_triggers_ismp_regimen_alert(self) -> None:
        regimen_alerts, _ = check_lasa_risks(["Hydralazine", "Hydroxyzine"])
        assert len(regimen_alerts) == 1
        alert = regimen_alerts[0]
        assert isinstance(alert, LASAAlert)
        assert {alert.drug_a, alert.drug_b} == {"Hydralazine", "Hydroxyzine"}
        assert alert.ismp_listed is True
        assert alert.phonetic_match is True
        assert alert.levenshtein_similarity >= 0.72
        assert alert.composite_score >= 0.72
        assert alert.risk_tier == "High"
        assert "hypotension" in alert.note.lower()

    def test_unlisted_confusable_pair_flagged_by_similarity_threshold(self) -> None:
        regimen_alerts, _ = check_lasa_risks(
            ["Cefazolin", "Cefazoline"],
            ismp_pairs=[],
            similarity_threshold=0.72,
        )
        assert len(regimen_alerts) == 1
        alert = regimen_alerts[0]
        assert alert.ismp_listed is False
        assert alert.phonetic_match is True
        assert alert.levenshtein_similarity >= 0.85
        assert alert.composite_score >= 0.85

    def test_catalog_lasa_warning_flags_known_counterpart_at_dispensing(self) -> None:
        regimen_alerts, catalog_warnings = check_lasa_risks(["Hydralazine", "Warfarin"])
        assert regimen_alerts == []
        counterparts = {(w.drug_a.lower(), w.drug_b.lower()) for w in catalog_warnings}
        assert ("hydralazine", "hydroxyzine") in counterparts
        assert ("warfarin", "xarelto") in counterparts

    def test_unrelated_pair_zero_regimen_lasa_alerts(self) -> None:
        regimen_alerts, _ = check_lasa_risks(["Warfarin", "Metformin"])
        assert regimen_alerts == []

    def test_duplicate_drug_string_zero_self_pair_lasa_alerts(self) -> None:
        regimen_alerts, _ = check_lasa_risks(["Hydralazine", "Hydralazine", "hydralazine"])
        assert regimen_alerts == []

    def test_check_lasa_risks_order_invariance(self) -> None:
        ab = check_lasa_risks(["Hydralazine", "Hydroxyzine", "Warfarin"])
        ba = check_lasa_risks(["Warfarin", "Hydroxyzine", "Hydralazine"])
        assert ab == ba


class TestRegimenGuardrailsOrchestrator:
    """Validate the unified analyze_regimen_guardrails seam."""

    def test_unrelated_drugs_clean_regimen_report(self) -> None:
        report = analyze_regimen_guardrails(["Warfarin", "Metformin"], SAMPLE_ATC_LOOKUP)
        assert isinstance(report, GuardrailReport)
        assert report.atc_duplicates == []
        assert report.lasa_alerts == []
        assert len(report.catalog_lasa_warnings) >= 2

    def test_five_drug_regimen_with_duplicate_entry_screening(self) -> None:
        regimen = [
            "Ibuprofen",
            "Naproxen",
            "Hydralazine",
            "Hydroxyzine",
            "Warfarin",
            "Ibuprofen",  # intentional duplicate string to verify zero self-pair alerts
        ]
        report = analyze_regimen_guardrails(regimen, SAMPLE_ATC_LOOKUP)
        assert isinstance(report, GuardrailReport)

        # Exactly one ATC duplicate (Ibuprofen + Naproxen at Level-4 M01AE)
        assert len(report.atc_duplicates) == 1
        assert report.atc_duplicates[0].shared_code == "M01AE"
        assert report.atc_duplicates[0].level == 4

        # Exactly one intra-regimen LASA alert (Hydralazine + Hydroxyzine)
        assert len(report.lasa_alerts) == 1
        assert {report.lasa_alerts[0].drug_a, report.lasa_alerts[0].drug_b} == {
            "Hydralazine",
            "Hydroxyzine",
        }

        # No self-pair alerts anywhere
        for atc_alert in report.atc_duplicates:
            assert atc_alert.drug_a.lower() != atc_alert.drug_b.lower()
        for lasa_alert in report.lasa_alerts:
            assert lasa_alert.drug_a.lower() != lasa_alert.drug_b.lower()

        # Catalog warning for Warfarin -> Xarelto
        catalog_pairs = {(w.drug_a.lower(), w.drug_b.lower()) for w in report.catalog_lasa_warnings}
        assert ("warfarin", "xarelto") in catalog_pairs

    def test_five_drug_regimen_order_invariance(self) -> None:
        regimen_a = ["Ibuprofen", "Naproxen", "Hydralazine", "Hydroxyzine", "Warfarin"]
        regimen_b = ["Warfarin", "Hydroxyzine", "Naproxen", "Ibuprofen", "Hydralazine"]
        assert analyze_regimen_guardrails(
            regimen_a, SAMPLE_ATC_LOOKUP
        ) == analyze_regimen_guardrails(regimen_b, SAMPLE_ATC_LOOKUP)


class TestTallManFormatting:
    """Validate ISMP Tall-Man Lettering mapping and formatter."""

    @pytest.mark.parametrize(
        ("raw_name", "expected"),
        [
            ("Hydralazine", "hydrALAZINE"),
            ("  hydroxyzine  ", "hydrOXYzine"),
            ("PREDNISONE", "predniSONE"),
            ("prednisolone", "prednisoLONE"),
            ("Glipizide", "glipiZIDE"),
            ("Glyburide", "glyBURIDE"),
            ("Dopamine", "DOPamine"),
            ("Dobutamine", "DOBUTamine"),
            ("Amiodarone", "amioDAROne"),
            ("Amlodipine", "amLODIPine"),
        ],
    )
    def test_known_lasa_names_use_tall_man_casing(self, raw_name: str, expected: str) -> None:
        assert format_tall_man(raw_name) == expected

    def test_unknown_drug_returns_stripped_original(self) -> None:
        assert format_tall_man("  Warfarin  ") == "Warfarin"

    def test_tall_man_table_contains_core_ismp_pairs(self) -> None:
        assert len(TALL_MAN_NAMES) >= 30
        assert TALL_MAN_NAMES["tramadol"] == "traMADol"
        assert TALL_MAN_NAMES["trazodone"] == "traZODone"


class TestRegimenStackingAlerts:
    """Validate deterministic WHO ATC multi-drug stacking rules."""

    STACKING_ATC_LOOKUP: dict[str, list[str]] = {
        "Ibuprofen": ["M01AE01"],
        "Lisinopril": ["C09AA03"],
        "Losartan": ["C09CA01"],
        "Furosemide": ["C03CA01"],
        "Hydrochlorothiazide": ["C03AA03"],
        "Sertraline": ["N06AB06"],
        "Fluoxetine": ["N06AB03"],
        "Venlafaxine": ["N06AX16"],
        "Tramadol": ["N02AX02"],
        "Sumatriptan": ["N02CC01"],
        "Phenelzine": ["N06AF03"],
        "Amiodarone": ["C01BD01"],
        "Azithromycin": ["J01FA10"],
        "Ciprofloxacin": ["J01MA02"],
        "Haloperidol": ["N05AD01"],
        "Ondansetron": ["A04AA01"],
    }

    def test_triple_whammy_triggers_high_severity(self) -> None:
        alerts = check_regimen_stacking(
            ["Ibuprofen", "Lisinopril", "Furosemide"], self.STACKING_ATC_LOOKUP
        )
        assert len(alerts) == 1
        alert = alerts[0]
        assert isinstance(alert, RegimenStackingAlert)
        assert alert.rule_id == "triple_whammy"
        assert alert.severity == "High"
        assert set(alert.drugs) == {"Ibuprofen", "Lisinopril", "Furosemide"}

    def test_triple_whammy_requires_all_three_classes(self) -> None:
        assert check_regimen_stacking(["Ibuprofen", "Lisinopril"], self.STACKING_ATC_LOOKUP) == []

    def test_serotonin_stacking_two_classes_moderate_three_drugs_high(self) -> None:
        mod_alerts = check_regimen_stacking(["Sertraline", "Tramadol"], self.STACKING_ATC_LOOKUP)
        assert len(mod_alerts) == 1
        assert mod_alerts[0].rule_id == "serotonin_stacking"
        assert mod_alerts[0].severity == "Moderate"

        high_alerts = check_regimen_stacking(
            ["Sertraline", "Venlafaxine", "Tramadol"], self.STACKING_ATC_LOOKUP
        )
        assert len(high_alerts) == 1
        assert high_alerts[0].rule_id == "serotonin_stacking"
        assert high_alerts[0].severity == "High"

    def test_serotonin_same_class_pair_does_not_trigger_stacking(self) -> None:
        assert check_regimen_stacking(["Sertraline", "Fluoxetine"], self.STACKING_ATC_LOOKUP) == []

    def test_qt_stacking_moderate_vs_high_with_class_iii_or_three_drugs(self) -> None:
        mod_alerts = check_regimen_stacking(
            ["Azithromycin", "Ciprofloxacin"], self.STACKING_ATC_LOOKUP
        )
        assert len(mod_alerts) == 1
        assert mod_alerts[0].rule_id == "qt_prolongation_stacking"
        assert mod_alerts[0].severity == "Moderate"

        c01bd_alerts = check_regimen_stacking(
            ["Amiodarone", "Azithromycin"], self.STACKING_ATC_LOOKUP
        )
        assert len(c01bd_alerts) == 1
        assert c01bd_alerts[0].rule_id == "qt_prolongation_stacking"
        assert c01bd_alerts[0].severity == "High"

        three_drug_alerts = check_regimen_stacking(
            ["Azithromycin", "Ciprofloxacin", "Ondansetron"], self.STACKING_ATC_LOOKUP
        )
        assert len(three_drug_alerts) == 1
        assert three_drug_alerts[0].severity == "High"

    def test_analyze_regimen_guardrails_populates_stacking_alerts_with_builtins(self) -> None:
        builtin_atc = {name: meta["atc_codes"] for name, meta in BUILTIN_CLINICAL_DRUGS.items()}
        report = analyze_regimen_guardrails(
            ["Ibuprofen", "Lisinopril", "Furosemide"],
            builtin_atc,
        )
        assert any(a.rule_id == "triple_whammy" for a in report.stacking_alerts)


class TestBrandAliasResolution:
    """Validate clinical brand-to-generic alias mapping and reverse lookup."""

    def test_brand_to_generic_resolution_case_insensitive(self) -> None:
        assert resolve_brand_alias("Advil") == "ibuprofen"
        assert resolve_brand_alias("  LASIX ") == "furosemide"
        assert resolve_brand_alias("Coumadin") == "warfarin"
        assert resolve_brand_alias("UnknownDrug") == "UnknownDrug"

    def test_generic_to_brands_reverse_mapping_sorted_title_case(self) -> None:
        assert GENERIC_TO_BRANDS["ibuprofen"] == ("Advil", "Brufen", "Motrin")
        assert GENERIC_TO_BRANDS["warfarin"] == ("Coumadin", "Jantoven")
        assert len(BRAND_TO_GENERIC_ALIASES) >= 50

    def test_furosemide_in_builtin_clinical_drugs(self) -> None:
        assert "Furosemide" in BUILTIN_CLINICAL_DRUGS
        assert BUILTIN_CLINICAL_DRUGS["Furosemide"]["atc_codes"] == ["C03CA01"]
