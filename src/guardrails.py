"""Clinical guardrails for ATC duplicate-therapy and ISMP LASA screening."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from metaphone import doublemetaphone
from rapidfuzz import fuzz
from rapidfuzz.distance import Levenshtein

DEFAULT_ISMP_LASA_PATH: Path = (
    Path(__file__).resolve().parent.parent / "data" / "raw" / "ismp_lasa_pairs.json"
)

DEFAULT_ATC_CLASS_DESCRIPTIONS: dict[str, str] = {
    # Musculoskeletal / NSAIDs
    "M01A": "Antiinflammatory and antirheumatic products, non-steroids",
    "M01AB": "Acetic acid derivatives and related substances (NSAIDs)",
    "M01AC": "Oxicams (NSAIDs)",
    "M01AE": "Propionic acid derivatives (NSAIDs)",
    "M01AH": "Coxibs (Selective COX-2 inhibitors)",
    # Cardiovascular & Lipid-modifying
    "C10A": "Lipid modifying agents, plain",
    "C10AA": "HMG CoA reductase inhibitors (Statins)",
    "C09A": "ACE inhibitors, plain",
    "C09AA": "ACE inhibitors, plain",
    "C09C": "Angiotensin II receptor blockers (ARBs), plain",
    "C09CA": "Angiotensin II receptor blockers (ARBs), plain",
    "C07A": "Beta blocking agents",
    "C07AA": "Beta blocking agents, non-selective",
    "C07AB": "Beta blocking agents, selective",
    "C08C": "Selective calcium channel blockers with mainly vascular effects",
    "C08CA": "Dihydropyridine derivatives (Calcium channel blockers)",
    "C03A": "Low-ceiling diuretics, thiazides",
    "C03AA": "Thiazides, plain",
    "C03C": "High-ceiling diuretics",
    "C03CA": "Sulfonamides, plain (Loop diuretics)",
    "C02D": "Arteriolar smooth muscle, agents acting on",
    "C02DB": "Hydrazinophthalazine derivatives",
    # Blood & Antithrombotics
    "B01A": "Antithrombotic agents",
    "B01AA": "Vitamin K antagonists",
    "B01AB": "Heparin group",
    "B01AC": "Platelet aggregation inhibitors excl. heparin",
    "B01AF": "Direct factor Xa inhibitors",
    # Alimentary tract & Metabolism
    "A02B": "Drugs for peptic ulcer and gastro-oesophageal reflux disease",
    "A02BA": "H2-receptor antagonists",
    "A02BC": "Proton pump inhibitors",
    "A10B": "Blood glucose lowering drugs, excl. insulins",
    "A10BA": "Biguanides",
    "A10BB": "Sulfonylureas",
    # Nervous system
    "N02A": "Opioids",
    "N02AA": "Natural opium alkaloids",
    "N02AX": "Other opioids",
    "N02B": "Other analgesics and antipyretics",
    "N02BA": "Salicylic acid and derivatives",
    "N02BE": "Anilides (Paracetamol/Acetaminophen)",
    "N03A": "Antiepileptics",
    "N03AX": "Other antiepileptics",
    "N05A": "Antipsychotics",
    "N05B": "Anxiolytics",
    "N05BA": "Benzodiazepine derivatives (Anxiolytics)",
    "N05BB": "Diphenylmethane derivatives (Anxiolytics)",
    "N06A": "Antidepressants",
    "N06AA": "Non-selective monoamine reuptake inhibitors (TCAs)",
    "N06AB": "Selective serotonin reuptake inhibitors (SSRIs)",
    "N06AX": "Other antidepressants",
    # Antiinfectives, Hormones, Respiratory
    "J01C": "Beta-lactam antibacterials, penicillins",
    "J01CA": "Penicillins with extended spectrum",
    "J01F": "Macrolides, lincosamides and streptogramins",
    "J01FA": "Macrolides",
    "J01M": "Quinolone antibacterials",
    "J01MA": "Fluoroquinolones",
    "H02A": "Corticosteroids for systemic use, plain",
    "H02AB": "Glucocorticoids",
    "R06A": "Antihistamines for systemic use",
    "R06AE": "Piperazine derivatives (Antihistamines)",
    "R06AX": "Other antihistamines for systemic use",
    "C03DA": "Aldosterone antagonists (Potassium-sparing diuretics)",
    "C03DB": "Other potassium-sparing agents",
    "C01BD": "Class III antiarrhythmics",
    "C01AA": "Digitalis glycosides",
    "J02AC": "Triazole antifungals",
}


@dataclass(frozen=True)
class ATCDuplicateAlert:
    """Alert for two distinct drugs sharing an ATC Level-4 or Level-3 subgroup."""

    drug_a: str
    drug_b: str
    shared_code: str
    level: int
    class_description: str
    severity: str


@dataclass(frozen=True)
class LASAAlert:
    """Alert for Look-Alike Sound-Alike (LASA) dispensing confusion risk."""

    drug_a: str
    drug_b: str
    ismp_listed: bool
    phonetic_match: bool
    levenshtein_similarity: float
    composite_score: float
    risk_tier: str
    note: str


@dataclass(frozen=True)
class RegimenStackingAlert:
    """Alert for multi-drug pharmacodynamic stacking across WHO ATC classes."""

    rule_id: str
    title: str
    drugs: tuple[str, ...]
    severity: str
    mechanism: str


@dataclass(frozen=True)
class GuardrailReport:
    """Unified clinical guardrail screening report for a medication Regimen."""

    atc_duplicates: list[ATCDuplicateAlert]
    lasa_alerts: list[LASAAlert]
    catalog_lasa_warnings: list[LASAAlert]
    stacking_alerts: list[RegimenStackingAlert] = field(default_factory=list)


TALL_MAN_NAMES: dict[str, str] = {
    "amiodarone": "amioDAROne",
    "amlodipine": "amLODIPine",
    "bupropion": "buPROPion",
    "buspirone": "busPIRone",
    "carbamazepine": "carBAMazepine",
    "celecoxib": "celeCOXib",
    "celexa": "ceLEXA",
    "clomiphene": "clomiPHENE",
    "clomipramine": "clomiPRAMINE",
    "clonidine": "cloNIDine",
    "clozapine": "cloZAPine",
    "dobutamine": "DOBUTamine",
    "dopamine": "DOPamine",
    "glipizide": "glipiZIDE",
    "glyburide": "glyBURIDE",
    "hydralazine": "hydrALAZINE",
    "hydroxyzine": "hydrOXYzine",
    "metformin": "metFORMIN",
    "metronidazole": "metroNIDAZOLE",
    "oxcarbazepine": "OXcarbazepine",
    "prednisolone": "prednisoLONE",
    "prednisone": "predniSONE",
    "risperidone": "risperiDONE",
    "ropinirole": "rOPINIRole",
    "sulfadiazine": "sulfaDIAZINE",
    "sulfasalazine": "sulfaSALAzine",
    "tramadol": "traMADol",
    "trazodone": "traZODone",
    "vinblastine": "vinBLAStine",
    "vincristine": "vinCRIStine",
}


def format_tall_man(drug_name: str) -> str:
    """Return official ISMP Tall-Man casing if known, else stripped drug name."""
    cleaned = drug_name.strip()
    return TALL_MAN_NAMES.get(cleaned.lower(), cleaned)


def _deduplicate_drugs(drugs: list[str]) -> list[str]:
    """Deduplicate drug names case-insensitively and return in deterministic order."""
    canonical_by_key: dict[str, str] = {}
    for raw_name in drugs:
        cleaned = raw_name.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in canonical_by_key:
            canonical_by_key[key] = cleaned
    return [canonical_by_key[key] for key in sorted(canonical_by_key)]


def _canonical_pair(drug_a: str, drug_b: str) -> tuple[str, str]:
    """Order an unordered drug pair deterministically as (min, max)."""
    if (drug_a.lower(), drug_a) <= (drug_b.lower(), drug_b):
        return (drug_a, drug_b)
    return (drug_b, drug_a)


def _extract_atc_prefixes(codes: list[str], prefix_len: int) -> set[str]:
    """Extract normalized uppercase ATC prefixes of exact length `prefix_len`."""
    prefixes: set[str] = set()
    for code in codes:
        cleaned = code.strip().upper()
        if len(cleaned) >= prefix_len:
            prefixes.add(cleaned[:prefix_len])
    return prefixes


def load_ismp_lasa_pairs(json_path: Path | None = None) -> list[dict[str, str]]:
    """Load curated ISMP Confused Drug Name pairs from JSON.

    Args:
        json_path: Optional override path to a JSON file containing a list of
            `{"drug_a", "drug_b", "risk_note"}` objects.

    Returns:
        Validated list of ISMP LASA pair dictionaries.
    """
    path = json_path if json_path is not None else DEFAULT_ISMP_LASA_PATH
    with path.open("r", encoding="utf-8") as handle:
        raw_data = json.load(handle)

    if not isinstance(raw_data, list):
        raise ValueError(f"Expected a JSON list of ISMP LASA pairs in {path}")

    validated: list[dict[str, str]] = []
    required_keys = {"drug_a", "drug_b", "risk_note"}
    for idx, item in enumerate(raw_data):
        if not isinstance(item, dict) or not required_keys.issubset(item.keys()):
            raise ValueError(
                f"Invalid ISMP LASA entry at index {idx} in {path}: "
                "must contain 'drug_a', 'drug_b', and 'risk_note'"
            )
        validated.append(
            {
                "drug_a": str(item["drug_a"]).strip(),
                "drug_b": str(item["drug_b"]).strip(),
                "risk_note": str(item["risk_note"]).strip(),
            }
        )
    return validated


def check_atc_duplicates(
    drugs: list[str],
    atc_lookup: dict[str, list[str]],
    class_descriptions: dict[str, str] | None = None,
) -> list[ATCDuplicateAlert]:
    """Detect WHO ATC Level-4 (chemical) and Level-3 (pharmacological) duplicate therapy.

    Checks all unordered pairs of distinct drugs in the regimen. Prefers ATC Level-4
    (5-character prefix, `"High"` severity) over Level-3 (4-character prefix, `"Moderate"`
    severity) so that a drug pair is never double-reported across levels.

    Args:
        drugs: List of prescribed medication names in the Regimen.
        atc_lookup: Mapping of drug name to list of WHO ATC codes.
        class_descriptions: Optional mapping of ATC prefix codes to human-readable names,
            merged on top of built-in clinical descriptions.

    Returns:
        Deterministically sorted list of `ATCDuplicateAlert` findings.
    """
    unique_drugs = _deduplicate_drugs(drugs)
    normalized_lookup: dict[str, list[str]] = {
        name.strip().lower(): list(codes) for name, codes in atc_lookup.items()
    }

    descriptions: dict[str, str] = dict(DEFAULT_ATC_CLASS_DESCRIPTIONS)
    if class_descriptions:
        for code, desc in class_descriptions.items():
            descriptions[code.strip().upper()] = desc.strip()

    alerts: list[ATCDuplicateAlert] = []
    for i in range(len(unique_drugs)):
        for j in range(i + 1, len(unique_drugs)):
            drug_a, drug_b = _canonical_pair(unique_drugs[i], unique_drugs[j])
            codes_a = normalized_lookup.get(drug_a.lower(), [])
            codes_b = normalized_lookup.get(drug_b.lower(), [])
            if not codes_a or not codes_b:
                continue

            shared_l4 = sorted(
                _extract_atc_prefixes(codes_a, 5) & _extract_atc_prefixes(codes_b, 5)
            )
            if shared_l4:
                code = next(
                    (c for c in shared_l4 if c in DEFAULT_ATC_CLASS_DESCRIPTIONS),
                    next((c for c in shared_l4 if c in descriptions), shared_l4[0]),
                )
                desc = descriptions.get(code, f"ATC Level-4 chemical subgroup ({code})")
                alerts.append(
                    ATCDuplicateAlert(
                        drug_a=drug_a,
                        drug_b=drug_b,
                        shared_code=code,
                        level=4,
                        class_description=desc,
                        severity="High",
                    )
                )
                continue

            shared_l3 = sorted(
                _extract_atc_prefixes(codes_a, 4) & _extract_atc_prefixes(codes_b, 4)
            )
            if shared_l3:
                code = next(
                    (c for c in shared_l3 if c in DEFAULT_ATC_CLASS_DESCRIPTIONS),
                    next((c for c in shared_l3 if c in descriptions), shared_l3[0]),
                )
                desc = descriptions.get(code, f"ATC Level-3 pharmacological subgroup ({code})")
                alerts.append(
                    ATCDuplicateAlert(
                        drug_a=drug_a,
                        drug_b=drug_b,
                        shared_code=code,
                        level=3,
                        class_description=desc,
                        severity="Moderate",
                    )
                )

    alerts.sort(
        key=lambda alert: (
            -alert.level,
            alert.shared_code,
            alert.drug_a.lower(),
            alert.drug_b.lower(),
        )
    )
    return alerts


# Deterministic clinical pharmacological class contraindications (ATC Level-4 pairs).
ATC_CLASS_CONTRAINDICATIONS: dict[tuple[str, str], tuple[str, str]] = {
    ("C01DA", "G04BE"): (
        "Major",
        "Absolute contraindication: organic nitrates (C01DA) + PDE5 inhibitors (G04BE) cause severe hypotension via synergistic cGMP accumulation.",
    ),
    ("B01AA", "N02BA"): (
        "Major",
        "Major bleeding risk: vitamin K antagonists (B01AA) + salicylates (N02BA) have additive anticoagulant and antiplatelet effects. Monitor INR closely, watch for GI bleeding, and consider PPI gastroprotection if dual therapy is clinically required.",
    ),
    ("B01AA", "B01AC"): (
        "Major",
        "Major bleeding risk: vitamin K antagonists (B01AA) + platelet aggregation inhibitors (B01AC). Monitor INR closely, watch for GI bleeding, and consider PPI gastroprotection if dual therapy is clinically required.",
    ),
    ("C01BD", "J01FA"): (
        "Major",
        "Major QT-prolongation risk: Class III antiarrhythmics (C01BD) + macrolides (J01FA) increase torsades de pointes risk.",
    ),
    ("C01BD", "J01MA"): (
        "Major",
        "Major QT-prolongation risk: Class III antiarrhythmics (C01BD) + fluoroquinolones (J01MA) increase torsades de pointes risk.",
    ),
    ("C01BD", "N05A"): (
        "Major",
        "Major QT-prolongation risk: Class III antiarrhythmics (C01BD) + antipsychotics (N05A) increase torsades de pointes risk.",
    ),
    ("C01BD", "A04AA"): (
        "Major",
        "Major QT-prolongation risk: Class III antiarrhythmics (C01BD) + 5-HT3 antagonists (A04AA) increase torsades de pointes risk.",
    ),
}

_MAOI_LIKE_DRUGS: frozenset[str] = frozenset(
    {"linezolid", "methylene blue", "phenelzine", "tranylcypromine", "isocarboxazid", "selegiline", "rasagiline", "moclobemide"}
)
_MAOI_ATC_PREFIXES: tuple[str, ...] = ("N06AF", "N06AG", "J01XX08", "V03AB17")
_SEROTONERGIC_PARTNER_ATC_PREFIXES: tuple[str, ...] = (
    "N06AB",  # SSRIs
    "N06AX",  # SNRIs / other serotonergic antidepressants
    "N06AA",  # TCAs
    "N02AX",  # Serotonergic opioids (e.g., tramadol)
    "N02CC",  # Triptans
)
_SEROTONERGIC_PARTNER_DRUGS: frozenset[str] = frozenset(
    {"meperidine", "pethidine", "fentanyl", "methadone", "tramadol", "dextromethorphan"}
)
_STRONG_CYP3A4_INHIBITORS: frozenset[str] = frozenset(
    {"clarithromycin", "erythromycin", "itraconazole", "ketoconazole", "voriconazole", "posaconazole", "ritonavir", "cobicistat"}
)
_NARROW_TI_CYP3A4_SUBSTRATES: frozenset[str] = frozenset(
    {"simvastatin", "lovastatin", "colchicine", "ergotamine", "dihydroergotamine"}
)
_CATION_CHELATED_ATC_PREFIXES: tuple[str, ...] = ("H03AA", "J01MA", "J01AA")
_POLYVALENT_CATION_ATC_PREFIXES: tuple[str, ...] = ("A02AC", "A12AA", "B03AA")
_PGP_DIGOXIN_INHIBITORS: frozenset[str] = frozenset(
    {
        "amiodarone",
        "verapamil",
        "dronedarone",
        "clarithromycin",
        "itraconazole",
        "quinidine",
        "propafenone",
    }
)
_WARFARIN_CYP2C9_AZOLES: frozenset[str] = frozenset(
    {"fluconazole", "voriconazole", "miconazole"}
)
_RAAS_INHIBITOR_PREFIXES: tuple[str, ...] = ("C09A", "C09C")
_K_SPARING_DIURETIC_PREFIXES: tuple[str, ...] = ("C03D",)
_K_SPARING_DRUGS: frozenset[str] = frozenset({"spironolactone", "eplerenone", "amiloride", "triamterene"})


def check_pair_clinical_contraindication(
    drug_a: str,
    atc_codes_a: list[str] | tuple[str, ...],
    drug_b: str,
    atc_codes_b: list[str] | tuple[str, ...],
    smiles_a: str = "",
    smiles_b: str = "",
) -> tuple[str, str] | None:
    """Check deterministic pairwise pharmacodynamic, metabolic, and chelation rules.

    Returns ``(severity, mechanism_explanation)`` when a curated clinical rule fires,
    else ``None``.
    """
    from src.features import extract_polyvalent_cations

    name_a = drug_a.strip().lower()
    name_b = drug_b.strip().lower()
    codes_a = [c.strip().upper() for c in atc_codes_a if c and c.strip()]
    codes_b = [c.strip().upper() for c in atc_codes_b if c and c.strip()]

    # 1. Serotonin Syndrome: MAOI / Linezolid / Methylene Blue + SSRI/SNRI/TCA/serotonergic opioid
    is_maoi_a = name_a in _MAOI_LIKE_DRUGS or _drug_matches_prefixes(codes_a, _MAOI_ATC_PREFIXES)
    is_maoi_b = name_b in _MAOI_LIKE_DRUGS or _drug_matches_prefixes(codes_b, _MAOI_ATC_PREFIXES)
    is_sero_a = name_a in _SEROTONERGIC_PARTNER_DRUGS or _drug_matches_prefixes(
        codes_a, _SEROTONERGIC_PARTNER_ATC_PREFIXES
    )
    is_sero_b = name_b in _SEROTONERGIC_PARTNER_DRUGS or _drug_matches_prefixes(
        codes_b, _SEROTONERGIC_PARTNER_ATC_PREFIXES
    )
    if (is_maoi_a and is_sero_b) or (is_maoi_b and is_sero_a):
        return (
            "Major",
            "Contraindicated (Serotonin Syndrome): MAOI-like activity (e.g., linezolid, MAOIs, "
            "methylene blue) combined with serotonergic agents (SSRIs, SNRIs, TCAs, serotonergic "
            "opioids) risks life-threatening serotonin toxicity.",
        )

    # 2. Strong CYP3A4 inhibitors + narrow-TI CYP3A4 substrates
    if (name_a in _STRONG_CYP3A4_INHIBITORS and name_b in _NARROW_TI_CYP3A4_SUBSTRATES) or (
        name_b in _STRONG_CYP3A4_INHIBITORS and name_a in _NARROW_TI_CYP3A4_SUBSTRATES
    ):
        return (
            "Major",
            "Major metabolic contraindication: strong CYP3A4 inhibition markedly increases "
            "exposure to narrow-therapeutic-index CYP3A4 substrates (e.g., rhabdomyolysis or toxicity risk).",
        )

    # 2b. Digoxin + strong P-gp inhibitors (amiodarone, verapamil, dronedarone, clarithromycin)
    if (name_a == "digoxin" and name_b in _PGP_DIGOXIN_INHIBITORS) or (
        name_b == "digoxin" and name_a in _PGP_DIGOXIN_INHIBITORS
    ):
        return (
            "Major",
            "Major digoxin toxicity risk: P-gp inhibition increases serum digoxin levels by "
            "70-100% (risk of bradycardia/arrhythmia). Reduce digoxin dose by ~50% and monitor levels.",
        )

    # 2c. Warfarin + strong CYP2C9 azole antifungals (fluconazole, voriconazole, miconazole)
    if (name_a == "warfarin" and name_b in _WARFARIN_CYP2C9_AZOLES) or (
        name_b == "warfarin" and name_a in _WARFARIN_CYP2C9_AZOLES
    ):
        return (
            "Major",
            "Major bleeding risk: strong CYP2C9 inhibition markedly elevates INR. "
            "Reduce warfarin dose empirically and monitor INR closely.",
        )

    # 2d. ACEi/ARB + Potassium-sparing diuretic (hyperkalemia)
    is_raas_a = _drug_matches_prefixes(codes_a, _RAAS_INHIBITOR_PREFIXES)
    is_raas_b = _drug_matches_prefixes(codes_b, _RAAS_INHIBITOR_PREFIXES)
    is_kspar_a = name_a in _K_SPARING_DRUGS or _drug_matches_prefixes(codes_a, _K_SPARING_DIURETIC_PREFIXES)
    is_kspar_b = name_b in _K_SPARING_DRUGS or _drug_matches_prefixes(codes_b, _K_SPARING_DIURETIC_PREFIXES)
    if (is_raas_a and is_kspar_b) or (is_raas_b and is_kspar_a):
        return (
            "Major",
            "Major hyperkalemia risk: dual RAAS/aldosterone blockade (ACEi/ARB + potassium-sparing "
            "diuretic) can cause life-threatening hyperkalemia. Monitor serum K+ and renal function closely.",
        )

    # 3. ATC Level-4 class contraindications (nitrates+PDE5, warfarin+NSAIDs/antiplatelets, dual QT)
    atc_hit = check_atc_class_contraindication(codes_a, codes_b)
    if atc_hit is not None:
        return atc_hit

    # 4. Divalent/trivalent cation GI chelation / malabsorption
    cations_a = extract_polyvalent_cations(smiles_a)
    cations_b = extract_polyvalent_cations(smiles_b)
    has_cation_a = bool(cations_a) or _drug_matches_prefixes(codes_a, _POLYVALENT_CATION_ATC_PREFIXES)
    has_cation_b = bool(cations_b) or _drug_matches_prefixes(codes_b, _POLYVALENT_CATION_ATC_PREFIXES)
    is_chelated_a = _drug_matches_prefixes(codes_a, _CATION_CHELATED_ATC_PREFIXES)
    is_chelated_b = _drug_matches_prefixes(codes_b, _CATION_CHELATED_ATC_PREFIXES)
    if (has_cation_a and is_chelated_b) or (has_cation_b and is_chelated_a):
        ions = cations_a or cations_b
        ion_str = ", ".join(ions) if ions else "polyvalent metal cations"
        return (
            "Moderate",
            f"GI absorption interaction ({ion_str} chelation): polyvalent cations bind in the "
            "gastrointestinal tract and reduce absorption; separate administration by at least 4 hours.",
        )

    return None


def check_atc_class_contraindication(
    atc_codes_a: list[str] | tuple[str, ...],
    atc_codes_b: list[str] | tuple[str, ...],
) -> tuple[str, str] | None:
    """Return `(severity, clinical_note)` if two drugs trigger a deterministic ATC class contraindication."""
    l4_a = _extract_atc_prefixes(atc_codes_a, 5)
    l4_b = _extract_atc_prefixes(atc_codes_b, 5)
    for ca in sorted(l4_a):
        for cb in sorted(l4_b):
            pair = (ca, cb) if ca <= cb else (cb, ca)
            if pair in ATC_CLASS_CONTRAINDICATIONS:
                return ATC_CLASS_CONTRAINDICATIONS[pair]
    return None


def compute_lasa_similarity(name_a: str, name_b: str) -> tuple[bool, float, float]:
    """Compute strictly symmetric phonetic and orthographic LASA similarity metrics.

    Uses Double Metaphone for phonetic equivalence/prefix overlap and RapidFuzz
    normalized Levenshtein distance + ratio for orthographic similarity.

    Args:
        name_a: First medication name.
        name_b: Second medication name.

    Returns:
        Tuple `(phonetic_match, levenshtein_similarity, composite_score)` where
        similarity scores lie in `[0.0, 1.0]`.
    """
    a = name_a.strip().lower()
    b = name_b.strip().lower()
    if not a or not b:
        return (False, 0.0, 0.0)

    codes_a = [code for code in doublemetaphone(a) if code]
    codes_b = [code for code in doublemetaphone(b) if code]

    exact_phonetic = bool(set(codes_a) & set(codes_b))
    prefix_phonetic = any(
        (len(ca) >= 3 and len(cb) >= 3 and ca[:3] == cb[:3])
        or (
            len(ca) >= 2
            and len(cb) >= 2
            and ca[:2] == cb[:2]
            and Levenshtein.normalized_similarity(ca, cb) >= 0.75
        )
        for ca in codes_a
        for cb in codes_b
    )
    phonetic_match = exact_phonetic or prefix_phonetic

    levenshtein_similarity = float(Levenshtein.normalized_similarity(a, b))
    fuzz_similarity = float(fuzz.ratio(a, b) / 100.0)

    max_phonetic_sim = max(
        (float(Levenshtein.normalized_similarity(ca, cb)) for ca in codes_a for cb in codes_b),
        default=0.0,
    )
    if exact_phonetic:
        phonetic_score = 1.0
    elif prefix_phonetic:
        phonetic_score = max(0.85, max_phonetic_sim)
    else:
        phonetic_score = max_phonetic_sim

    composite_score = float(
        min(
            1.0,
            max(
                0.0,
                0.60 * levenshtein_similarity + 0.15 * fuzz_similarity + 0.25 * phonetic_score,
            ),
        )
    )
    return (phonetic_match, levenshtein_similarity, composite_score)


def _index_ismp_pairs(
    ismp_pairs: list[dict[str, str]],
) -> tuple[dict[tuple[str, str], str], dict[str, list[tuple[str, str]]]]:
    """Build unordered pair lookup and per-drug catalog counterpart index."""
    pair_notes: dict[tuple[str, str], str] = {}
    counterparts: dict[str, list[tuple[str, str]]] = {}

    for entry in ismp_pairs:
        drug_a = entry["drug_a"].strip()
        drug_b = entry["drug_b"].strip()
        note = entry["risk_note"].strip()
        if not drug_a or not drug_b or drug_a.lower() == drug_b.lower():
            continue

        key = tuple(sorted((drug_a.lower(), drug_b.lower())))
        pair_notes[(key[0], key[1])] = note
        counterparts.setdefault(drug_a.lower(), []).append((drug_b, note))
        counterparts.setdefault(drug_b.lower(), []).append((drug_a, note))

    return pair_notes, counterparts


def check_lasa_risks(
    drugs: list[str],
    ismp_pairs: list[dict[str, str]] | None = None,
    similarity_threshold: float = 0.72,
) -> tuple[list[LASAAlert], list[LASAAlert]]:
    """Screen a regimen for intra-regimen LASA pairs and external ISMP catalog look-alikes.

    Args:
        drugs: List of prescribed medication names in the Regimen.
        ismp_pairs: Optional curated ISMP pair list; defaults to `load_ismp_lasa_pairs()`.
        similarity_threshold: Minimum composite similarity score required to flag a
            non-ISMP pair within the regimen.

    Returns:
        Tuple `(regimen_lasa_alerts, catalog_lasa_warnings)`:
        - `regimen_lasa_alerts`: Distinct drug pairs inside the regimen that are
          ISMP-listed or exceed phonetic+orthographic confusion thresholds.
        - `catalog_lasa_warnings`: Dispensing warnings pairing each entered drug with
          its known ISMP look-alike counterparts not already present in the regimen.
    """
    unique_drugs = _deduplicate_drugs(drugs)
    regimen_keys = {drug.lower() for drug in unique_drugs}
    pairs_list = load_ismp_lasa_pairs() if ismp_pairs is None else ismp_pairs
    pair_notes, counterparts = _index_ismp_pairs(pairs_list)

    regimen_alerts: list[LASAAlert] = []
    for i in range(len(unique_drugs)):
        for j in range(i + 1, len(unique_drugs)):
            drug_a, drug_b = _canonical_pair(unique_drugs[i], unique_drugs[j])
            pair_key = (drug_a.lower(), drug_b.lower())
            ismp_note = pair_notes.get(pair_key)
            ismp_listed = ismp_note is not None

            phonetic_match, lev_sim, composite = compute_lasa_similarity(drug_a, drug_b)
            meets_threshold = composite >= similarity_threshold and (
                phonetic_match or lev_sim >= similarity_threshold
            )

            if not (ismp_listed or meets_threshold):
                continue

            if ismp_listed or composite >= 0.80 or (phonetic_match and lev_sim >= similarity_threshold):
                risk_tier = "High"
            else:
                risk_tier = "Moderate"

            note = (
                ismp_note
                if ismp_note is not None
                else (
                    f"High phonetic/orthographic similarity "
                    f"(Levenshtein={lev_sim:.2f}, phonetic_match={phonetic_match}) "
                    "— verify drug name and clinical indication before dispensing."
                )
            )
            regimen_alerts.append(
                LASAAlert(
                    drug_a=drug_a,
                    drug_b=drug_b,
                    ismp_listed=ismp_listed,
                    phonetic_match=phonetic_match,
                    levenshtein_similarity=lev_sim,
                    composite_score=composite,
                    risk_tier=risk_tier,
                    note=note,
                )
            )

    regimen_alerts.sort(
        key=lambda alert: (
            not alert.ismp_listed,
            -alert.composite_score,
            alert.drug_a.lower(),
            alert.drug_b.lower(),
        )
    )

    catalog_warnings: list[LASAAlert] = []
    seen_warnings: set[tuple[str, str]] = set()
    for drug in unique_drugs:
        for counterpart, note in counterparts.get(drug.lower(), []):
            if counterpart.lower() in regimen_keys:
                continue
            warn_key = (drug.lower(), counterpart.lower())
            if warn_key in seen_warnings:
                continue
            seen_warnings.add(warn_key)

            phonetic_match, lev_sim, composite = compute_lasa_similarity(drug, counterpart)
            catalog_warnings.append(
                LASAAlert(
                    drug_a=drug,
                    drug_b=counterpart,
                    ismp_listed=True,
                    phonetic_match=phonetic_match,
                    levenshtein_similarity=lev_sim,
                    composite_score=composite,
                    risk_tier="High",
                    note=note,
                )
            )

    catalog_warnings.sort(key=lambda alert: (alert.drug_a.lower(), alert.drug_b.lower()))
    return (regimen_alerts, catalog_warnings)


def _drug_matches_prefixes(codes: list[str], prefixes: tuple[str, ...]) -> bool:
    """Return True if any ATC code starts with one of the uppercase prefixes."""
    for code in codes:
        cleaned = code.strip().upper()
        if any(cleaned.startswith(prefix) for prefix in prefixes):
            return True
    return False


_SEROTONERGIC_CLASSES: dict[str, tuple[str, ...]] = {
    "N06AB": ("N06AB",),
    "N06AX": ("N06AX",),
    "N06AA": ("N06AA",),
    "MAOI": ("N06AF", "N06AG"),
    "N02AX": ("N02AX",),
    "N02CC": ("N02CC",),
}

_QT_PROLONGATION_CLASSES: dict[str, tuple[str, ...]] = {
    "C01BD": ("C01BD",),
    "J01FA": ("J01FA",),
    "J01MA": ("J01MA",),
    "N05A": ("N05A",),
    "A04AA": ("A04AA",),
}


def check_regimen_stacking(
    drugs: list[str],
    atc_lookup: dict[str, list[str]],
) -> list[RegimenStackingAlert]:
    """Detect deterministic WHO ATC multi-drug pharmacodynamic stacking syndromes.

    Screens for:
      1. Triple Whammy (NSAID + ACEi/ARB + Diuretic across >=3 distinct drugs)
      2. Serotonin Syndrome stacking across serotonergic ATC classes
      3. QT-prolongation stacking across QT-prolonging ATC classes
    """
    unique_drugs = _deduplicate_drugs(drugs)
    normalized_lookup: dict[str, list[str]] = {
        name.strip().lower(): list(codes) for name, codes in atc_lookup.items()
    }

    alerts: list[RegimenStackingAlert] = []

    # 1. Triple Whammy: NSAID (M01A) + ACEi/ARB (C09A/C09C) + Diuretic (C03A/C03C/C03D/C03E)
    nsaids: list[str] = []
    raas_inhibitors: list[str] = []
    diuretics: list[str] = []
    for drug in unique_drugs:
        codes = normalized_lookup.get(drug.lower(), [])
        if not codes:
            continue
        if _drug_matches_prefixes(codes, ("M01A",)):
            nsaids.append(drug)
        if _drug_matches_prefixes(codes, ("C09A", "C09C")):
            raas_inhibitors.append(drug)
        if _drug_matches_prefixes(codes, ("C03A", "C03C", "C03D", "C03E")):
            diuretics.append(drug)

    if nsaids and raas_inhibitors and diuretics:
        tw_drugs = tuple(sorted(set(nsaids) | set(raas_inhibitors) | set(diuretics), key=str.lower))
        if len(tw_drugs) >= 3:
            alerts.append(
                RegimenStackingAlert(
                    rule_id="triple_whammy",
                    title="Triple Whammy (Acute Kidney Injury Risk)",
                    drugs=tw_drugs,
                    severity="High",
                    mechanism=(
                        "Concurrent NSAID (M01A), ACEi/ARB (C09A/C09C), and diuretic "
                        "(C03A/C03C/C03D/C03E) impair afferent/efferent glomerular "
                        "autoregulation and volume status, sharply increasing AKI risk."
                    ),
                )
            )

    # 2. Serotonin stacking
    sero_drugs: list[str] = []
    sero_classes: set[str] = set()
    for drug in unique_drugs:
        codes = normalized_lookup.get(drug.lower(), [])
        if not codes:
            continue
        matched = [
            cls_id
            for cls_id, prefixes in _SEROTONERGIC_CLASSES.items()
            if _drug_matches_prefixes(codes, prefixes)
        ]
        if matched:
            sero_drugs.append(drug)
            sero_classes.update(matched)

    if len(sero_drugs) >= 3 or (len(sero_drugs) >= 2 and len(sero_classes) >= 2):
        severity = "High" if len(sero_drugs) >= 3 else "Moderate"
        alerts.append(
            RegimenStackingAlert(
                rule_id="serotonin_stacking",
                title="Serotonin Syndrome Stacking Risk",
                drugs=tuple(sorted(sero_drugs, key=str.lower)),
                severity=severity,
                mechanism=(
                    "Additive serotonergic activity across multiple CNS classes "
                    "(SSRIs, SNRIs, TCAs, MAOIs, tramadol, triptans) increases risk "
                    "of neuromuscular hyperactivity and autonomic instability."
                ),
            )
        )

    # 3. QT-prolongation stacking
    qt_drugs: list[str] = []
    qt_classes: set[str] = set()
    for drug in unique_drugs:
        codes = normalized_lookup.get(drug.lower(), [])
        if not codes:
            continue
        matched = [
            cls_id
            for cls_id, prefixes in _QT_PROLONGATION_CLASSES.items()
            if _drug_matches_prefixes(codes, prefixes)
        ]
        if matched:
            qt_drugs.append(drug)
            qt_classes.update(matched)

    if len(qt_drugs) >= 3 or (len(qt_drugs) >= 2 and len(qt_classes) >= 2):
        is_high = len(qt_drugs) >= 3 or ("C01BD" in qt_classes and len(qt_classes) >= 2)
        severity = "High" if is_high else "Moderate"
        alerts.append(
            RegimenStackingAlert(
                rule_id="qt_prolongation_stacking",
                title="Additive QT-Prolongation Risk",
                drugs=tuple(sorted(qt_drugs, key=str.lower)),
                severity=severity,
                mechanism=(
                    "Concurrent QT-prolonging agents across distinct ATC classes "
                    "(Class III antiarrhythmics, macrolides, fluoroquinolones, "
                    "antipsychotics, 5-HT3 antagonists) increase torsades de pointes risk."
                ),
            )
        )

    severity_rank = {"High": 0, "Moderate": 1}
    alerts.sort(key=lambda alert: (severity_rank.get(alert.severity, 2), alert.rule_id))
    return alerts


def analyze_regimen_guardrails(
    drugs: list[str],
    atc_lookup: dict[str, list[str]],
    class_descriptions: dict[str, str] | None = None,
    ismp_pairs: list[dict[str, str]] | None = None,
) -> GuardrailReport:
    """Run all ATC duplicate-therapy, ISMP LASA, and stacking guardrails for a Regimen.

    Args:
        drugs: Prescribed medications in the Regimen.
        atc_lookup: Mapping from drug name to WHO ATC codes.
        class_descriptions: Optional overrides/additions for ATC class labels.
        ismp_pairs: Optional curated ISMP LASA pairs; defaults to repository dataset.

    Returns:
        `GuardrailReport` combining ATC duplicate alerts, intra-regimen LASA alerts,
        external ISMP dispensing catalog warnings, and multi-drug stacking alerts.
    """
    atc_duplicates = check_atc_duplicates(
        drugs=drugs,
        atc_lookup=atc_lookup,
        class_descriptions=class_descriptions,
    )
    regimen_lasa_alerts, catalog_lasa_warnings = check_lasa_risks(
        drugs=drugs,
        ismp_pairs=ismp_pairs,
    )
    stacking_alerts = check_regimen_stacking(
        drugs=drugs,
        atc_lookup=atc_lookup,
    )
    return GuardrailReport(
        atc_duplicates=atc_duplicates,
        lasa_alerts=regimen_lasa_alerts,
        catalog_lasa_warnings=catalog_lasa_warnings,
        stacking_alerts=stacking_alerts,
    )
