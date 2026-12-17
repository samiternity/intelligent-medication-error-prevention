"""Drug catalog ingestion, name normalization, WHO ATC parsing, and PubChem SMILES resolution."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
from rdkit import Chem, RDLogger

from src import SEVERITY_LABELS, SEVERITY_TO_IDX

logger = logging.getLogger(__name__)

_PUBCHEM_PUG_REST_URL = (
    "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/"
    "property/CanonicalSMILES,IsomericSMILES,ConnectivitySMILES/JSON"
)

_SALT_SUFFIXES: frozenset[str] = frozenset(
    {
        "hydrochloride",
        "sodium",
        "potassium",
        "calcium",
        "sulfate",
        "tartrate",
        "maleate",
        "mesylate",
        "acetate",
        "phosphate",
        "citrate",
        "succinate",
        "fumarate",
        "nitrate",
        "besylate",
        "bromide",
        "chloride",
    }
)

_INN_USAN_ALIASES: dict[str, tuple[str, ...]] = {
    "acetaminophen": ("paracetamol",),
    "paracetamol": ("acetaminophen",),
    "aspirin": ("acetylsalicylic acid",),
    "acetylsalicylic acid": ("aspirin",),
    "nitroglycerin": ("glyceryl trinitrate",),
    "glyceryl trinitrate": ("nitroglycerin",),
    "albuterol": ("salbutamol",),
    "epinephrine": ("adrenaline",),
    "furosemide": ("frusemide",),
    "meperidine": ("pethidine",),
    "lidocaine": ("lignocaine",),
    "rifampin": ("rifampicin",),
    "rifampicin": ("rifampin",),
}

BRAND_TO_GENERIC_ALIASES: dict[str, str] = {
    "advil": "ibuprofen",
    "motrin": "ibuprofen",
    "aleve": "naproxen",
    "tylenol": "acetaminophen",
    "panadol": "acetaminophen",
    "calpol": "acetaminophen",
    "disprin": "aspirin",
    "loprin": "aspirin",
    "ascard": "aspirin",
    "risek": "omeprazole",
    "neodipar": "metformin",
    "lipiget": "atorvastatin",
    "atorva": "atorvastatin",
    "sofvasc": "amlodipine",
    "amoxil": "amoxicillin",
    "brufen": "ibuprofen",
    "concor": "bisoprolol",
    "lowplat": "clopidogrel",
    "thyroxine": "levothyroxine",
    "eltroxin": "levothyroxine",
    "calcee": "calcium carbonate",
    "cac-1000": "calcium carbonate",
    "coumadin": "warfarin",
    "jantoven": "warfarin",
    "viagra": "sildenafil",
    "revatio": "sildenafil",
    "nitrostat": "nitroglycerin",
    "lipitor": "atorvastatin",
    "zocor": "simvastatin",
    "crestor": "rosuvastatin",
    "pravachol": "pravastatin",
    "plavix": "clopidogrel",
    "prilosec": "omeprazole",
    "protonix": "pantoprazole",
    "nexium": "esomeprazole",
    "celebrex": "celecoxib",
    "mobic": "meloxicam",
    "voltaren": "diclofenac",
    "glucophage": "metformin",
    "norvasc": "amlodipine",
    "lopressor": "metoprolol",
    "toprol": "metoprolol",
    "zestril": "lisinopril",
    "prinivil": "lisinopril",
    "lasix": "furosemide",
    "zoloft": "sertraline",
    "prozac": "fluoxetine",
    "lexapro": "escitalopram",
    "celexa": "citalopram",
    "xanax": "alprazolam",
    "ativan": "lorazepam",
    "valium": "diazepam",
    "eliquis": "apixaban",
    "xarelto": "rivaroxaban",
    "cordarone": "amiodarone",
    "pacerone": "amiodarone",
    "vistaril": "hydroxyzine",
    "atarax": "hydroxyzine",
    "apresoline": "hydralazine",
    "bayer": "aspirin",
    "ecotrin": "aspirin",
    "ultram": "tramadol",
    "cipro": "ciprofloxacin",
    "zithromax": "azithromycin",
    "flagyl": "metronidazole",
    "synthroid": "levothyroxine",
    "cozaar": "losartan",
    "biaxin": "clarithromycin",
    "rifadin": "rifampicin",
}

WITHDRAWN_OR_OBSOLETE_DRUGS: frozenset[str] = frozenset(
    {
        "moricizine",
        "ticlopidine",
        "digitoxin",
        "cisapride",
        "terfenadine",
        "astemizole",
        "rofecoxib",
        "valdecoxib",
        "propoxyphene",
        "phenylpropanolamine",
        "sibutramine",
        "cerivastatin",
        "troglitazone",
        "bromfenac",
        "thiabendazole",
    }
)


def _build_generic_to_brands() -> dict[str, tuple[str, ...]]:
    grouped: dict[str, list[str]] = {}
    for brand, generic in BRAND_TO_GENERIC_ALIASES.items():
        grouped.setdefault(generic, []).append(brand.title())
    return {generic: tuple(sorted(brands)) for generic, brands in sorted(grouped.items())}


GENERIC_TO_BRANDS: dict[str, tuple[str, ...]] = _build_generic_to_brands()


def resolve_brand_alias(name: str) -> str:
    """Resolve a clinical brand name to its canonical lowercase generic name if known."""
    cleaned = name.strip()
    return BRAND_TO_GENERIC_ALIASES.get(cleaned.lower(), cleaned)


def resolve_free_text_drugs(
    raw_names: list[str] | str,
    available_drugs: list[str] | tuple[str, ...],
    *,
    fuzzy_cutoff: int = 84,
) -> tuple[list[str], list[str]]:
    """Resolve free-text drug names (or a sentence) into canonical catalog drug names.

    Matching order:
      1. Exact case-insensitive match against available catalog drugs.
      2. Brand alias lookup (``BRAND_TO_GENERIC_ALIASES``) and INN/USAN alias lookup.
      3. Fuzzy match via RapidFuzz (when individual candidate names are passed).

    Returns:
      ``(matched_canonical_drugs, unmatched_raw_names)`` preserving deterministic order.
    """
    import re

    from rapidfuzz import fuzz, process

    canon_by_lower: dict[str, str] = {d.strip().lower(): d for d in available_drugs if d and d.strip()}
    if not canon_by_lower:
        return [], list(raw_names) if isinstance(raw_names, list) else []

    def _lookup_single(candidate: str) -> str | None:
        cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)\b", "", candidate, flags=re.I)
        cleaned = re.sub(r"[^a-zA-Z0-9\-\s]", " ", cleaned)
        cleaned = " ".join(cleaned.split()).strip()
        if not cleaned or len(cleaned) < 3:
            return None
        low = cleaned.lower()
        if low in canon_by_lower:
            return canon_by_lower[low]
        brand_hit = BRAND_TO_GENERIC_ALIASES.get(low)
        if brand_hit and brand_hit in canon_by_lower:
            return canon_by_lower[brand_hit]
        for inn_alt in _INN_USAN_ALIASES.get(low, ()):
            if inn_alt in canon_by_lower:
                return canon_by_lower[inn_alt]
        return None

    matched: list[str] = []
    seen_lower: set[str] = set()
    unmatched: list[str] = []

    if isinstance(raw_names, str):
        text_low = " ".join(re.sub(r"[^a-zA-Z0-9\-\s]", " ", raw_names.lower()).split())
        if not text_low:
            return [], []
        # Match multi-word and single-word catalog drugs + brand aliases + INN aliases using word boundaries.
        vocab: dict[str, str] = {}
        for low_name, canon in canon_by_lower.items():
            if len(low_name) >= 4:
                vocab[low_name] = canon
        for brand, generic in BRAND_TO_GENERIC_ALIASES.items():
            if generic in canon_by_lower and brand not in vocab:
                vocab[brand] = canon_by_lower[generic]
        for inn_src, inn_targets in _INN_USAN_ALIASES.items():
            if inn_src in vocab:
                continue
            for tgt in inn_targets:
                if tgt in canon_by_lower:
                    vocab[inn_src] = canon_by_lower[tgt]
                    break
        # Check longest keys first so "calcium carbonate" matches before shorter tokens.
        found_positions: list[tuple[int, str]] = []
        for term in sorted(vocab.keys(), key=len, reverse=True):
            m = re.search(rf"(?<![a-z0-9]){re.escape(term)}(?![a-z0-9])", text_low)
            if m:
                found_positions.append((m.start(), vocab[term]))
        for _, canon in sorted(found_positions, key=lambda x: x[0]):
            key = canon.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                matched.append(canon)
        return matched, []

    choices = list(canon_by_lower.keys()) + [
        b for b, g in BRAND_TO_GENERIC_ALIASES.items() if g in canon_by_lower
    ]
    for raw in raw_names:
        if not raw or not str(raw).strip():
            continue
        raw_str = str(raw).strip()
        hit = _lookup_single(raw_str)
        if hit is None:
            # Strip dosage suffixes and try fuzzy lookup
            cleaned = re.sub(r"\b\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|iu|%)\b", "", raw_str, flags=re.I)
            cleaned = " ".join(re.sub(r"[^a-zA-Z0-9\-\s]", " ", cleaned).split()).strip().lower()
            if len(cleaned) >= 4:
                best = process.extractOne(cleaned, choices, scorer=fuzz.WRatio, score_cutoff=fuzzy_cutoff)
                if best is not None:
                    best_key = best[0]
                    if best_key in canon_by_lower:
                        hit = canon_by_lower[best_key]
                    elif best_key in BRAND_TO_GENERIC_ALIASES:
                        hit = canon_by_lower.get(BRAND_TO_GENERIC_ALIASES[best_key])
        if hit is not None:
            key = hit.lower()
            if key not in seen_lower:
                seen_lower.add(key)
                matched.append(hit)
        else:
            unmatched.append(raw_str)

    return matched, unmatched


# Canonical ionic SMILES overrides for inorganic salts/electrolytes that were previously
# stripped of their active metal cation by organic largest-fragment salt-stripping.
INORGANIC_SALT_SMILES_OVERRIDES: dict[str, str] = {
    "calcium carbonate": "O=C([O-])[O-].[Ca+2]",
    "calcium chloride": "[Ca+2].[Cl-].[Cl-]",
    "calcium citrate": "O=C([O-])CC(O)(CC(=O)[O-])C(=O)[O-].[Ca+2]",
    "magnesium hydroxide": "[Mg+2].[OH-].[OH-]",
    "magnesium oxide": "O=[Mg]",
    "magnesium sulfate": "O=S(=O)([O-])[O-].[Mg+2]",
    "ferrous sulfate": "O=S(=O)([O-])[O-].[Fe+2]",
    "aluminum hydroxide": "[Al+3].[OH-].[OH-].[OH-]",
    "zinc sulfate": "O=S(=O)([O-])[O-].[Zn+2]",
    "lithium carbonate": "O=C([O-])[O-].[Li+].[Li+]",
    "potassium chloride": "[Cl-].[K+]",
}

ROUTE_ORAL: str = "oral"
ROUTE_PARENTERAL: str = "parenteral"
ROUTE_TOPICAL: str = "topical"
ROUTE_INHALED: str = "inhaled"

PARENTERAL_ONLY_DRUGS: frozenset[str] = frozenset(
    {
        "abciximab",
        "adenosine",
        "alteplase",
        "amikacin",
        "amphotericin b",
        "anidulafungin",
        "argatroban",
        "bivalirudin",
        "cangrelor",
        "caspofungin",
        "cefazolin",
        "cefepime",
        "ceftriaxone",
        "clevidipine",
        "dalteparin",
        "daptomycin",
        "dobutamine",
        "dopamine",
        "enoxaparin",
        "eptifibatide",
        "ertapenem",
        "esmolol",
        "etomidate",
        "filgrastim",
        "fondaparinux",
        "gentamicin",
        "heparin",
        "ibutilide",
        "imipenem",
        "insulin",
        "meropenem",
        "methylene blue",
        "micafungin",
        "milrinone",
        "nitroprusside",
        "norepinephrine",
        "pegfilgrastim",
        "piperacillin",
        "propofol",
        "remifentanil",
        "rocuronium",
        "succinylcholine",
        "tenecteplase",
        "tirofiban",
        "tobramycin",
        "vancomycin",
        "vecuronium",
    }
)

INHALED_ONLY_DRUGS: frozenset[str] = frozenset(
    {
        "albuterol",
        "budesonide",
        "fluticasone",
        "ipratropium",
        "salbutamol",
        "salmeterol",
        "tiotropium",
    }
)

TOPICAL_ONLY_DRUGS: frozenset[str] = frozenset(
    {
        "clotrimazole",
        "mupirocin",
    }
)


def get_drug_route(drug_name: str, atc_codes: list[str] | tuple[str, ...] = ()) -> str:
    """Return primary clinical route of administration ('oral', 'parenteral', 'topical', 'inhaled')."""
    key = drug_name.strip().lower()
    if key in PARENTERAL_ONLY_DRUGS:
        return ROUTE_PARENTERAL
    if key in INHALED_ONLY_DRUGS:
        return ROUTE_INHALED
    if key in TOPICAL_ONLY_DRUGS:
        return ROUTE_TOPICAL

    upper_codes = [c.strip().upper() for c in atc_codes if c and c.strip()]
    if upper_codes:
        if all(c.startswith(("B01AB",)) for c in upper_codes):
            return ROUTE_PARENTERAL
        if all(c.startswith(("D0", "S01", "S02")) for c in upper_codes):
            return ROUTE_TOPICAL
        if all(c.startswith(("R03A", "R03B")) for c in upper_codes):
            return ROUTE_INHALED
    return ROUTE_ORAL


def get_therapeutic_disruption_rank(atc_codes: list[str] | tuple[str, ...] = ()) -> int:
    """Return clinical disruption tier for swapping a drug (1=lowest disruption, 3=highest).

    Lower rank is strongly preferred when choosing which drug in an interacting pair to swap:
      - 1: PPIs (A02BC), H2 blockers (A02BA), antacids (A02A), statins (C10AA),
           NSAIDs/analgesics (M01A, N02B), antihistamines (R06A).
      - 2: General chronic/acute therapies (antibiotics, antihypertensives, antidiabetics, SSRIs).
      - 3: High-risk / narrow-therapeutic-index agents (antiplatelets B01AC, anticoagulants
           B01AA/B01AF/B01AE, antiarrhythmics C01B, antiepileptics N03A, immunosuppressants
           L04A, thyroid hormones H03AA, antineoplastics L01).
    """
    upper_codes = [c.strip().upper() for c in atc_codes if c and c.strip()]
    if not upper_codes:
        return 2
    high_disruption = ("B01AA", "B01AC", "B01AE", "B01AF", "C01B", "N03A", "L04A", "H03AA", "L01")
    low_disruption = ("A02BC", "A02BA", "A02A", "C10AA", "M01A", "N02B", "R06A")
    if any(c.startswith(high_disruption) for c in upper_codes):
        return 3
    if any(c.startswith(low_disruption) for c in upper_codes):
        return 1
    return 2


# Verified canonical RDKit SMILES and WHO ATC Level-5 codes for core clinical demo presets.
BUILTIN_CLINICAL_DRUGS: dict[str, dict[str, Any]] = {
    "Warfarin": {
        "smiles": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
        "atc_codes": ["B01AA03"],
    },
    "Aspirin": {
        "smiles": "CC(=O)Oc1ccccc1C(=O)O",
        "atc_codes": ["B01AC06", "N02BA01"],
    },
    "Acetaminophen": {
        "smiles": "CC(=O)Nc1ccc(O)cc1",
        "atc_codes": ["N02BE01"],
    },
    "Sildenafil": {
        "smiles": "CCCc1nn(C)c2c(=O)[nH]c(-c3cc(S(=O)(=O)N4CCN(C)CC4)ccc3OCC)nc12",
        "atc_codes": ["G04BE03"],
    },
    "Nitroglycerin": {
        "smiles": "O=[N+]([O-])OCC(CO[N+](=O)[O-])O[N+](=O)[O-]",
        "atc_codes": ["C01DA02"],
    },
    "Ibuprofen": {
        "smiles": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "atc_codes": ["M01AE01"],
    },
    "Naproxen": {
        "smiles": "COc1ccc2cc(C(C)C(=O)O)ccc2c1",
        "atc_codes": ["M01AE02"],
    },
    "Celecoxib": {
        "smiles": "Cc1ccc(-c2cc(C(F)(F)F)nn2-c2ccc(S(N)(=O)=O)cc2)cc1",
        "atc_codes": ["M01AH01"],
    },
    "Meloxicam": {
        "smiles": "Cc1cnc(NC(=O)C2=C(O)c3ccccc3S(=O)(=O)N2C)s1",
        "atc_codes": ["M01AC06"],
    },
    "Diclofenac": {
        "smiles": "O=C(O)Cc1ccccc1Nc1c(Cl)cccc1Cl",
        "atc_codes": ["M01AB05"],
    },
    "Hydralazine": {
        "smiles": "NNc1nncc2ccccc12",
        "atc_codes": ["C02DB02"],
    },
    "Hydroxyzine": {
        "smiles": "OCCOCCN1CCN(C(c2ccccc2)c2ccc(Cl)cc2)CC1",
        "atc_codes": ["N05BB01"],
    },
    "Clopidogrel": {
        "smiles": "COC(=O)C(c1ccccc1Cl)N1CCc2sccc2C1",
        "atc_codes": ["B01AC04"],
    },
    "Omeprazole": {
        "smiles": "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
        "atc_codes": ["A02BC01"],
    },
    "Pantoprazole": {
        "smiles": "COc1ccnc(CS(=O)c2nc3cc(OC(F)F)ccc3[nH]2)c1OC",
        "atc_codes": ["A02BC02"],
    },
    "Simvastatin": {
        "smiles": "CCC(C)(C)C(=O)OC1CC(C)C=C2C=CC(C)C(CCC3CC(O)CC(=O)O3)C21",
        "atc_codes": ["C10AA01"],
    },
    "Atorvastatin": {
        "smiles": "CC(C)c1c(C(=O)Nc2ccccc2)c(-c2ccccc2)c(-c2ccc(F)cc2)n1CCC(O)CC(O)CC(=O)O",
        "atc_codes": ["C10AA05"],
    },
    "Pravastatin": {
        "smiles": "CCC(C)C(=O)OC1CC(O)C=C2C=CC(C)C(CCC(O)CC(O)CC(=O)O)C21",
        "atc_codes": ["C10AA03"],
    },
    "Rosuvastatin": {
        "smiles": "CC(C)c1nc(N(C)S(C)(=O)=O)nc(-c2ccc(F)cc2)c1/C=C/C(O)CC(O)CC(=O)O",
        "atc_codes": ["C10AA07"],
    },
    "Amiodarone": {
        "smiles": "CCCCc1oc2ccccc2c1C(=O)c1cc(I)c(OCCN(CC)CC)c(I)c1",
        "atc_codes": ["C01BD01"],
    },
    "Metformin": {
        "smiles": "CN(C)C(=N)NC(=N)N",
        "atc_codes": ["A10BA02"],
    },
    "Lisinopril": {
        "smiles": "NCCCC[C@H](N[C@@H](CCc1ccccc1)C(=O)O)C(=O)N1CCC[C@H]1C(=O)O",
        "atc_codes": ["C09AA03"],
    },
    "Amlodipine": {
        "smiles": "CCOC(=O)C1=C(COCCN)NC(C)=C(C(=O)OC)C1c1ccccc1Cl",
        "atc_codes": ["C08CA01"],
    },
    "Metoprolol": {
        "smiles": "COCCc1ccc(OCC(O)CNC(C)C)cc1",
        "atc_codes": ["C07AB02"],
    },
    "Furosemide": {
        "smiles": "NS(=O)(=O)c1cc(C(=O)O)c(NCc2ccco2)cc1Cl",
        "atc_codes": ["C03CA01"],
    },
    "Rifampicin": {
        "smiles": (
            "CO[C@H]1/C=C/O[C@@]2(C)Oc3c(C)c(O)c4c(O)c(c(/C=N/N5CCN(C)CC5)"
            "c(O)c4c3C2=O)NC(=O)/C(C)=C/C=C/[C@H](C)[C@H](O)[C@@H](C)"
            "[C@@H](O)[C@@H](C)[C@H](OC(C)=O)[C@@H]1C"
        ),
        "atc_codes": ["J04AB02"],
    },
}


def normalize_drug_name(name: str) -> str:
    """Lowercase, collapse whitespace, and strip trailing pharmaceutical salt suffixes."""
    if not isinstance(name, str):
        return ""
    cleaned = " ".join(name.strip().lower().split())
    if not cleaned:
        return ""

    tokens = cleaned.split(" ")
    while len(tokens) > 1 and tokens[-1] in _SALT_SUFFIXES:
        tokens.pop()
    return " ".join(tokens)


_BUILTIN_BY_NORMALIZED: dict[str, dict[str, Any]] = {
    normalize_drug_name(name): meta for name, meta in BUILTIN_CLINICAL_DRUGS.items()
}


def _canonicalize_smiles(raw_smiles: str) -> str | None:
    """Validate and canonicalize a SMILES string using RDKit, returning None if invalid."""
    if not isinstance(raw_smiles, str) or not raw_smiles.strip():
        return None
    RDLogger.DisableLog("rdApp.error")
    try:
        mol = Chem.MolFromSmiles(raw_smiles.strip())
    finally:
        RDLogger.EnableLog("rdApp.error")
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def _normalize_ddinter_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map raw DDInter CSV header variants to the canonical internal column schema."""
    lower_to_actual = {col.strip().lower(): col for col in df.columns}
    col_map = {
        "drug_a": ("drug_a",),
        "drug_b": ("drug_b",),
        "ddinter_id_a": ("ddinterid_a", "ddinter_id_a"),
        "ddinter_id_b": ("ddinterid_b", "ddinter_id_b"),
        "severity_label": ("level", "severity", "severity_label"),
    }
    renamed: dict[str, str] = {}
    for target, candidates in col_map.items():
        for cand in candidates:
            if cand in lower_to_actual:
                renamed[lower_to_actual[cand]] = target
                break

    required = {"drug_a", "drug_b", "severity_label"}
    if not required.issubset(set(renamed.values())):
        missing = required - set(renamed.values())
        raise ValueError(f"DDInter CSV missing required columns: {sorted(missing)}")

    out = df.rename(columns=renamed).copy()
    for optional_id in ("ddinter_id_a", "ddinter_id_b"):
        if optional_id not in out.columns:
            out[optional_id] = ""
    return out[["drug_a", "drug_b", "ddinter_id_a", "ddinter_id_b", "severity_label"]]


def load_ddinter_csvs(raw_dir: Path) -> pd.DataFrame:
    """Load and clean all DDInter CSV exports in ``raw_dir`` into canonical unordered pairs."""
    raw_path = Path(raw_dir)
    csv_files = sorted(raw_path.glob("ddinter_downloads_code_*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No DDInter CSV files matching 'ddinter_downloads_code_*.csv' found in {raw_path}"
        )

    frames = [_normalize_ddinter_columns(pd.read_csv(path, dtype=str)) for path in csv_files]
    raw_df = pd.concat(frames, ignore_index=True)
    total_raw = len(raw_df)

    for col in ("drug_a", "drug_b", "ddinter_id_a", "ddinter_id_b", "severity_label"):
        raw_df[col] = raw_df[col].fillna("").astype(str).str.strip()

    # Drop missing drug names.
    valid_names_mask = (raw_df["drug_a"] != "") & (raw_df["drug_b"] != "")
    dropped_missing = int((~valid_names_mask).sum())
    df = raw_df.loc[valid_names_mask].copy()

    # Drop self-loops.
    self_loop_mask = df["drug_a"] == df["drug_b"]
    dropped_self_loops = int(self_loop_mask.sum())
    df = df.loc[~self_loop_mask].copy()

    # Normalize and drop unknown/invalid severities.
    df["severity_label"] = df["severity_label"].str.title()
    valid_sev_mask = df["severity_label"].isin(SEVERITY_TO_IDX)
    dropped_unknown_sev = int((~valid_sev_mask).sum())
    df = df.loc[valid_sev_mask].copy()
    df["severity_idx"] = df["severity_label"].map(SEVERITY_TO_IDX).astype(int)

    # Canonicalize unordered pairs (min, max) while keeping DDInter IDs aligned to their drugs.
    swap_mask = df["drug_a"] > df["drug_b"]
    if swap_mask.any():
        swapped_a = df.loc[swap_mask, "drug_b"].copy()
        swapped_b = df.loc[swap_mask, "drug_a"].copy()
        swapped_id_a = df.loc[swap_mask, "ddinter_id_b"].copy()
        swapped_id_b = df.loc[swap_mask, "ddinter_id_a"].copy()

        df.loc[swap_mask, "drug_a"] = swapped_a
        df.loc[swap_mask, "drug_b"] = swapped_b
        df.loc[swap_mask, "ddinter_id_a"] = swapped_id_a
        df.loc[swap_mask, "ddinter_id_b"] = swapped_id_b

    # Deduplicate unordered pairs keeping the maximum severity tier and non-empty IDs deterministically.
    before_dedup = len(df)
    df["_has_ids"] = ((df["ddinter_id_a"] != "") & (df["ddinter_id_b"] != "")).astype(int)
    df = df.sort_values(
        by=["drug_a", "drug_b", "severity_idx", "_has_ids", "ddinter_id_a", "ddinter_id_b"],
        ascending=[True, True, False, False, True, True],
        kind="mergesort",
    )
    df = df.drop_duplicates(subset=["drug_a", "drug_b"], keep="first").drop(columns=["_has_ids"])
    dropped_duplicates = before_dedup - len(df)

    df["severity_label"] = df["severity_idx"].map(lambda idx: SEVERITY_LABELS[int(idx)])
    df = df.sort_values(by=["drug_a", "drug_b"], kind="mergesort").reset_index(drop=True)

    logger.info(
        "Loaded %d DDInter files (%d raw rows): dropped %d missing-name, %d self-loops, "
        "%d unknown-severity, %d duplicates -> %d canonical pairs retained.",
        len(csv_files),
        total_raw,
        dropped_missing,
        dropped_self_loops,
        dropped_unknown_sev,
        dropped_duplicates,
        len(df),
    )
    return df[["drug_a", "drug_b", "ddinter_id_a", "ddinter_id_b", "severity_label", "severity_idx"]]


def _read_atc_table(atc_csv_path: Path) -> pd.DataFrame:
    """Read a fabkury/atcd WHO ATC-DDD CSV and standardize code/name columns."""
    df = pd.read_csv(Path(atc_csv_path), dtype=str)
    lower_to_actual = {col.strip().lower(): col for col in df.columns}
    if "atc_code" not in lower_to_actual or "atc_name" not in lower_to_actual:
        raise ValueError("WHO ATC CSV must contain 'atc_code' and 'atc_name' columns.")

    out = df[[lower_to_actual["atc_code"], lower_to_actual["atc_name"]]].copy()
    out.columns = ["atc_code", "atc_name"]
    out["atc_code"] = out["atc_code"].fillna("").astype(str).str.strip().str.upper()
    out["atc_name"] = out["atc_name"].fillna("").astype(str).str.strip()
    return out[(out["atc_code"] != "") & (out["atc_name"] != "")]


def load_who_atc_csv(atc_csv_path: Path) -> dict[str, list[str]]:
    """Parse WHO ATC-DDD CSV into ``normalized_drug_name -> sorted unique 7-char ATC codes``."""
    df = _read_atc_table(atc_csv_path)
    substances = df[df["atc_code"].str.len() == 7]

    mapping: dict[str, set[str]] = {}
    for code, name in zip(substances["atc_code"], substances["atc_name"]):
        norm = normalize_drug_name(name)
        if norm:
            mapping.setdefault(norm, set()).add(code)

    return {norm: sorted(codes) for norm, codes in sorted(mapping.items())}


def load_atc_class_descriptions(atc_csv_path: Path) -> dict[str, str]:
    """Map 3-, 4-, and 5-character WHO ATC hierarchy prefixes to human-readable class names."""
    df = _read_atc_table(atc_csv_path)
    classes = df[df["atc_code"].str.len().isin({3, 4, 5})]
    descriptions: dict[str, str] = {}
    for code, name in zip(classes["atc_code"], classes["atc_name"]):
        descriptions.setdefault(code, name)
    return dict(sorted(descriptions.items()))


def _fetch_single_pubchem_smiles(query_name: str, timeout: float) -> str | None:
    """Query PubChem PUG-REST for one compound name and return canonical RDKit SMILES or None."""
    url = _PUBCHEM_PUG_REST_URL.format(name=quote(query_name, safe=""))
    try:
        response = requests.get(url, timeout=timeout)
    except requests.RequestException as exc:
        logger.debug("PubChem lookup failed for %r: %s", query_name, exc)
        return None

    if getattr(response, "status_code", 0) != 200:
        return None

    try:
        payload = response.json()
        props_list = payload.get("PropertyTable", {}).get("Properties", [])
    except (ValueError, AttributeError, TypeError):
        return None

    if not props_list:
        return None

    props = props_list[0]
    for key in ("IsomericSMILES", "CanonicalSMILES", "SMILES", "ConnectivitySMILES"):
        candidate = props.get(key)
        if candidate:
            canonical = _canonicalize_smiles(candidate)
            if canonical is not None:
                return canonical
    return None


def resolve_smiles_pubchem(
    drug_names: list[str],
    cache_path: Path | None = None,
    timeout: float = 10.0,
) -> dict[str, str]:
    """Resolve and RDKit-canonicalize drug SMILES via cached PubChem PUG-REST queries."""
    cache_file = Path(cache_path) if cache_path is not None else None
    cache: dict[str, str] = {}

    if cache_file is not None and cache_file.exists():
        try:
            loaded = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                for key, val in loaded.items():
                    if isinstance(key, str) and isinstance(val, str):
                        canon = _canonicalize_smiles(val)
                        if canon is not None:
                            cache[key] = canon
        except (OSError, ValueError) as exc:
            logger.warning("Ignoring unreadable SMILES cache %s: %s", cache_file, exc)

    resolved: dict[str, str] = {}
    cache_updated = False

    for raw_name in sorted(set(drug_names)):
        if not isinstance(raw_name, str) or not raw_name.strip():
            continue

        if raw_name in cache:
            resolved[raw_name] = cache[raw_name]
            continue

        norm_name = normalize_drug_name(raw_name)
        if norm_name in cache:
            resolved[raw_name] = cache[norm_name]
            continue

        smiles = _fetch_single_pubchem_smiles(raw_name.strip(), timeout=timeout)
        if smiles is None and norm_name and norm_name != raw_name.strip().lower():
            smiles = _fetch_single_pubchem_smiles(norm_name, timeout=timeout)

        if smiles is not None:
            resolved[raw_name] = smiles
            cache[raw_name] = smiles
            cache_updated = True

    if cache_file is not None and (cache_updated or not cache_file.exists()):
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(dict(sorted(cache.items())), indent=2, sort_keys=True),
                encoding="utf-8",
            )
        except OSError as exc:
            logger.warning("Could not write SMILES cache %s: %s", cache_file, exc)

    return resolved


def _lookup_atc_codes(norm_name: str, atc_map: dict[str, list[str]]) -> list[str]:
    """Resolve sorted unique ATC codes using normalized name, USAN/INN aliases, and built-ins."""
    codes: set[str] = set()
    candidates = (norm_name, *_INN_USAN_ALIASES.get(norm_name, ()))
    for candidate in candidates:
        if candidate in atc_map:
            codes.update(code.strip().upper() for code in atc_map[candidate] if code.strip())

    if not codes and norm_name in _BUILTIN_BY_NORMALIZED:
        codes.update(_BUILTIN_BY_NORMALIZED[norm_name]["atc_codes"])

    return sorted(codes)


def _lookup_smiles(
    drug_name: str,
    norm_name: str,
    smiles_map: dict[str, str],
    norm_smiles_map: dict[str, str],
) -> str:
    """Resolve canonical SMILES from explicit mapping or curated clinical drug fallback."""
    raw_candidate = smiles_map.get(drug_name) or norm_smiles_map.get(norm_name)
    if raw_candidate:
        canon = _canonicalize_smiles(raw_candidate)
        if canon is not None:
            return canon

    builtin = _BUILTIN_BY_NORMALIZED.get(norm_name)
    if builtin is not None:
        return str(builtin["smiles"])

    return ""


def build_drug_catalog(
    ddi_df: pd.DataFrame,
    smiles_map: dict[str, str],
    atc_map: dict[str, list[str]],
) -> pd.DataFrame:
    """Build the canonical drug reference table with SMILES, ATC hierarchy prefixes, and degree."""
    drug_ids: dict[str, str] = {}
    degrees: dict[str, int] = {}

    has_id_a = "ddinter_id_a" in ddi_df.columns
    has_id_b = "ddinter_id_b" in ddi_df.columns

    for row in ddi_df.itertuples(index=False):
        drug_a = str(getattr(row, "drug_a")).strip()
        drug_b = str(getattr(row, "drug_b")).strip()
        id_a = str(getattr(row, "ddinter_id_a", "") or "").strip() if has_id_a else ""
        id_b = str(getattr(row, "ddinter_id_b", "") or "").strip() if has_id_b else ""

        degrees[drug_a] = degrees.get(drug_a, 0) + 1
        degrees[drug_b] = degrees.get(drug_b, 0) + 1

        if drug_a not in drug_ids or (not drug_ids[drug_a] and id_a):
            drug_ids[drug_a] = id_a
        if drug_b not in drug_ids or (not drug_ids[drug_b] and id_b):
            drug_ids[drug_b] = id_b

    norm_smiles_map = {
        normalize_drug_name(k): v for k, v in sorted(smiles_map.items()) if normalize_drug_name(k)
    }

    rows: list[dict[str, Any]] = []
    for drug_name in sorted(degrees):
        norm_name = normalize_drug_name(drug_name)
        smiles = _lookup_smiles(drug_name, norm_name, smiles_map, norm_smiles_map)
        atc_codes = _lookup_atc_codes(norm_name, atc_map)
        atc_l3 = sorted({code[:4] for code in atc_codes if len(code) >= 4})
        atc_l4 = sorted({code[:5] for code in atc_codes if len(code) >= 5})

        rows.append(
            {
                "drug_name": drug_name,
                "normalized_name": norm_name,
                "ddinter_id": drug_ids.get(drug_name, ""),
                "smiles": smiles,
                "atc_codes": "|".join(atc_codes),
                "atc_l3": "|".join(atc_l3),
                "atc_l4": "|".join(atc_l4),
                "degree": int(degrees[drug_name]),
            }
        )

    columns = [
        "drug_name",
        "normalized_name",
        "ddinter_id",
        "smiles",
        "atc_codes",
        "atc_l3",
        "atc_l4",
        "degree",
    ]
    return pd.DataFrame(rows, columns=columns)
