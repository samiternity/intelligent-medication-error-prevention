"""Full-regimen ATC safer-alternative recommender with therapeutic bridge support."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src.catalog import (
    _INN_USAN_ALIASES,
    WITHDRAWN_OR_OBSOLETE_DRUGS,
    get_drug_route,
    get_therapeutic_disruption_rank,
)
from src.guardrails import DEFAULT_ATC_CLASS_DESCRIPTIONS, check_atc_duplicates

MAJOR_DDI_RISK_THRESHOLD: float = 0.55

_ACETAMINOPHEN_BRIDGE_NOTE: str = (
    "Therapeutic analgesic substitute (paracetamol); monitor total daily dose "
    "<= 2–3 g/day when co-prescribed with warfarin."
)

ANALGESIC_FALLBACK_BRIDGE: dict[str, list[tuple[str, str]]] = {
    "N02BA": [
        ("Acetaminophen", _ACETAMINOPHEN_BRIDGE_NOTE),
        (
            "Celecoxib",
            "Selective COX-2 inhibitor substitute; lower antiplatelet and GI bleeding risk than salicylates.",
        ),
        (
            "Meloxicam",
            "Preferential COX-2 oxicam NSAID substitute; verify bleeding and renal risk.",
        ),
    ],
    "B01AC06": [
        ("Acetaminophen", _ACETAMINOPHEN_BRIDGE_NOTE),
        (
            "Celecoxib",
            "Selective COX-2 inhibitor substitute for analgesic indications; not an antiplatelet replacement.",
        ),
        (
            "Meloxicam",
            "Preferential COX-2 oxicam NSAID substitute for analgesic indications; monitor bleeding risk.",
        ),
    ],
    "M01AE": [
        ("Acetaminophen", _ACETAMINOPHEN_BRIDGE_NOTE),
        (
            "Celecoxib",
            "Selective COX-2 inhibitor substitute (coxib); distinct ATC Level-4 subclass from propionic acid NSAIDs.",
        ),
        (
            "Meloxicam",
            "Oxicam NSAID substitute; distinct ATC Level-4 subclass; avoid concurrent NSAID duplication.",
        ),
    ],
    "M01AB": [
        ("Acetaminophen", _ACETAMINOPHEN_BRIDGE_NOTE),
        (
            "Celecoxib",
            "Selective COX-2 inhibitor substitute (coxib); lower GI bleeding profile than acetic acid NSAIDs.",
        ),
        (
            "Meloxicam",
            "Preferential COX-2 oxicam NSAID substitute; evaluate GI and renal risk.",
        ),
    ],
    "M01AC": [
        ("Acetaminophen", _ACETAMINOPHEN_BRIDGE_NOTE),
        (
            "Celecoxib",
            "Selective COX-2 inhibitor substitute (coxib); distinct ATC Level-4 subclass from oxicams.",
        ),
    ],
    "M01AH": [
        ("Acetaminophen", _ACETAMINOPHEN_BRIDGE_NOTE),
        (
            "Meloxicam",
            "Preferential COX-2 oxicam NSAID substitute; evaluate cardiovascular and GI risk.",
        ),
    ],
}


@dataclass(frozen=True)
class PairRiskPrediction:
    """Order-invariant DDI risk prediction for an unordered drug pair."""

    drug_a: str
    drug_b: str
    ddi_prob: float
    severity_probs: tuple[float, float, float]
    severity_label: str
    risk_index: float


@dataclass(frozen=True)
class AlternativeRecommendation:
    """Ranked intra-class or therapeutic-bridge replacement evaluated across a full Regimen."""

    original_drug: str
    candidate_drug: str
    shared_atc_code: str
    match_level: str
    original_regimen_max_risk: float
    new_regimen_max_risk: float
    original_regimen_mean_risk: float
    new_regimen_mean_risk: float
    delta_max_risk: float
    delta_mean_risk: float
    introduces_atc_duplicate: bool
    introduces_major_ddi: bool
    clinical_note: str
    therapeutic_priority_rank: int = 2


PairScorer = Callable[[str, str], PairRiskPrediction]


def _canonical_pair(drug_a: str, drug_b: str) -> tuple[str, str]:
    """Return an unordered drug pair in deterministic canonical order."""
    if (drug_a.lower(), drug_a) <= (drug_b.lower(), drug_b):
        return (drug_a, drug_b)
    return (drug_b, drug_a)


def _extract_prefixes(codes: list[str], length: int) -> set[str]:
    """Extract normalized uppercase ATC prefixes of exact length `length`."""
    return {
        cleaned[:length]
        for code in codes
        if len(cleaned := code.strip().upper()) >= length
    }


def _normalize_catalog(
    catalog_atc: dict[str, list[str]],
) -> tuple[dict[str, str], dict[str, list[str]]]:
    """Build case-insensitive canonical-name and normalized-ATC-code lookups."""
    canonical_by_key: dict[str, str] = {}
    codes_by_key: dict[str, list[str]] = {}
    for raw_name, raw_codes in catalog_atc.items():
        name = raw_name.strip()
        if not name:
            continue
        key = name.lower()
        normalized_codes = [c.strip().upper() for c in raw_codes if c and c.strip()]
        if key not in canonical_by_key:
            canonical_by_key[key] = name
            codes_by_key[key] = normalized_codes
        else:
            existing = set(codes_by_key[key])
            for code in normalized_codes:
                if code not in existing:
                    codes_by_key[key].append(code)
                    existing.add(code)
    return canonical_by_key, codes_by_key


def _pick_preferred_code(shared_codes: list[str]) -> str:
    """Choose the first code with a known clinical description, else lexicographically first."""
    return next(
        (code for code in shared_codes if code in DEFAULT_ATC_CLASS_DESCRIPTIONS),
        shared_codes[0],
    )


def find_atc_candidates(
    target_drug: str,
    catalog_atc: dict[str, list[str]],
    exclude_drugs: set[str],
    max_candidates: int = 25,
    catalog_routes: dict[str, str] | None = None,
) -> list[tuple[str, str, str, str]]:
    """Discover intra-class ATC Level-4/Level-3 and analgesic bridge substitute candidates.

    Args:
        target_drug: Offending medication being considered for replacement.
        catalog_atc: Mapping from catalog drug name to list of WHO ATC codes.
        exclude_drugs: Drug names already present in the regimen (or otherwise disallowed).
        max_candidates: Maximum number of candidates to return.

    Returns:
        List of `(candidate_drug, shared_atc_code, match_level, note)` tuples where
        `match_level` is `"ATC-L4"`, `"ATC-L3"`, or `"Therapeutic-Bridge"`.
    """
    if max_candidates <= 0:
        return []

    canonical_by_key, codes_by_key = _normalize_catalog(catalog_atc)
    target_key = target_drug.strip().lower()
    target_codes = codes_by_key.get(target_key, [])
    if not target_codes:
        return []

    excluded_keys = {name.strip().lower() for name in exclude_drugs if name.strip()}
    excluded_keys.add(target_key)
    # Also exclude INN/USAN synonyms of target and regimen drugs (e.g. Aspirin <-> Acetylsalicylic acid)
    synonym_excludes: set[str] = set()
    for key in excluded_keys:
        for alias in _INN_USAN_ALIASES.get(key, ()):
            synonym_excludes.add(alias.strip().lower())
    excluded_keys |= synonym_excludes

    normalized_routes = (
        {k.strip().lower(): v.strip().lower() for k, v in catalog_routes.items()}
        if catalog_routes
        else {}
    )
    target_route = normalized_routes.get(
        target_key, get_drug_route(canonical_by_key.get(target_key, target_drug), target_codes)
    )

    def _route_compatible(cand_key: str) -> bool:
        cand_name = canonical_by_key.get(cand_key, cand_key)
        cand_route = normalized_routes.get(
            cand_key, get_drug_route(cand_name, codes_by_key.get(cand_key, []))
        )
        return cand_route == target_route

    target_l4 = _extract_prefixes(target_codes, 5)
    target_l3 = _extract_prefixes(target_codes, 4)

    sorted_keys = sorted(canonical_by_key.keys())
    seen_keys: set[str] = set()
    l4_candidates: list[tuple[str, str, str, str]] = []
    l3_candidates: list[tuple[str, str, str, str]] = []
    bridge_candidates: list[tuple[str, str, str, str]] = []

    # 1. Exact ATC Level-4 (5-char chemical subgroup) substitutes
    seen_canonical_groups: set[str] = set()

    def _synonym_group_key(name_key: str) -> str:
        aliases = _INN_USAN_ALIASES.get(name_key, ())
        return min([name_key, *(a.strip().lower() for a in aliases)])

    for cand_key in sorted_keys:
        if (
            cand_key in excluded_keys
            or cand_key in WITHDRAWN_OR_OBSOLETE_DRUGS
            or not _route_compatible(cand_key)
        ):
            continue
        group_key = _synonym_group_key(cand_key)
        if group_key in seen_canonical_groups:
            continue
        shared_l4 = sorted(target_l4 & _extract_prefixes(codes_by_key[cand_key], 5))
        if shared_l4:
            code = _pick_preferred_code(shared_l4)
            desc = DEFAULT_ATC_CLASS_DESCRIPTIONS.get(code, f"ATC Level-4 subgroup {code}")
            note = f"Intra-class ATC Level-4 substitute ({code}: {desc})."
            l4_candidates.append((canonical_by_key[cand_key], code, "ATC-L4", note))
            seen_keys.add(cand_key)
            seen_canonical_groups.add(group_key)

    # 2. Fallback to ATC Level-3 (4-char pharmacological subgroup) if < 3 L4 candidates,
    # blocking clinically incompatible Level-3 groups (e.g. B01A anticoagulants vs antiplatelets,
    # C01B antiarrhythmics across Vaughn-Williams classes, J02A/P02C)
    _BLOCKED_L3_FALLBACKS = frozenset({"B01A", "C01B", "J02A", "P02C"})
    if len(l4_candidates) < 3:
        for cand_key in sorted_keys:
            if (
                cand_key in excluded_keys
                or cand_key in seen_keys
                or cand_key in WITHDRAWN_OR_OBSOLETE_DRUGS
                or not _route_compatible(cand_key)
            ):
                continue
            group_key = _synonym_group_key(cand_key)
            if group_key in seen_canonical_groups:
                continue
            shared_l3 = sorted(
                (target_l3 & _extract_prefixes(codes_by_key[cand_key], 4)) - _BLOCKED_L3_FALLBACKS
            )
            if shared_l3:
                code = _pick_preferred_code(shared_l3)
                desc = DEFAULT_ATC_CLASS_DESCRIPTIONS.get(code, f"ATC Level-3 subgroup {code}")
                note = f"Pharmacological ATC Level-3 substitute ({code}: {desc})."
                l3_candidates.append((canonical_by_key[cand_key], code, "ATC-L3", note))
                seen_keys.add(cand_key)
                seen_canonical_groups.add(group_key)

    # 3. Clinical analgesic therapeutic bridge for NSAIDs and salicylates
    bridge_notes_by_key: dict[str, str] = {}
    matched_prefixes = [
        prefix
        for prefix in sorted(ANALGESIC_FALLBACK_BRIDGE.keys())
        if any(code.startswith(prefix) for code in target_codes)
    ]
    for prefix in matched_prefixes:
        for bridge_drug, bridge_note in ANALGESIC_FALLBACK_BRIDGE[prefix]:
            bridge_key = bridge_drug.strip().lower()
            if bridge_key in excluded_keys or bridge_key not in canonical_by_key:
                continue
            bridge_notes_by_key.setdefault(bridge_key, bridge_note)
            if bridge_key in seen_keys:
                continue
            cand_codes = codes_by_key[bridge_key]
            shared_code = cand_codes[0] if cand_codes else prefix
            bridge_candidates.append(
                (canonical_by_key[bridge_key], shared_code, "Therapeutic-Bridge", bridge_note)
            )
            seen_keys.add(bridge_key)

    # Preserve curated clinical bridge notes even when a drug already matched via ATC-L3/L4
    if bridge_notes_by_key:
        l4_candidates = [
            (
                cand,
                code,
                level,
                bridge_notes_by_key.get(cand.lower(), note),
            )
            for cand, code, level, note in l4_candidates
        ]
        l3_candidates = [
            (
                cand,
                code,
                level,
                bridge_notes_by_key.get(cand.lower(), note),
            )
            for cand, code, level, note in l3_candidates
        ]

    # Preserve bridge substitutes even when truncating large ATC classes to max_candidates
    atc_candidates = l4_candidates + l3_candidates
    if len(atc_candidates) + len(bridge_candidates) <= max_candidates:
        return atc_candidates + bridge_candidates

    kept_bridge = bridge_candidates[:max_candidates]
    remaining_slots = max_candidates - len(kept_bridge)
    return atc_candidates[:remaining_slots] + kept_bridge


def recommend_safer_alternatives(
    regimen: list[str],
    target_drug: str,
    pair_scorer: PairScorer,
    catalog_atc: dict[str, list[str]],
    top_k: int = 3,
    max_candidates: int = 25,
) -> list[AlternativeRecommendation]:
    """Recommend safer ATC substitutes by re-scoring every pair in the full Regimen.

    Args:
        regimen: Current prescribed medications (unordered set of 2-5 drugs).
        target_drug: Offending medication to substitute out of the regimen.
        pair_scorer: Callable scoring any unordered drug pair into a `PairRiskPrediction`.
        catalog_atc: Mapping from catalog drug name to list of WHO ATC codes.
        top_k: Number of top-ranked alternatives to return.
        max_candidates: Maximum number of ATC/bridge candidates to evaluate.

    Returns:
        Top `top_k` `AlternativeRecommendation` instances ranked by safety criteria:
        avoiding Major DDI, avoiding ATC duplication, lowest new regimen max risk,
        lowest new regimen mean risk, and deterministic alphabetical tie-breaking.

    Raises:
        ValueError: If `target_drug` is not present in `regimen`.
    """
    unique_regimen: list[str] = []
    seen_regimen_keys: set[str] = set()
    resolved_target: str | None = None
    target_key = target_drug.strip().lower()

    for raw_drug in regimen:
        cleaned = raw_drug.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key == target_key and resolved_target is None:
            resolved_target = cleaned
        if key not in seen_regimen_keys:
            seen_regimen_keys.add(key)
            unique_regimen.append(cleaned)

    if resolved_target is None:
        raise ValueError(f"Target drug {target_drug!r} is not in regimen {regimen!r}.")

    if len(unique_regimen) < 2 or top_k <= 0:
        return []

    # Sort canonically for strict invariance to input regimen order
    ordered_regimen = sorted(unique_regimen, key=lambda name: (name.lower(), name))
    pair_cache: dict[tuple[str, str], PairRiskPrediction] = {}

    def _score_cached(drug_a: str, drug_b: str) -> PairRiskPrediction:
        canon_a, canon_b = _canonical_pair(drug_a, drug_b)
        cache_key = (canon_a.lower(), canon_b.lower())
        cached = pair_cache.get(cache_key)
        if cached is not None:
            return cached
        pred = pair_scorer(canon_a, canon_b)
        pair_cache[cache_key] = pred
        return pred

    # Evaluate baseline risk across all unordered pairs in the original regimen
    original_risks: list[float] = []
    for i in range(len(ordered_regimen)):
        for j in range(i + 1, len(ordered_regimen)):
            pred = _score_cached(ordered_regimen[i], ordered_regimen[j])
            original_risks.append(float(pred.risk_index))

    original_max_risk = max(original_risks)
    original_mean_risk = sum(original_risks) / len(original_risks)

    _, codes_by_key = _normalize_catalog(catalog_atc)
    target_priority_rank = get_therapeutic_disruption_rank(codes_by_key.get(target_key, []))

    existing_l4_dups = [
        alert
        for alert in check_atc_duplicates(ordered_regimen, catalog_atc)
        if alert.level == 4
        and (alert.drug_a.lower() == target_key or alert.drug_b.lower() == target_key)
    ]

    candidates = find_atc_candidates(
        target_drug=resolved_target,
        catalog_atc=catalog_atc,
        exclude_drugs=set(ordered_regimen),
        max_candidates=max_candidates,
    )

    recommendations: list[AlternativeRecommendation] = []
    for cand_drug, shared_code, match_level, base_note in candidates:
        cand_key = cand_drug.lower()
        new_regimen = [
            cand_drug if drug.lower() == target_key else drug
            for drug in ordered_regimen
        ]

        new_risks: list[float] = []
        major_partners: list[str] = []
        for i in range(len(new_regimen)):
            for j in range(i + 1, len(new_regimen)):
                drug_u, drug_v = new_regimen[i], new_regimen[j]
                pred = _score_cached(drug_u, drug_v)
                risk_val = float(pred.risk_index)
                new_risks.append(risk_val)

                involves_cand = drug_u.lower() == cand_key or drug_v.lower() == cand_key
                if (
                    involves_cand
                    and pred.severity_label == "Major"
                    and risk_val >= MAJOR_DDI_RISK_THRESHOLD
                ):
                    partner = drug_v if drug_u.lower() == cand_key else drug_u
                    major_partners.append(partner)

        new_max_risk = max(new_risks)
        new_mean_risk = sum(new_risks) / len(new_risks)
        delta_max_risk = original_max_risk - new_max_risk
        delta_mean_risk = original_mean_risk - new_mean_risk

        # Check whether B' introduces an ATC duplicate with any co-prescribed drug
        new_dup_alerts = check_atc_duplicates(new_regimen, catalog_atc)
        cand_dups = [
            alert
            for alert in new_dup_alerts
            if alert.drug_a.lower() == cand_key or alert.drug_b.lower() == cand_key
        ]
        introduces_atc_duplicate = len(cand_dups) > 0
        introduces_major_ddi = len(major_partners) > 0

        note_parts = [base_note]
        if introduces_major_ddi:
            partners_str = ", ".join(sorted(set(major_partners)))
            note_parts.append(f"Warning: introduces Major DDI risk with {partners_str}.")
        if introduces_atc_duplicate:
            dup = cand_dups[0]
            other = dup.drug_b if dup.drug_a.lower() == cand_key else dup.drug_a
            note_parts.append(
                f"Warning: duplicates ATC class {dup.shared_code} with {other}."
            )

        recommendations.append(
            AlternativeRecommendation(
                original_drug=resolved_target,
                candidate_drug=cand_drug,
                shared_atc_code=shared_code,
                match_level=match_level,
                original_regimen_max_risk=float(original_max_risk),
                new_regimen_max_risk=float(new_max_risk),
                original_regimen_mean_risk=float(original_mean_risk),
                new_regimen_mean_risk=float(new_mean_risk),
                delta_max_risk=float(delta_max_risk),
                delta_mean_risk=float(delta_mean_risk),
                introduces_atc_duplicate=introduces_atc_duplicate,
                introduces_major_ddi=introduces_major_ddi,
                clinical_note=" ".join(note_parts),
                therapeutic_priority_rank=target_priority_rank,
            )
        )

    # When target_drug is already in an exact ATC Level-4 duplicate (e.g. Lisinopril + Enalapril)
    # and every candidate still duplicates that class, suppress swaps (advise discontinuing duplicate).
    if existing_l4_dups and all(rec.introduces_atc_duplicate for rec in recommendations):
        return []

    recommendations.sort(
        key=lambda rec: (
            rec.introduces_major_ddi,
            rec.introduces_atc_duplicate,
            round(rec.new_regimen_max_risk, 9),
            round(rec.new_regimen_mean_risk, 9),
            rec.candidate_drug.lower(),
            rec.candidate_drug,
        )
    )
    return recommendations[:top_k]
