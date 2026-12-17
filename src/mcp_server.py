"""Model Context Protocol (MCP) server exposing SafeMix clinical safety tools."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from rdkit import Chem

try:
    from mcp.server.fastmcp import FastMCP as _MCPServer
except ModuleNotFoundError:  # mcp >= 2.0 renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as _MCPServer  # type: ignore[no-redef]

from src.catalog import GENERIC_TO_BRANDS, resolve_free_text_drugs
from src.inference import (
    MODEL_MODE_HYBRID,
    IMEPInferenceEngine,
    RegimenScreeningResult,
)
from src.recommender import AlternativeRecommendation

SERVER_NAME: str = "safemix-clinical-safety"
mcp = _MCPServer(SERVER_NAME)

_ENGINE: IMEPInferenceEngine | None = None


def get_engine() -> IMEPInferenceEngine:
    """Return the lazy-loaded cached IMEPInferenceEngine singleton."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = IMEPInferenceEngine()
    return _ENGINE


def _compute_traffic_light(result: RegimenScreeningResult) -> str:
    """Derive a clinical traffic-light status ('danger', 'caution', or 'safe')."""
    for pair in result.pair_analyses:
        if (
            pair.severity_label == "Major"
            or pair.known_ddinter_severity == "Major"
            or pair.risk_index >= 0.55
        ):
            return "danger"
    for alert in result.guardrails.stacking_alerts:
        if alert.severity in ("Major", "High"):
            return "danger"

    for pair in result.pair_analyses:
        if (
            pair.severity_label == "Moderate"
            or pair.known_ddinter_severity == "Moderate"
            or pair.risk_index >= 0.35
        ):
            return "caution"
    if (
        result.guardrails.atc_duplicates
        or result.guardrails.lasa_alerts
        or result.guardrails.stacking_alerts
    ):
        return "caution"
    return "safe"


def _serialize_recommendation(rec: AlternativeRecommendation) -> dict[str, Any]:
    """Convert an AlternativeRecommendation dataclass into a JSON-serializable dict."""
    return {
        "target_drug": rec.original_drug,
        "candidate_drug": rec.candidate_drug,
        "before_risk": round(float(rec.original_regimen_max_risk), 6),
        "after_risk": round(float(rec.new_regimen_max_risk), 6),
        "delta_risk": round(float(rec.delta_max_risk), 6),
        "shared_atc_code": rec.shared_atc_code,
        "match_level": rec.match_level,
        "clinical_note": rec.clinical_note,
    }


def _flatten_recommendations(
    recommendations: dict[str, list[AlternativeRecommendation]],
) -> list[dict[str, Any]]:
    """Flatten and deterministically rank safer swap recommendations across targets."""
    all_recs: list[AlternativeRecommendation] = []
    for target in sorted(recommendations.keys(), key=lambda name: (name.lower(), name)):
        all_recs.extend(recommendations[target])
    all_recs.sort(
        key=lambda r: (
            r.therapeutic_priority_rank,
            -round(float(r.delta_max_risk), 6),
            round(float(r.new_regimen_max_risk), 6),
            r.original_drug.lower(),
            r.candidate_drug.lower(),
        )
    )
    return [_serialize_recommendation(rec) for rec in all_recs]


def _extract_top_positive_atoms(
    smiles: str,
    atom_weights: dict[int, float],
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Extract top positively-attributed atoms with element symbols from RDKit SMILES."""
    mol = Chem.MolFromSmiles(smiles)
    positive_items = [
        (int(idx), float(weight))
        for idx, weight in atom_weights.items()
        if float(weight) > 0.0
    ]
    positive_items.sort(key=lambda item: (-round(item[1], 9), item[0]))

    top_atoms: list[dict[str, Any]] = []
    for atom_idx, weight in positive_items[:top_k]:
        symbol = (
            mol.GetAtomWithIdx(atom_idx).GetSymbol()
            if mol is not None and 0 <= atom_idx < mol.GetNumAtoms()
            else "?"
        )
        top_atoms.append(
            {
                "atom_index": atom_idx,
                "symbol": symbol,
                "weight": round(weight, 6),
            }
        )
    return top_atoms


@mcp.tool()
def screen_prescription(
    drugs: list[str],
    model_mode: str = MODEL_MODE_HYBRID,
) -> dict[str, Any]:
    """Screen a 2-5 drug prescription for DDIs, ATC duplicates, LASA alerts, and safer swaps."""
    t0 = time.perf_counter()
    engine = get_engine()
    matched, unmatched = resolve_free_text_drugs(drugs, engine.available_drugs())

    if len(matched) < 2 or len(matched) > 5:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "error",
            "error": (
                f"Expected 2 to 5 recognized drugs in prescription, resolved {len(matched)}."
            ),
            "matched_drugs": matched,
            "unmatched_drugs": unmatched,
            "traffic_light": "safe",
            "max_risk_index": 0.0,
            "pairs": [],
            "guardrails": {
                "atc_duplicates": [],
                "lasa_alerts": [],
                "stacking_alerts": [],
            },
            "recommendations": [],
            "elapsed_ms": round(float(elapsed_ms), 2),
        }

    try:
        result = engine.screen_regimen(matched, model_mode=model_mode)
    except ValueError as exc:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "error",
            "error": str(exc),
            "matched_drugs": matched,
            "unmatched_drugs": unmatched,
            "traffic_light": "safe",
            "max_risk_index": 0.0,
            "pairs": [],
            "guardrails": {
                "atc_duplicates": [],
                "lasa_alerts": [],
                "stacking_alerts": [],
            },
            "recommendations": [],
            "elapsed_ms": round(float(elapsed_ms), 2),
        }

    pairs_payload = [
        {
            "drug_a": pair.drug_a,
            "drug_b": pair.drug_b,
            "severity_label": pair.severity_label,
            "known_ddinter_severity": pair.known_ddinter_severity,
            "risk_index": round(float(pair.risk_index), 6),
            "ddi_prob": round(float(pair.ddi_prob), 6),
            "regime_badge": pair.regime_badge,
            "clinical_mechanism": pair.clinical_mechanism,
        }
        for pair in result.pair_analyses
    ]

    guardrails_payload = {
        "atc_duplicates": [
            {
                "drug_a": dup.drug_a,
                "drug_b": dup.drug_b,
                "shared_code": dup.shared_code,
                "level": int(dup.level),
                "class_description": dup.class_description,
                "severity": dup.severity,
            }
            for dup in result.guardrails.atc_duplicates
        ],
        "lasa_alerts": [
            {
                "drug_a": alert.drug_a,
                "drug_b": alert.drug_b,
                "ismp_listed": bool(alert.ismp_listed),
                "phonetic_match": bool(alert.phonetic_match),
                "levenshtein_similarity": round(float(alert.levenshtein_similarity), 4),
                "composite_score": round(float(alert.composite_score), 4),
                "risk_tier": alert.risk_tier,
                "note": alert.note,
            }
            for alert in result.guardrails.lasa_alerts
        ],
        "stacking_alerts": [
            {
                "rule_id": alert.rule_id,
                "title": alert.title,
                "drugs": list(alert.drugs),
                "severity": alert.severity,
                "mechanism": alert.mechanism,
            }
            for alert in result.guardrails.stacking_alerts
        ],
    }

    max_risk = max((float(p.risk_index) for p in result.pair_analyses), default=0.0)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "matched_drugs": list(result.drugs),
        "unmatched_drugs": unmatched,
        "traffic_light": _compute_traffic_light(result),
        "max_risk_index": round(max_risk, 6),
        "pairs": pairs_payload,
        "guardrails": guardrails_payload,
        "recommendations": _flatten_recommendations(result.recommendations),
        "elapsed_ms": round(float(elapsed_ms), 2),
    }


@mcp.tool()
def explain_drug_pair_chemistry(
    drug_a: str,
    drug_b: str,
    method: str = "shap",
) -> dict[str, Any]:
    """Explain the molecular substructures driving an interaction between two drugs."""
    engine = get_engine()
    available = engine.available_drugs()
    matched_a, _ = resolve_free_text_drugs([drug_a], available)
    matched_b, _ = resolve_free_text_drugs([drug_b], available)

    if not matched_a or not matched_b:
        missing = [name for name, hits in ((drug_a, matched_a), (drug_b, matched_b)) if not hits]
        return {
            "status": "error",
            "error": f"Could not resolve drug name(s): {', '.join(missing)}.",
            "drug_a": matched_a[0] if matched_a else drug_a,
            "drug_b": matched_b[0] if matched_b else drug_b,
            "method": method,
            "smiles_a": None,
            "smiles_b": None,
            "top_positive_atoms_a": [],
            "top_positive_atoms_b": [],
            "summary": "Unable to generate chemistry explanation due to unrecognized drug name(s).",
        }

    resolved_a = matched_a[0]
    resolved_b = matched_b[0]
    try:
        explanation = engine.explain_pair(resolved_a, resolved_b, method=method)
    except ValueError as exc:
        return {
            "status": "error",
            "error": str(exc),
            "drug_a": resolved_a,
            "drug_b": resolved_b,
            "method": method,
            "smiles_a": None,
            "smiles_b": None,
            "top_positive_atoms_a": [],
            "top_positive_atoms_b": [],
            "summary": str(exc),
        }

    top_atoms_a = _extract_top_positive_atoms(
        explanation.drug_a.canonical_smiles,
        explanation.drug_a.atom_weights,
    )
    top_atoms_b = _extract_top_positive_atoms(
        explanation.drug_b.canonical_smiles,
        explanation.drug_b.atom_weights,
    )

    summary = (
        f"Substructure attribution for {explanation.drug_a.drug_name} + "
        f"{explanation.drug_b.drug_name} via {explanation.method}: "
        f"{len(top_atoms_a)} highlighted atoms on {explanation.drug_a.drug_name} and "
        f"{len(top_atoms_b)} highlighted atoms on {explanation.drug_b.drug_name}."
    )

    return {
        "status": "ok",
        "drug_a": explanation.drug_a.drug_name,
        "drug_b": explanation.drug_b.drug_name,
        "method": explanation.method,
        "smiles_a": explanation.drug_a.canonical_smiles,
        "smiles_b": explanation.drug_b.canonical_smiles,
        "top_positive_atoms_a": top_atoms_a,
        "top_positive_atoms_b": top_atoms_b,
        "summary": summary,
    }


@mcp.tool()
def recommend_safer_swaps(drugs: list[str]) -> dict[str, Any]:
    """Screen a prescription and return ranked, strictly-safer, route-matched drug swaps."""
    t0 = time.perf_counter()
    engine = get_engine()
    matched, unmatched = resolve_free_text_drugs(drugs, engine.available_drugs())

    if len(matched) < 2 or len(matched) > 5:
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "status": "error",
            "error": (
                f"Expected 2 to 5 recognized drugs to compute safer swaps, resolved {len(matched)}."
            ),
            "matched_drugs": matched,
            "unmatched_drugs": unmatched,
            "swaps": [],
            "elapsed_ms": round(float(elapsed_ms), 2),
        }

    result = engine.screen_regimen(matched, compute_recommendations=True)
    swaps = _flatten_recommendations(result.recommendations)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "status": "ok",
        "matched_drugs": list(result.drugs),
        "unmatched_drugs": unmatched,
        "swaps": swaps,
        "elapsed_ms": round(float(elapsed_ms), 2),
    }


@mcp.tool()
def resolve_medicine_name(query: str) -> dict[str, Any]:
    """Resolve a brand name, generic name, or typo to its canonical catalog entry and ATC codes."""
    engine = get_engine()
    cleaned = query.strip()
    if not cleaned:
        return {
            "status": "not_found",
            "query": query,
            "resolved": False,
            "canonical_name": None,
            "canonical_smiles": None,
            "atc_codes": [],
            "brand_aliases": [],
            "split": None,
        }

    matched, _ = resolve_free_text_drugs([cleaned], engine.available_drugs())
    if not matched:
        return {
            "status": "not_found",
            "query": query,
            "resolved": False,
            "canonical_name": None,
            "canonical_smiles": None,
            "atc_codes": [],
            "brand_aliases": [],
            "split": None,
        }

    badge = engine.get_drug_badge(matched[0])
    brand_aliases = list(GENERIC_TO_BRANDS.get(badge.drug_name.lower(), ()))
    return {
        "status": "ok",
        "query": query,
        "resolved": True,
        "canonical_name": badge.drug_name,
        "canonical_smiles": badge.canonical_smiles,
        "atc_codes": list(badge.atc_codes),
        "brand_aliases": brand_aliases,
        "split": badge.split,
    }


MCP_TOOL_CATALOG: list[dict[str, str]] = [
    {
        "name": "screen_prescription",
        "description": (
            "Screen a 2-5 drug regimen for pairwise DDIs, ATC duplicate therapy, "
            "ISMP LASA name-confusion alerts, stacking risks, and safer intra-class swaps."
        ),
        "example_args": json.dumps({"drugs": ["Warfarin", "Loprin"]}, indent=2),
    },
    {
        "name": "explain_drug_pair_chemistry",
        "description": (
            "Compute canonical SMILES and atom-level RDKit substructure attributions "
            "(TreeSHAP or GATv2 attention) for an interacting drug pair."
        ),
        "example_args": json.dumps(
            {"drug_a": "Warfarin", "drug_b": "Aspirin", "method": "shap"},
            indent=2,
        ),
    },
    {
        "name": "recommend_safer_swaps",
        "description": (
            "Return ranked, strictly-safer, route-matched ATC or therapeutic-bridge "
            "substitutes evaluated across the full medication regimen."
        ),
        "example_args": json.dumps({"drugs": ["Warfarin", "Aspirin"]}, indent=2),
    },
    {
        "name": "resolve_medicine_name",
        "description": (
            "Resolve a brand name (e.g., Panadol, Loprin), generic name, or typo "
            "to its canonical catalog name, known brand aliases, SMILES, and WHO ATC codes."
        ),
        "example_args": json.dumps({"query": "Panadol"}, indent=2),
    },
]


def get_mcp_client_config_json(repo_root: str | Path) -> str:
    """Return a copyable mcp_config.json snippet pointing to this SafeMix MCP server."""
    resolved_root = str(Path(repo_root).expanduser().resolve())
    config: dict[str, Any] = {
        "mcpServers": {
            SERVER_NAME: {
                "command": "uv",
                "args": [
                    "--directory",
                    resolved_root,
                    "run",
                    "python",
                    "-m",
                    "src.mcp_server",
                ],
            }
        }
    }
    return json.dumps(config, indent=2)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to launch the SafeMix MCP server over stdio or streamable-http."""
    parser = argparse.ArgumentParser(
        description="Run the SafeMix Clinical Safety MCP server."
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport protocol (default: stdio).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8080,
        help="Port for streamable-http transport (default: 8080).",
    )
    args = parser.parse_args(argv)

    if args.transport == "streamable-http":
        if hasattr(mcp, "settings") and hasattr(mcp.settings, "port"):
            mcp.settings.port = args.port
            mcp.run(transport="streamable-http")
        else:
            mcp.run(transport="streamable-http", port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
