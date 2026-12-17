"""Model Context Protocol (MCP) server exposing SafeMix clinical safety and OAuth-synced tools."""

from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import uvicorn
from rdkit import Chem
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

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
from src.storage import SafeMixStore

SERVER_NAME: str = "safemix-clinical-safety"
OAUTH_SCOPES_SUPPORTED: list[str] = ["read:profile", "write:medicines"]
OAUTH_TOKEN_EXPIRES_IN: int = 2592000  # 30 days in seconds
mcp = _MCPServer(SERVER_NAME)

_ENGINE: IMEPInferenceEngine | None = None
_STORE: SafeMixStore | None = None


def get_engine() -> IMEPInferenceEngine:
    """Return the lazy-loaded cached IMEPInferenceEngine singleton."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = IMEPInferenceEngine()
    return _ENGINE


def get_store() -> SafeMixStore:
    """Return the lazy-loaded cached SafeMixStore singleton."""
    global _STORE
    if _STORE is None:
        _STORE = SafeMixStore(
            database_url=os.environ.get("DATABASE_URL"),
            session_secret=(
                os.environ.get("SESSION_SECRET")
                or os.environ.get("SAFEMIX_SESSION_SECRET")
            ),
        )
    return _STORE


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


def _unauthorized_payload() -> dict[str, Any]:
    """Return a standard JSON-serializable unauthorized response for synced MCP tools."""
    return {
        "status": "unauthorized",
        "error": "Invalid or expired SafeMix OAuth token.",
    }


def get_my_medicines(
    access_token: str,
    store: SafeMixStore | None = None,
) -> dict[str, Any]:
    """Fetch the authenticated SafeMix user's saved medicine cabinet."""
    active_store = store if store is not None else get_store()
    auth = active_store.verify_oauth_token(access_token)
    if auth is None:
        return _unauthorized_payload()

    user, _scope = auth
    saved = active_store.get_saved_medicines(user.id)
    return {
        "status": "ok",
        "user": user.display_name,
        "username": user.username,
        "saved_medicines": saved,
        "count": len(saved),
    }


@mcp.tool(name="get_my_medicines")
def _mcp_get_my_medicines(access_token: str) -> dict[str, Any]:
    """Fetch the authenticated SafeMix user's saved medicine cabinet."""
    return get_my_medicines(access_token=access_token)


def get_my_check_history(
    access_token: str,
    limit: int = 10,
    store: SafeMixStore | None = None,
) -> dict[str, Any]:
    """Fetch the authenticated SafeMix user's recent medication screening history."""
    active_store = store if store is not None else get_store()
    auth = active_store.verify_oauth_token(access_token)
    if auth is None:
        return _unauthorized_payload()

    user, _scope = auth
    safe_limit = max(1, min(int(limit), 100))
    entries = active_store.list_history(user.id, limit=safe_limit)
    history_payload = [
        {
            "drugs": list(entry.drugs),
            "max_risk": round(float(entry.max_risk), 6),
            "top_severity": entry.top_severity,
            "summary_text": entry.summary_text,
            "source": entry.source,
            "created_at": entry.created_at,
        }
        for entry in entries
    ]
    return {
        "status": "ok",
        "user": user.display_name,
        "username": user.username,
        "history": history_payload,
        "count": len(history_payload),
    }


@mcp.tool(name="get_my_check_history")
def _mcp_get_my_check_history(access_token: str, limit: int = 10) -> dict[str, Any]:
    """Fetch the authenticated SafeMix user's recent medication screening history."""
    return get_my_check_history(access_token=access_token, limit=limit)


def get_my_chat_memory(
    access_token: str,
    limit: int = 15,
    store: SafeMixStore | None = None,
) -> dict[str, Any]:
    """Fetch the authenticated SafeMix user's recent website chat messages for continuity."""
    active_store = store if store is not None else get_store()
    auth = active_store.verify_oauth_token(access_token)
    if auth is None:
        return _unauthorized_payload()

    user, _scope = auth
    safe_limit = max(1, min(int(limit), 100))
    messages = active_store.list_chat_messages(user.id, limit=safe_limit)
    messages_payload = [
        {
            "role": msg.role,
            "content": msg.content,
            "language": msg.language,
            "created_at": msg.created_at,
        }
        for msg in messages
    ]
    return {
        "status": "ok",
        "user": user.display_name,
        "username": user.username,
        "messages": messages_payload,
        "count": len(messages_payload),
    }


@mcp.tool(name="get_my_chat_memory")
def _mcp_get_my_chat_memory(access_token: str, limit: int = 15) -> dict[str, Any]:
    """Fetch the authenticated SafeMix user's recent website chat messages for continuity."""
    return get_my_chat_memory(access_token=access_token, limit=limit)


def save_my_medicines(
    access_token: str,
    drugs: list[str],
    store: SafeMixStore | None = None,
) -> dict[str, Any]:
    """Resolve and save up to 10 medicines to the authenticated SafeMix user's cabinet."""
    active_store = store if store is not None else get_store()
    auth = active_store.verify_oauth_token(access_token)
    if auth is None:
        return _unauthorized_payload()

    user, scope = auth
    granted_scopes = set(scope.split())
    if "write:medicines" not in granted_scopes:
        return {
            "status": "forbidden",
            "error": "SafeMix OAuth token lacks required 'write:medicines' scope.",
        }

    engine = get_engine()
    matched, unmatched = resolve_free_text_drugs(drugs, engine.available_drugs())
    saved = active_store.set_saved_medicines(user.id, matched[:10])
    return {
        "status": "ok",
        "user": user.display_name,
        "username": user.username,
        "saved_medicines": saved,
        "unmatched": unmatched,
        "count": len(saved),
    }


@mcp.tool(name="save_my_medicines")
def _mcp_save_my_medicines(access_token: str, drugs: list[str]) -> dict[str, Any]:
    """Resolve and save up to 10 medicines to the authenticated SafeMix user's cabinet."""
    return save_my_medicines(access_token=access_token, drugs=drugs)


MCP_TOOL_CATALOG: list[dict[str, str]] = [
    {
        "name": "screen_prescription",
        "category": "clinical",
        "description": (
            "Screen a 2-5 drug regimen for pairwise DDIs, ATC duplicate therapy, "
            "ISMP LASA name-confusion alerts, stacking risks, and safer intra-class swaps."
        ),
        "example_args": json.dumps({"drugs": ["Warfarin", "Loprin"]}, indent=2),
    },
    {
        "name": "explain_drug_pair_chemistry",
        "category": "clinical",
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
        "category": "clinical",
        "description": (
            "Return ranked, strictly-safer, route-matched ATC or therapeutic-bridge "
            "substitutes evaluated across the full medication regimen."
        ),
        "example_args": json.dumps({"drugs": ["Warfarin", "Aspirin"]}, indent=2),
    },
    {
        "name": "resolve_medicine_name",
        "category": "clinical",
        "description": (
            "Resolve a brand name (e.g., Panadol, Loprin), generic name, or typo "
            "to its canonical catalog name, known brand aliases, SMILES, and WHO ATC codes."
        ),
        "example_args": json.dumps({"query": "Panadol"}, indent=2),
    },
    {
        "name": "get_my_medicines",
        "category": "personal_sync",
        "description": (
            "Retrieve the authenticated user's saved SafeMix medicine cabinet "
            "using an OAuth 2.0 Bearer token."
        ),
        "example_args": json.dumps({"access_token": "smx_your_token_here"}, indent=2),
    },
    {
        "name": "get_my_check_history",
        "category": "personal_sync",
        "description": (
            "Retrieve the authenticated user's recent SafeMix prescription screening "
            "history entries."
        ),
        "example_args": json.dumps(
            {"access_token": "smx_your_token_here", "limit": 10},
            indent=2,
        ),
    },
    {
        "name": "get_my_chat_memory",
        "category": "personal_sync",
        "description": (
            "Retrieve the authenticated user's recent SafeMix website chat messages "
            "so external AI assistants share conversation continuity."
        ),
        "example_args": json.dumps(
            {"access_token": "smx_your_token_here", "limit": 15},
            indent=2,
        ),
    },
    {
        "name": "save_my_medicines",
        "category": "personal_sync",
        "description": (
            "Resolve drug names (including brand aliases) and update the authenticated "
            "user's saved SafeMix medicine cabinet (requires write:medicines scope)."
        ),
        "example_args": json.dumps(
            {"access_token": "smx_your_token_here", "drugs": ["Warfarin", "Panadol"]},
            indent=2,
        ),
    },
]

_MCP_REMOTE_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "screen_prescription",
        "description": (
            "Screen a 2-5 drug prescription for DDIs, ATC duplicates, LASA alerts, and safer swaps."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "drugs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "List of 2-5 drug generic or brand names.",
                },
                "model_mode": {
                    "type": "string",
                    "default": MODEL_MODE_HYBRID,
                    "description": "Inference mode (hybrid, tree, or gnn).",
                },
            },
            "required": ["drugs"],
        },
    },
    {
        "name": "explain_drug_pair_chemistry",
        "description": (
            "Explain the molecular substructures driving an interaction between two drugs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "drug_a": {"type": "string"},
                "drug_b": {"type": "string"},
                "method": {"type": "string", "default": "shap"},
            },
            "required": ["drug_a", "drug_b"],
        },
    },
    {
        "name": "recommend_safer_swaps",
        "description": (
            "Screen a prescription and return ranked, strictly-safer, route-matched drug swaps."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "drugs": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["drugs"],
        },
    },
    {
        "name": "resolve_medicine_name",
        "description": (
            "Resolve a brand name, generic name, or typo to its canonical catalog entry "
            "and ATC codes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "get_my_medicines",
        "description": "Fetch the authenticated SafeMix user's saved medicine cabinet.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "access_token": {
                    "type": "string",
                    "description": "Optional if Authorization: Bearer header is provided.",
                },
            },
        },
    },
    {
        "name": "get_my_check_history",
        "description": "Fetch the authenticated SafeMix user's recent medication screening history.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "access_token": {
                    "type": "string",
                    "description": "Optional if Authorization: Bearer header is provided.",
                },
                "limit": {"type": "integer", "default": 10},
            },
        },
    },
    {
        "name": "get_my_chat_memory",
        "description": "Fetch the authenticated SafeMix user's recent website chat messages.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "access_token": {
                    "type": "string",
                    "description": "Optional if Authorization: Bearer header is provided.",
                },
                "limit": {"type": "integer", "default": 15},
            },
        },
    },
    {
        "name": "save_my_medicines",
        "description": (
            "Resolve and save up to 10 medicines to the authenticated SafeMix user's cabinet."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "access_token": {
                    "type": "string",
                    "description": "Optional if Authorization: Bearer header is provided.",
                },
                "drugs": {
                    "type": "array",
                    "items": {"type": "string"},
                },
            },
            "required": ["drugs"],
        },
    },
]


def _render_oauth_authorize_html(
    *,
    client_name: str,
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    code_challenge_method: str,
    state: str,
    scope: str,
    error_message: str | None = None,
) -> str:
    """Render an accessible, HTML-escaped SafeMix OAuth 2.0 sign-in and consent form."""
    esc = lambda value: html.escape(value, quote=True)  # noqa: E731
    error_banner = (
        f'<div class="error" role="alert">{esc(error_message)}</div>'
        if error_message
        else ""
    )
    return (
        "<!DOCTYPE html>"
        '<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        "<title>Authorize SafeMix Connector</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
        "background:#f8fafc;color:#0f172a;margin:0;padding:24px;line-height:1.5;}"
        ".card{max-width:440px;margin:32px auto;background:#ffffff;border:1px solid #e2e8f0;"
        "border-radius:12px;padding:24px;box-shadow:0 4px 16px rgba(15,23,42,0.06);}"
        "h1{font-size:1.35rem;margin:0 0 8px 0;color:#0f172a;}"
        ".subtitle{font-size:0.95rem;color:#475569;margin:0 0 16px 0;}"
        ".scopes{background:#f1f5f9;border-radius:8px;padding:12px 14px;font-size:0.9rem;margin-bottom:16px;}"
        "label{display:block;font-weight:600;font-size:0.9rem;margin:12px 0 4px 0;}"
        "input[type=text],input[type=password]{width:100%;box-sizing:border-box;padding:10px 12px;"
        "border:1px solid #cbd5e1;border-radius:8px;font-size:0.95rem;}"
        "button{width:100%;margin-top:18px;padding:11px 16px;border:0;border-radius:8px;"
        "background:#0f766e;color:#ffffff;font-weight:600;font-size:0.98rem;cursor:pointer;}"
        "button:hover{background:#115e59;}"
        ".error{background:#fef2f2;border:1px solid #fecaca;color:#991b1b;border-radius:8px;"
        "padding:10px 12px;margin-bottom:14px;font-size:0.9rem;}"
        "</style></head><body>"
        '<main class="card">'
        "<h1>Connect SafeMix Account</h1>"
        f'<p class="subtitle"><strong>{esc(client_name)}</strong> is requesting access to your SafeMix account.</p>'
        '<div class="scopes">'
        f"<strong>Requested scopes:</strong> <code>{esc(scope)}</code>"
        "</div>"
        f"{error_banner}"
        '<form method="post" action="/oauth/authorize">'
        f'<input type="hidden" name="client_id" value="{esc(client_id)}">'
        f'<input type="hidden" name="redirect_uri" value="{esc(redirect_uri)}">'
        f'<input type="hidden" name="code_challenge" value="{esc(code_challenge)}">'
        f'<input type="hidden" name="code_challenge_method" value="{esc(code_challenge_method)}">'
        f'<input type="hidden" name="state" value="{esc(state)}">'
        f'<input type="hidden" name="scope" value="{esc(scope)}">'
        '<label for="username">SafeMix Username</label>'
        '<input id="username" name="username" type="text" autocomplete="username" required>'
        '<label for="password">Password</label>'
        '<input id="password" name="password" type="password" autocomplete="current-password" required>'
        '<button type="submit">Sign In &amp; Authorize</button>'
        "</form>"
        "</main></body></html>"
    )


def _build_redirect_url(redirect_uri: str, code: str, state: str | None) -> str:
    """Append OAuth `code` and optional `state` query parameters to `redirect_uri`."""
    parts = urlsplit(redirect_uri)
    params = list(parse_qsl(parts.query, keep_blank_values=True))
    params.append(("code", code))
    if state:
        params.append(("state", state))
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(params), parts.fragment))


def _extract_bearer_token(request: Request) -> str | None:
    """Extract a Bearer token from the HTTP Authorization header, if present."""
    auth_header = (request.headers.get("authorization") or "").strip()
    if not auth_header:
        return None
    parts = auth_header.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
        return parts[1].strip()
    return None


def create_remote_oauth_mcp_app(
    store: SafeMixStore | None = None,
    public_base_url: str = "http://localhost:8080",
) -> Starlette:
    """Build a standards-compliant OAuth 2.0 + PKCE + JSON-RPC 2.0 remote MCP Starlette app."""
    base = (public_base_url or "http://localhost:8080").rstrip("/")

    def _resolve_store() -> SafeMixStore:
        return store if store is not None else get_store()

    async def oauth_protected_resource(request: Request) -> JSONResponse:
        del request
        return JSONResponse(
            {
                "resource": f"{base}/mcp",
                "authorization_servers": [base],
                "scopes_supported": list(OAUTH_SCOPES_SUPPORTED),
            }
        )

    async def oauth_authorization_server(request: Request) -> JSONResponse:
        del request
        return JSONResponse(
            {
                "issuer": base,
                "authorization_endpoint": f"{base}/oauth/authorize",
                "token_endpoint": f"{base}/oauth/token",
                "registration_endpoint": f"{base}/oauth/register",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code"],
                "code_challenge_methods_supported": ["S256"],
                "scopes_supported": list(OAUTH_SCOPES_SUPPORTED),
            }
        )

    async def oauth_register(request: Request) -> JSONResponse:
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                {
                    "error": "invalid_client_metadata",
                    "error_description": "Request body must be valid JSON.",
                },
                status_code=400,
            )
        if not isinstance(body, dict):
            return JSONResponse(
                {
                    "error": "invalid_client_metadata",
                    "error_description": "Request body must be a JSON object.",
                },
                status_code=400,
            )

        client_name = str(body.get("client_name") or "SafeMix OAuth Client")
        raw_uris = body.get("redirect_uris")
        if not isinstance(raw_uris, list) or not all(isinstance(u, str) for u in raw_uris):
            return JSONResponse(
                {
                    "error": "invalid_client_metadata",
                    "error_description": "redirect_uris must be a non-empty list of strings.",
                },
                status_code=400,
            )

        try:
            client = _resolve_store().register_oauth_client(
                client_name=client_name,
                redirect_uris=raw_uris,
            )
        except ValueError as exc:
            return JSONResponse(
                {
                    "error": "invalid_client_metadata",
                    "error_description": str(exc),
                },
                status_code=400,
            )

        return JSONResponse(
            {
                "client_id": client.client_id,
                "client_name": client.client_name,
                "redirect_uris": client.redirect_uris,
                "token_endpoint_auth_method": "none",
            },
            status_code=201,
        )

    async def oauth_authorize_get(request: Request) -> Response:
        params = request.query_params
        client_id = (params.get("client_id") or "").strip()
        redirect_uri = (params.get("redirect_uri") or "").strip()
        response_type = (params.get("response_type") or "code").strip()
        code_challenge = (params.get("code_challenge") or "").strip()
        code_challenge_method = (params.get("code_challenge_method") or "").strip()
        state = params.get("state") or ""
        scope = (params.get("scope") or "read:profile write:medicines").strip() or (
            "read:profile write:medicines"
        )

        if response_type != "code":
            return JSONResponse(
                {
                    "error": "unsupported_response_type",
                    "error_description": "Only response_type=code is supported.",
                },
                status_code=400,
            )

        client = _resolve_store().get_oauth_client(client_id)
        if client is None or redirect_uri not in client.redirect_uris:
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "Invalid client_id or unregistered redirect_uri.",
                },
                status_code=400,
            )

        if not code_challenge or code_challenge_method != "S256":
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "PKCE code_challenge with code_challenge_method=S256 is required.",
                },
                status_code=400,
            )

        page = _render_oauth_authorize_html(
            client_name=client.client_name,
            client_id=client.client_id,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            code_challenge_method=code_challenge_method,
            state=state,
            scope=scope,
        )
        return HTMLResponse(content=page, status_code=200)

    async def oauth_authorize_post(request: Request) -> Response:
        form = await request.form()
        client_id = str(form.get("client_id") or "").strip()
        redirect_uri = str(form.get("redirect_uri") or "").strip()
        code_challenge = str(form.get("code_challenge") or "").strip()
        code_challenge_method = str(form.get("code_challenge_method") or "S256").strip()
        state = str(form.get("state") or "")
        scope = str(form.get("scope") or "read:profile write:medicines").strip() or (
            "read:profile write:medicines"
        )
        username = str(form.get("username") or "").strip()
        password = str(form.get("password") or "")

        active_store = _resolve_store()
        client = active_store.get_oauth_client(client_id)
        if client is None or redirect_uri not in client.redirect_uris:
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "Invalid client_id or unregistered redirect_uri.",
                },
                status_code=400,
            )
        if not code_challenge or code_challenge_method != "S256":
            return JSONResponse(
                {
                    "error": "invalid_request",
                    "error_description": "PKCE code_challenge with code_challenge_method=S256 is required.",
                },
                status_code=400,
            )

        user = active_store.authenticate_user(username, password)
        if user is None:
            page = _render_oauth_authorize_html(
                client_name=client.client_name,
                client_id=client.client_id,
                redirect_uri=redirect_uri,
                code_challenge=code_challenge,
                code_challenge_method=code_challenge_method,
                state=state,
                scope=scope,
                error_message="Invalid SafeMix username or password.",
            )
            return HTMLResponse(content=page, status_code=401)

        code = active_store.create_oauth_code(
            client_id=client.client_id,
            user_id=user.id,
            redirect_uri=redirect_uri,
            code_challenge=code_challenge,
            scope=scope,
        )
        redirect_target = _build_redirect_url(redirect_uri, code=code, state=state or None)
        return RedirectResponse(url=redirect_target, status_code=302)

    async def oauth_token(request: Request) -> JSONResponse:
        content_type = (request.headers.get("content-type") or "").lower()
        data: dict[str, Any]
        if "application/json" in content_type:
            try:
                parsed = await request.json()
            except Exception:
                return JSONResponse(
                    {
                        "error": "invalid_request",
                        "error_description": "Request body must be valid JSON.",
                    },
                    status_code=400,
                )
            if not isinstance(parsed, dict):
                return JSONResponse(
                    {
                        "error": "invalid_request",
                        "error_description": "JSON body must be an object.",
                    },
                    status_code=400,
                )
            data = parsed
        else:
            form = await request.form()
            data = {key: str(value) for key, value in form.items()}

        grant_type = str(data.get("grant_type") or "").strip()
        if grant_type != "authorization_code":
            return JSONResponse(
                {
                    "error": "unsupported_grant_type",
                    "error_description": "Only grant_type=authorization_code is supported.",
                },
                status_code=400,
            )

        code = str(data.get("code") or "")
        client_id = str(data.get("client_id") or "")
        redirect_uri = str(data.get("redirect_uri") or "")
        code_verifier = str(data.get("code_verifier") or "")

        try:
            raw_token, _user, scope = _resolve_store().exchange_oauth_code(
                code=code,
                client_id=client_id,
                redirect_uri=redirect_uri,
                code_verifier=code_verifier,
            )
        except ValueError as exc:
            return JSONResponse(
                {
                    "error": "invalid_grant",
                    "error_description": str(exc),
                },
                status_code=400,
            )

        return JSONResponse(
            {
                "access_token": raw_token,
                "token_type": "Bearer",
                "expires_in": OAUTH_TOKEN_EXPIRES_IN,
                "scope": scope,
            },
            status_code=200,
        )

    async def mcp_jsonrpc_endpoint(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except Exception:
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": "Parse error: invalid JSON."},
                },
                status_code=400,
            )

        if not isinstance(payload, dict):
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request."},
                },
                status_code=400,
            )

        req_id = payload.get("id")
        method = payload.get("method")
        params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

        if method == "initialize":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {"tools": {}},
                        "serverInfo": {"name": SERVER_NAME, "version": "1.0.0"},
                    },
                }
            )

        if method == "notifications/initialized":
            return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}}, status_code=200)

        if method == "tools/list":
            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": _MCP_REMOTE_TOOL_SCHEMAS},
                }
            )

        if method == "tools/call":
            tool_name = params.get("name")
            arguments = params.get("arguments")
            if not isinstance(tool_name, str) or not tool_name:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Missing tool name."},
                    },
                    status_code=400,
                )
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Tool arguments must be an object."},
                    },
                    status_code=400,
                )

            bearer_token = _extract_bearer_token(request)
            active_store = _resolve_store()
            effective_token = str(arguments.get("access_token") or bearer_token or "")

            try:
                if tool_name == "screen_prescription":
                    tool_result = screen_prescription(
                        drugs=list(arguments.get("drugs") or []),
                        model_mode=str(arguments.get("model_mode") or MODEL_MODE_HYBRID),
                    )
                elif tool_name == "explain_drug_pair_chemistry":
                    tool_result = explain_drug_pair_chemistry(
                        drug_a=str(arguments.get("drug_a") or ""),
                        drug_b=str(arguments.get("drug_b") or ""),
                        method=str(arguments.get("method") or "shap"),
                    )
                elif tool_name == "recommend_safer_swaps":
                    tool_result = recommend_safer_swaps(
                        drugs=list(arguments.get("drugs") or []),
                    )
                elif tool_name == "resolve_medicine_name":
                    tool_result = resolve_medicine_name(
                        query=str(arguments.get("query") or ""),
                    )
                elif tool_name == "get_my_medicines":
                    tool_result = get_my_medicines(
                        access_token=effective_token,
                        store=active_store,
                    )
                elif tool_name == "get_my_check_history":
                    tool_result = get_my_check_history(
                        access_token=effective_token,
                        limit=int(arguments.get("limit", 10)),
                        store=active_store,
                    )
                elif tool_name == "get_my_chat_memory":
                    tool_result = get_my_chat_memory(
                        access_token=effective_token,
                        limit=int(arguments.get("limit", 15)),
                        store=active_store,
                    )
                elif tool_name == "save_my_medicines":
                    tool_result = save_my_medicines(
                        access_token=effective_token,
                        drugs=list(arguments.get("drugs") or []),
                        store=active_store,
                    )
                else:
                    return JSONResponse(
                        {
                            "jsonrpc": "2.0",
                            "id": req_id,
                            "error": {
                                "code": -32602,
                                "message": f"Unknown tool '{tool_name}'.",
                            },
                        },
                        status_code=400,
                    )
            except (TypeError, ValueError) as exc:
                return JSONResponse(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": f"Invalid tool arguments: {exc}"},
                    },
                    status_code=400,
                )

            return JSONResponse(
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(tool_result)}],
                        "structuredContent": tool_result,
                        "isError": tool_result.get("status")
                        in {"error", "unauthorized", "forbidden"},
                    },
                }
            )

        return JSONResponse(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            },
            status_code=400,
        )

    routes = [
        Route(
            "/.well-known/oauth-protected-resource",
            oauth_protected_resource,
            methods=["GET"],
        ),
        Route(
            "/.well-known/oauth-authorization-server",
            oauth_authorization_server,
            methods=["GET"],
        ),
        Route("/oauth/register", oauth_register, methods=["POST"]),
        Route("/oauth/authorize", oauth_authorize_get, methods=["GET"]),
        Route("/oauth/authorize", oauth_authorize_post, methods=["POST"]),
        Route("/oauth/token", oauth_token, methods=["POST"]),
        Route("/mcp", mcp_jsonrpc_endpoint, methods=["POST"]),
    ]
    return Starlette(routes=routes)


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
    parser.add_argument(
        "--public-base-url",
        type=str,
        default=None,
        help="Public base URL for OAuth discovery metadata (defaults to http://localhost:<port>).",
    )
    args = parser.parse_args(argv)

    if args.transport == "streamable-http":
        public_base = (
            args.public_base_url
            or os.environ.get("SAFEMIX_PUBLIC_BASE_URL")
            or f"http://localhost:{args.port}"
        )
        app = create_remote_oauth_mcp_app(public_base_url=public_base)
        uvicorn.run(app, host="0.0.0.0", port=args.port)
    else:
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
