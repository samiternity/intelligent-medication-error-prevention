"""Unit and integration tests for the SafeMix Clinical Safety MCP server."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.mcp_server import (
    MCP_TOOL_CATALOG,
    SERVER_NAME,
    explain_drug_pair_chemistry,
    get_mcp_client_config_json,
    recommend_safer_swaps,
    resolve_medicine_name,
    screen_prescription,
)


def test_all_four_tools_return_json_serializable_dicts() -> None:
    """Every MCP tool must return a strictly JSON-serializable dictionary."""
    outputs = [
        screen_prescription(["Warfarin", "Aspirin"]),
        explain_drug_pair_chemistry("Warfarin", "Aspirin", method="shap"),
        recommend_safer_swaps(["Warfarin", "Aspirin"]),
        resolve_medicine_name("Panadol"),
    ]
    for payload in outputs:
        assert isinstance(payload, dict)
        serialized = json.dumps(payload)
        assert isinstance(serialized, str)
        assert json.loads(serialized) == payload


def test_screen_prescription_warfarin_aspirin_danger_and_order_invariance() -> None:
    """Warfarin + Aspirin must trigger danger and be strictly order-invariant."""
    forward = screen_prescription(["Warfarin", "Aspirin"])
    reverse = screen_prescription(["Aspirin", "Warfarin"])

    assert forward["status"] == "ok"
    assert reverse["status"] == "ok"
    assert forward["traffic_light"] == "danger"
    assert reverse["traffic_light"] == "danger"
    assert forward["max_risk_index"] == pytest.approx(reverse["max_risk_index"], abs=1e-6)
    assert forward["pairs"] == reverse["pairs"]
    assert forward["matched_drugs"] == reverse["matched_drugs"]

    assert len(forward["pairs"]) == 1
    pair = forward["pairs"][0]
    for key in (
        "drug_a",
        "drug_b",
        "severity_label",
        "known_ddinter_severity",
        "risk_index",
        "ddi_prob",
        "regime_badge",
        "clinical_mechanism",
    ):
        assert key in pair

    assert set(forward["guardrails"].keys()) == {
        "atc_duplicates",
        "lasa_alerts",
        "stacking_alerts",
    }
    assert isinstance(forward["recommendations"], list)
    assert forward["elapsed_ms"] >= 0.0


def test_screen_prescription_resolves_loprin_to_aspirin() -> None:
    """Pakistani brand alias Loprin must resolve to Aspirin and flag Major DDI with Warfarin."""
    result = screen_prescription(["Loprin", "Warfarin"])
    assert result["status"] == "ok"
    assert "Aspirin" in result["matched_drugs"]
    assert "Warfarin" in result["matched_drugs"]
    assert result["unmatched_drugs"] == []
    assert result["traffic_light"] == "danger"


def test_explain_drug_pair_chemistry_shap_returns_smiles_and_atom_highlights() -> None:
    """TreeSHAP chemistry explanation must return canonical SMILES and atom attributions."""
    result = explain_drug_pair_chemistry("Warfarin", "Aspirin", method="shap")
    assert result["status"] == "ok"
    assert result["drug_a"] == "Warfarin"
    assert result["drug_b"] == "Aspirin"
    assert isinstance(result["smiles_a"], str) and len(result["smiles_a"]) > 5
    assert isinstance(result["smiles_b"], str) and len(result["smiles_b"]) > 5
    assert isinstance(result["top_positive_atoms_a"], list)
    assert isinstance(result["top_positive_atoms_b"], list)
    assert len(result["top_positive_atoms_a"]) > 0
    assert len(result["top_positive_atoms_b"]) > 0
    for atom_entry in result["top_positive_atoms_a"] + result["top_positive_atoms_b"]:
        assert {"atom_index", "symbol", "weight"}.issubset(atom_entry.keys())
        assert atom_entry["weight"] > 0.0
    assert isinstance(result["summary"], str) and len(result["summary"]) > 10


def test_recommend_safer_swaps_warfarin_aspirin() -> None:
    """Warfarin + Aspirin must yield ranked, strictly-safer swap recommendations."""
    result = recommend_safer_swaps(["Warfarin", "Aspirin"])
    assert result["status"] == "ok"
    assert isinstance(result["swaps"], list)
    assert len(result["swaps"]) > 0
    for swap in result["swaps"]:
        for key in (
            "target_drug",
            "candidate_drug",
            "before_risk",
            "after_risk",
            "delta_risk",
            "clinical_note",
        ):
            assert key in swap
        assert swap["after_risk"] < swap["before_risk"]
        assert swap["delta_risk"] > 0.0


def test_resolve_medicine_name_panadol() -> None:
    """Brand name Panadol must resolve to Acetaminophen with aliases and ATC codes."""
    result = resolve_medicine_name("Panadol")
    assert result["status"] == "ok"
    assert result["resolved"] is True
    assert result["canonical_name"] == "Acetaminophen"
    assert isinstance(result["canonical_smiles"], str) and len(result["canonical_smiles"]) > 3
    assert isinstance(result["atc_codes"], list) and len(result["atc_codes"]) > 0
    assert isinstance(result["brand_aliases"], list)
    assert any(alias.lower() == "panadol" for alias in result["brand_aliases"])


def test_mcp_tool_catalog_and_client_config(tmp_path: Path) -> None:
    """Tool catalog metadata and copyable client config JSON must be well-formed."""
    tool_names = {entry["name"] for entry in MCP_TOOL_CATALOG}
    assert tool_names == {
        "screen_prescription",
        "explain_drug_pair_chemistry",
        "recommend_safer_swaps",
        "resolve_medicine_name",
    }
    for entry in MCP_TOOL_CATALOG:
        assert isinstance(entry["description"], str) and entry["description"]
        parsed_example = json.loads(entry["example_args"])
        assert isinstance(parsed_example, dict)

    config_str = get_mcp_client_config_json(tmp_path)
    config = json.loads(config_str)
    assert SERVER_NAME in config["mcpServers"]
    server_cfg = config["mcpServers"][SERVER_NAME]
    assert server_cfg["command"] == "uv"
    assert str(tmp_path.resolve()) in server_cfg["args"]
    assert "src.mcp_server" in server_cfg["args"]


def test_error_handling_for_invalid_inputs() -> None:
    """Tools must return structured JSON error responses instead of crashing on bad inputs."""
    single_drug = screen_prescription(["Warfarin"])
    assert single_drug["status"] == "error"
    assert json.dumps(single_drug)

    unknown = resolve_medicine_name("NotARealMedicineXYZ123")
    assert unknown["status"] == "not_found"
    assert unknown["resolved"] is False
    assert json.dumps(unknown)
