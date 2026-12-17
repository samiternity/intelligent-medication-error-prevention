"""Unit and integration tests for the SafeMix Clinical Safety MCP server."""

from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from starlette.testclient import TestClient

from src.mcp_server import (
    MCP_TOOL_CATALOG,
    SERVER_NAME,
    create_remote_oauth_mcp_app,
    explain_drug_pair_chemistry,
    get_mcp_client_config_json,
    get_my_chat_memory,
    get_my_check_history,
    get_my_medicines,
    recommend_safer_swaps,
    resolve_medicine_name,
    save_my_medicines,
    screen_prescription,
)
from src.storage import SafeMixStore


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
        "get_my_medicines",
        "get_my_check_history",
        "get_my_chat_memory",
        "save_my_medicines",
    }
    for entry in MCP_TOOL_CATALOG:
        assert entry["category"] in {"clinical", "personal_sync"}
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


def _make_test_store(tmp_path: Path) -> SafeMixStore:
    """Create an isolated SQLite-backed SafeMixStore for unit tests."""
    return SafeMixStore(
        database_url=None,
        sqlite_path=tmp_path / "test_mcp_oauth.db",
        session_secret="test-secret-key",
    )


def test_user_sync_tools_valid_invalid_and_revoked_tokens(tmp_path: Path) -> None:
    """All 4 OAuth user-sync tools must enforce token auth, scope, and JSON-serializable output."""
    store = _make_test_store(tmp_path)
    try:
        user = store.create_user("ayesha", "Ayesha Khan", "SafeMixPass123!")
        store.set_saved_medicines(user.id, ["Warfarin", "Aspirin"])
        store.add_history_entry(
            user_id=user.id,
            drugs=["Warfarin", "Aspirin"],
            max_risk=0.88,
            top_severity="Major",
            summary_text="Major bleeding risk.",
            source="manual",
        )
        store.add_chat_message(user.id, "user", "Can I take Panadol with Warfarin?", "en")
        store.add_chat_message(
            user.id,
            "assistant",
            "Acetaminophen is generally preferred over NSAIDs with Warfarin.",
            "en",
        )

        raw_token, token_info = store.issue_personal_access_token(
            user_id=user.id,
            label="Test Client",
            scope="read:profile write:medicines",
        )
        readonly_token, _ = store.issue_personal_access_token(
            user_id=user.id,
            label="Read Only",
            scope="read:profile",
        )

        # Valid token: get_my_medicines
        meds = get_my_medicines(raw_token, store=store)
        assert meds["status"] == "ok"
        assert meds["user"] == "Ayesha Khan"
        assert meds["username"] == "ayesha"
        assert meds["saved_medicines"] == ["Warfarin", "Aspirin"]
        assert meds["count"] == 2
        assert json.loads(json.dumps(meds)) == meds

        # Valid token: get_my_check_history
        hist = get_my_check_history(raw_token, limit=5, store=store)
        assert hist["status"] == "ok"
        assert hist["count"] == 1
        assert hist["history"][0]["drugs"] == ["Warfarin", "Aspirin"]
        assert hist["history"][0]["top_severity"] == "Major"
        assert hist["history"][0]["source"] == "manual"
        assert json.loads(json.dumps(hist)) == hist

        # Valid token: get_my_chat_memory
        chat = get_my_chat_memory(raw_token, limit=10, store=store)
        assert chat["status"] == "ok"
        assert chat["count"] == 2
        assert chat["messages"][0]["role"] == "user"
        assert "Panadol" in chat["messages"][0]["content"]
        assert chat["messages"][1]["role"] == "assistant"
        assert json.loads(json.dumps(chat)) == chat

        # Valid token with write scope: save_my_medicines resolves brand names & reports unmatched
        saved = save_my_medicines(
            raw_token,
            ["Warfarin", "Panadol", "TotallyUnknownDrugXYZ"],
            store=store,
        )
        assert saved["status"] == "ok"
        assert "Warfarin" in saved["saved_medicines"]
        assert "Acetaminophen" in saved["saved_medicines"]
        assert "TotallyUnknownDrugXYZ" in saved["unmatched"]
        assert store.get_saved_medicines(user.id) == saved["saved_medicines"]
        assert json.loads(json.dumps(saved)) == saved

        # Read-only scope must be forbidden from save_my_medicines
        forbidden = save_my_medicines(readonly_token, ["Warfarin"], store=store)
        assert forbidden["status"] == "forbidden"

        # Invalid token must return unauthorized across all 4 tools
        for payload in (
            get_my_medicines("smx_invalid_token", store=store),
            get_my_check_history("smx_invalid_token", store=store),
            get_my_chat_memory("smx_invalid_token", store=store),
            save_my_medicines("smx_invalid_token", ["Warfarin"], store=store),
        ):
            assert payload["status"] == "unauthorized"
            assert "error" in payload

        # Revoked token must also return unauthorized across all 4 tools
        assert store.revoke_oauth_token(user.id, token_info.id) is True
        for payload in (
            get_my_medicines(raw_token, store=store),
            get_my_check_history(raw_token, store=store),
            get_my_chat_memory(raw_token, store=store),
            save_my_medicines(raw_token, ["Warfarin"], store=store),
        ):
            assert payload["status"] == "unauthorized"
    finally:
        store.close()


def test_remote_oauth_pkce_end_to_end_and_mcp_dispatch(tmp_path: Path) -> None:
    """Full OAuth 2.0 + PKCE HTTP flow must issue a Bearer token accepted by POST /mcp."""
    store = _make_test_store(tmp_path)
    try:
        user = store.create_user("bilal", "Bilal Ahmed", "SecurePass987!")
        store.set_saved_medicines(user.id, ["Warfarin", "Acetaminophen"])
        store.add_chat_message(user.id, "user", "Check my cabinet please.", "en")

        base_url = "https://safemix.example"
        app = create_remote_oauth_mcp_app(store=store, public_base_url=base_url)
        client = TestClient(app)

        # 1. RFC 9728 Protected Resource Metadata
        pr_resp = client.get("/.well-known/oauth-protected-resource")
        assert pr_resp.status_code == 200
        pr_data = pr_resp.json()
        assert pr_data["resource"] == f"{base_url}/mcp"
        assert pr_data["authorization_servers"] == [base_url]
        assert "read:profile" in pr_data["scopes_supported"]
        assert "write:medicines" in pr_data["scopes_supported"]

        # 2. RFC 8414 Authorization Server Metadata
        as_resp = client.get("/.well-known/oauth-authorization-server")
        assert as_resp.status_code == 200
        as_data = as_resp.json()
        assert as_data["issuer"] == base_url
        assert as_data["authorization_endpoint"] == f"{base_url}/oauth/authorize"
        assert as_data["token_endpoint"] == f"{base_url}/oauth/token"
        assert as_data["registration_endpoint"] == f"{base_url}/oauth/register"
        assert as_data["code_challenge_methods_supported"] == ["S256"]

        # 3. RFC 7591 Dynamic Client Registration
        redirect_uri = "https://claude.ai/api/mcp/auth_callback"
        reg_resp = client.post(
            "/oauth/register",
            json={
                "client_name": 'Claude <Connector> & "AI"',
                "redirect_uris": [redirect_uri],
            },
        )
        assert reg_resp.status_code == 201
        reg_data = reg_resp.json()
        client_id = reg_data["client_id"]
        assert client_id.startswith("safemix_cli_")
        assert reg_data["redirect_uris"] == [redirect_uri]
        assert reg_data["token_endpoint_auth_method"] == "none"

        # Generate PKCE S256 verifier & challenge
        code_verifier = "pkce_verifier_safemix_test_0123456789abcdefghijklmnopqrstuvwxyz"
        code_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii")).digest())
            .rstrip(b"=")
            .decode("ascii")
        )
        state_value = 'state_xyz"<script>alert(1)</script>'

        # 4. GET /oauth/authorize renders escaped sign-in HTML form
        auth_get = client.get(
            "/oauth/authorize",
            params={
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "response_type": "code",
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                "state": state_value,
                "scope": "read:profile write:medicines",
            },
        )
        assert auth_get.status_code == 200
        assert "text/html" in auth_get.headers["content-type"]
        assert "<script>" not in auth_get.text
        assert "&lt;script&gt;" in auth_get.text
        assert "&lt;Connector&gt;" in auth_get.text

        # Invalid password on POST /oauth/authorize returns 401 HTML
        bad_post = client.post(
            "/oauth/authorize",
            data={
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                "state": state_value,
                "scope": "read:profile write:medicines",
                "username": "bilal",
                "password": "WrongPassword!",
            },
            follow_redirects=False,
        )
        assert bad_post.status_code == 401

        # 5. Valid POST /oauth/authorize redirects 302 with code & state
        auth_post = client.post(
            "/oauth/authorize",
            data={
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_challenge": code_challenge,
                "code_challenge_method": "S256",
                "state": state_value,
                "scope": "read:profile write:medicines",
                "username": "bilal",
                "password": "SecurePass987!",
            },
            follow_redirects=False,
        )
        assert auth_post.status_code == 302
        location = auth_post.headers["location"]
        parsed_redirect = urlsplit(location)
        assert f"{parsed_redirect.scheme}://{parsed_redirect.netloc}{parsed_redirect.path}" == redirect_uri
        qs = parse_qs(parsed_redirect.query)
        assert "code" in qs and len(qs["code"][0]) > 10
        assert qs["state"][0] == state_value
        auth_code = qs["code"][0]

        # Wrong PKCE verifier returns HTTP 400 invalid_grant
        bad_token = client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_verifier": "wrong_verifier_value",
            },
        )
        assert bad_token.status_code == 400
        assert bad_token.json()["error"] == "invalid_grant"

        # 6. POST /oauth/token with valid PKCE verifier returns Bearer access token
        token_resp = client.post(
            "/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code_verifier": code_verifier,
            },
        )
        assert token_resp.status_code == 200
        token_data = token_resp.json()
        access_token = token_data["access_token"]
        assert access_token.startswith("smx_")
        assert token_data["token_type"] == "Bearer"
        assert token_data["expires_in"] == 2592000
        assert token_data["scope"] == "read:profile write:medicines"

        # 7. POST /mcp JSON-RPC initialize & tools/list
        init_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        )
        assert init_resp.status_code == 200
        assert init_resp.json()["result"]["serverInfo"]["name"] == SERVER_NAME

        list_resp = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_resp.status_code == 200
        listed_names = {t["name"] for t in list_resp.json()["result"]["tools"]}
        assert len(listed_names) == 8
        assert "get_my_medicines" in listed_names
        assert "screen_prescription" in listed_names

        # 8. POST /mcp tools/call get_my_medicines with Authorization: Bearer <token>
        call_resp = client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {access_token}"},
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "get_my_medicines", "arguments": {}},
            },
        )
        assert call_resp.status_code == 200
        rpc_result = call_resp.json()["result"]
        assert rpc_result["isError"] is False
        meds_payload = json.loads(rpc_result["content"][0]["text"])
        assert meds_payload["status"] == "ok"
        assert meds_payload["username"] == "bilal"
        assert meds_payload["saved_medicines"] == ["Warfarin", "Acetaminophen"]
        assert rpc_result["structuredContent"] == meds_payload

        # 9. POST /mcp tools/call get_my_chat_memory with Bearer token
        chat_resp = client.post(
            "/mcp",
            headers={"Authorization": f"Bearer {access_token}"},
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "get_my_chat_memory", "arguments": {"limit": 5}},
            },
        )
        assert chat_resp.status_code == 200
        chat_payload = chat_resp.json()["result"]["structuredContent"]
        assert chat_payload["status"] == "ok"
        assert chat_payload["count"] == 1
        assert chat_payload["messages"][0]["content"] == "Check my cabinet please."

        # 10. POST /mcp tools/call without Bearer token returns unauthorized
        unauth_resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "get_my_medicines", "arguments": {}},
            },
        )
        assert unauth_resp.status_code == 200
        unauth_result = unauth_resp.json()["result"]
        assert unauth_result["isError"] is True
        assert unauth_result["structuredContent"]["status"] == "unauthorized"
    finally:
        store.close()
