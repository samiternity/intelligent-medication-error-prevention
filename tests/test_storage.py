"""Tests for SafeMix v6 persistent storage, HMAC sessions, chat memory, OAuth/PKCE, exports, and brand aliases."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import pytest

from src.catalog import BRAND_TO_GENERIC_ALIASES, resolve_free_text_drugs
from src.inference import IMEPInferenceEngine
from src.storage import (
    ChatMessageRecord,
    OAuthClient,
    OAuthTokenInfo,
    SafeMixStore,
    UserProfile,
    format_doctor_summary_html,
    format_doctor_summary_text,
)


@pytest.fixture(scope="module")
def engine() -> IMEPInferenceEngine:
    return IMEPInferenceEngine()


@pytest.fixture()
def store(tmp_path: Path) -> SafeMixStore:
    db_path = tmp_path / "safemix_test.db"
    s = SafeMixStore(
        database_url=None,
        sqlite_path=db_path,
        session_secret="test-secret-key-for-safemix-v5",
    )
    yield s
    s.close()


# ------------------------------------------------------------------
# Authentication & User Lifecycle
# ------------------------------------------------------------------


def test_user_creation_and_authentication(store: SafeMixStore) -> None:
    assert store.backend_name == "sqlite"
    user = store.create_user("sami_patient", "Sami Ahmed", "StrongPass123!")
    assert isinstance(user, UserProfile)
    assert user.id > 0
    assert user.username == "sami_patient"
    assert user.display_name == "Sami Ahmed"
    assert user.preferred_language == "auto"
    assert user.ui_mode == "patient"
    assert not hasattr(user, "is_demo")

    fetched = store.get_user_by_id(user.id)
    assert fetched == user
    assert store.get_user_by_id(999999) is None

    authed = store.authenticate_user("sami_patient", "StrongPass123!")
    assert authed == user

    # Case-insensitive username lookup
    assert store.authenticate_user("SAMI_PATIENT", "StrongPass123!") == user

    # Wrong password / unknown user / empty password
    assert store.authenticate_user("sami_patient", "WrongPass999!") is None
    assert store.authenticate_user("nobody_here", "StrongPass123!") is None
    assert store.authenticate_user("sami_patient", "") is None

    # >64-byte password must return None cleanly (never raise bcrypt ValueError)
    assert store.authenticate_user("sami_patient", "A" * 80) is None


def test_user_validation_and_duplicate_rejection(store: SafeMixStore) -> None:
    store.create_user("alice.1", "Alice", "validpass1")

    with pytest.raises(ValueError, match="already taken"):
        store.create_user("alice.1", "Alice Duplicate", "validpass2")

    with pytest.raises(ValueError, match="already taken"):
        store.create_user("ALICE.1", "Alice Case Dup", "validpass2")

    # Invalid usernames
    with pytest.raises(ValueError):
        store.create_user("ab", "Too Short", "validpass1")
    with pytest.raises(ValueError):
        store.create_user("bad user!", "Has Space", "validpass1")

    # Empty display name
    with pytest.raises(ValueError):
        store.create_user("valid_user", "   ", "validpass1")

    # Password < 6 chars
    with pytest.raises(ValueError):
        store.create_user("short_pw_user", "Short PW", "12345")

    # Password > 64 bytes (ASCII and multi-byte UTF-8)
    with pytest.raises(ValueError):
        store.create_user("long_pw_ascii", "Long ASCII", "x" * 65)
    with pytest.raises(ValueError):
        store.create_user("long_pw_utf8", "Long UTF8", "é" * 33)  # 66 UTF-8 bytes


# ------------------------------------------------------------------
# HMAC Session Tokens
# ------------------------------------------------------------------


def test_hmac_session_tokens(store: SafeMixStore) -> None:
    user = store.create_user("token_user", "Token User", "SecurePass42")
    token = store.create_session_token(user, ttl_seconds=3600)
    verified = store.verify_session_token(token)
    assert verified == user

    # Tampered payload or signature must fail
    payload_part, sig_part = token.split(".")
    flipped_sig = ("A" if sig_part[0] != "A" else "B") + sig_part[1:]
    assert store.verify_session_token(f"{payload_part}.{flipped_sig}") is None
    assert store.verify_session_token("not-a-valid-token") is None
    assert store.verify_session_token("") is None

    # Expired token must fail
    expired_token = store.create_session_token(user, ttl_seconds=-5)
    assert store.verify_session_token(expired_token) is None

    # Demo helpers must no longer exist
    assert not hasattr(SafeMixStore, "build_demo_session_state")


# ------------------------------------------------------------------
# Medicine Cabinet & Check History CRUD
# ------------------------------------------------------------------


def test_saved_medicines_crud(store: SafeMixStore) -> None:
    user_a = store.create_user("med_user_a", "User A", "password123")
    user_b = store.create_user("med_user_b", "User B", "password123")

    assert store.get_saved_medicines(user_a.id) == []

    saved = store.set_saved_medicines(
        user_a.id, ["Warfarin", " Aspirin ", "warfarin", "", "Metformin"]
    )
    assert saved == ["Warfarin", "Aspirin", "Metformin"]
    assert store.get_saved_medicines(user_a.id) == ["Warfarin", "Aspirin", "Metformin"]
    assert store.get_saved_medicines(user_b.id) == []

    # Overwrite replaces prior cabinet
    updated = store.set_saved_medicines(user_a.id, ["Atorvastatin", "Omeprazole"])
    assert updated == ["Atorvastatin", "Omeprazole"]
    assert store.get_saved_medicines(user_a.id) == ["Atorvastatin", "Omeprazole"]


def test_check_history_crud_ordering_and_deletion(store: SafeMixStore) -> None:
    user_a = store.create_user("hist_user_a", "Hist A", "password123")
    user_b = store.create_user("hist_user_b", "Hist B", "password123")

    first = store.add_history_entry(
        user_a.id,
        drugs=["Warfarin", "Aspirin"],
        max_risk=0.89,
        top_severity="Major",
        summary_text="Major bleeding risk.",
        source="manual",
    )
    second = store.add_history_entry(
        user_a.id,
        drugs=["Ibuprofen", "Naproxen"],
        max_risk=0.61,
        top_severity="Moderate",
        summary_text="ATC M01AE duplicate therapy.",
        source="assistant",
    )
    third = store.add_history_entry(
        user_a.id,
        drugs=["Metformin", "Atorvastatin"],
        max_risk=0.14,
        top_severity="Minor",
        summary_text="Low interaction risk.",
        source="manual",
    )

    history = store.list_history(user_a.id, limit=10)
    assert [entry.id for entry in history] == [third.id, second.id, first.id]
    assert history[0].drugs == ["Metformin", "Atorvastatin"]
    assert history[1].source == "assistant"
    assert store.list_history(user_a.id, limit=2) == [third, second]

    # User B cannot delete User A's entry
    assert store.delete_history_entry(user_b.id, second.id) is False
    assert len(store.list_history(user_a.id)) == 3

    # User A deletes their own entry
    assert store.delete_history_entry(user_a.id, second.id) is True
    assert store.delete_history_entry(user_a.id, second.id) is False
    remaining = store.list_history(user_a.id)
    assert [entry.id for entry in remaining] == [third.id, first.id]


# ------------------------------------------------------------------
# Persistent Website Chat Memory
# ------------------------------------------------------------------


def test_chat_messages_add_list_ordering_and_clear(store: SafeMixStore) -> None:
    user_a = store.create_user("chat_user_a", "Chat A", "password123")
    user_b = store.create_user("chat_user_b", "Chat B", "password123")

    assert store.list_chat_messages(user_a.id) == []

    m1 = store.add_chat_message(user_a.id, "user", "Can I take Warfarin with Aspirin?", "en")
    m2 = store.add_chat_message(user_a.id, "assistant", "That is a Major bleeding risk.", "en")
    m3 = store.add_chat_message(user_a.id, "user", "What about Panadol instead?", "ur")
    m4 = store.add_chat_message(user_a.id, "assistant", "Acetaminophen is generally safer.", "ur")
    other = store.add_chat_message(user_b.id, "user", "Isolated user message", "auto")

    assert isinstance(m1, ChatMessageRecord)
    assert m1.user_id == user_a.id
    assert m1.role == "user"
    assert m1.language == "en"

    # Full list is chronological oldest -> newest
    all_a = store.list_chat_messages(user_a.id, limit=30)
    assert [m.id for m in all_a] == [m1.id, m2.id, m3.id, m4.id]

    # Limit returns the latest N messages in chronological order (oldest -> newest)
    latest_two = store.list_chat_messages(user_a.id, limit=2)
    assert [m.id for m in latest_two] == [m3.id, m4.id]

    # Isolation across users
    assert [m.id for m in store.list_chat_messages(user_b.id)] == [other.id]

    # Clear deletes only user_a's messages
    store.clear_chat_messages(user_a.id)
    assert store.list_chat_messages(user_a.id) == []
    assert [m.id for m in store.list_chat_messages(user_b.id)] == [other.id]


# ------------------------------------------------------------------
# OAuth 2.0 + PKCE S256 & Personal Access Tokens
# ------------------------------------------------------------------


def _pkce_s256(verifier: str) -> str:
    return (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .rstrip(b"=")
        .decode("ascii")
    )


def test_oauth_pkce_full_flow_and_security_checks(store: SafeMixStore) -> None:
    user = store.create_user("oauth_user", "OAuth User", "StrongPass99!")

    # Reject empty redirect URIs
    with pytest.raises(ValueError, match="redirect URI"):
        store.register_oauth_client("Empty Redirects", [])
    with pytest.raises(ValueError, match="redirect URI"):
        store.register_oauth_client("Whitespace Redirects", ["   ", ""])

    redirect_uri = "https://claude.ai/api/mcp/auth_callback"
    client = store.register_oauth_client("Claude Desktop", [redirect_uri])
    assert isinstance(client, OAuthClient)
    assert client.client_id.startswith("safemix_cli_")
    assert client.client_name == "Claude Desktop"
    assert client.redirect_uris == [redirect_uri]
    assert store.get_oauth_client(client.client_id) == client
    assert store.get_oauth_client("safemix_cli_missing") is None

    # Create PKCE authorization code
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    challenge = _pkce_s256(verifier)
    code = store.create_oauth_code(
        client_id=client.client_id,
        user_id=user.id,
        redirect_uri=redirect_uri,
        code_challenge=challenge,
        scope="read:profile write:medicines",
        ttl_seconds=300,
    )
    assert isinstance(code, str) and len(code) >= 20

    # Wrong verifier must fail (and NOT consume the code? Wait: verify error raised)
    with pytest.raises(ValueError, match="PKCE"):
        store.exchange_oauth_code(
            code=code,
            client_id=client.client_id,
            redirect_uri=redirect_uri,
            code_verifier="wrong-verifier-value-1234567890",
        )

    # Wrong client_id or redirect_uri must fail
    with pytest.raises(ValueError, match="client_id"):
        store.exchange_oauth_code(
            code=code,
            client_id="safemix_cli_wrong",
            redirect_uri=redirect_uri,
            code_verifier=verifier,
        )
    with pytest.raises(ValueError, match="redirect_uri"):
        store.exchange_oauth_code(
            code=code,
            client_id=client.client_id,
            redirect_uri="https://evil.example/cb",
            code_verifier=verifier,
        )

    # Valid exchange succeeds and returns smx_ Bearer token
    raw_token, authed_user, scope = store.exchange_oauth_code(
        code=code,
        client_id=client.client_id,
        redirect_uri=redirect_uri,
        code_verifier=verifier,
    )
    assert raw_token.startswith("smx_")
    assert authed_user == user
    assert scope == "read:profile write:medicines"

    # Bearer token verifies cleanly
    verified = store.verify_oauth_token(raw_token)
    assert verified == (user, "read:profile write:medicines")
    assert store.verify_oauth_token("smx_invalid_token") is None

    # Replay of already-used code must fail
    with pytest.raises(ValueError, match="already been used"):
        store.exchange_oauth_code(
            code=code,
            client_id=client.client_id,
            redirect_uri=redirect_uri,
            code_verifier=verifier,
        )

    # Expired code must fail
    expired_code = store.create_oauth_code(
        client_id=client.client_id,
        user_id=user.id,
        redirect_uri=redirect_uri,
        code_challenge=challenge,
        ttl_seconds=-5,
    )
    with pytest.raises(ValueError, match="expired"):
        store.exchange_oauth_code(
            code=expired_code,
            client_id=client.client_id,
            redirect_uri=redirect_uri,
            code_verifier=verifier,
        )


def test_personal_access_tokens_lifecycle(store: SafeMixStore) -> None:
    user_a = store.create_user("pat_user_a", "PAT A", "password123")
    user_b = store.create_user("pat_user_b", "PAT B", "password123")

    raw_token, info = store.issue_personal_access_token(
        user_id=user_a.id,
        label="ChatGPT Connector",
        scope="read:profile write:medicines",
        ttl_days=30,
    )
    assert raw_token.startswith("smx_")
    assert isinstance(info, OAuthTokenInfo)
    assert info.user_id == user_a.id
    assert info.label == "ChatGPT Connector"
    assert info.scope == "read:profile write:medicines"
    assert info.revoked is False

    # Verify token returns (user, scope)
    assert store.verify_oauth_token(raw_token) == (user_a, "read:profile write:medicines")

    # List tokens for user_a vs user_b
    tokens_a = store.list_oauth_tokens(user_a.id)
    assert len(tokens_a) == 1
    assert tokens_a[0] == info
    assert store.list_oauth_tokens(user_b.id) == []

    # User B cannot revoke User A's token
    assert store.revoke_oauth_token(user_b.id, info.id) is False
    assert store.verify_oauth_token(raw_token) == (user_a, "read:profile write:medicines")

    # User A revokes token; verify returns None and second revoke returns False
    assert store.revoke_oauth_token(user_a.id, info.id) is True
    assert store.revoke_oauth_token(user_a.id, info.id) is False
    assert store.verify_oauth_token(raw_token) is None

    listed_after = store.list_oauth_tokens(user_a.id)
    assert len(listed_after) == 1
    assert listed_after[0].revoked is True


# ------------------------------------------------------------------
# Graceful PostgreSQL -> SQLite Fallback
# ------------------------------------------------------------------


def test_graceful_fallback_to_sqlite_on_unreachable_postgres(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "fallback.db"
    with caplog.at_level("WARNING"):
        store = SafeMixStore(
            database_url="postgresql://invalid:invalid@127.0.0.1:1/nonexistent",
            sqlite_path=db_path,
            session_secret="fallback-secret",
        )
    try:
        assert store.backend_name == "sqlite"
        assert db_path.exists()
        assert any("falling back to SQLite" in rec.message for rec in caplog.records)
        user = store.create_user("fallback_user", "Fallback User", "pass1234")
        assert store.authenticate_user("fallback_user", "pass1234") == user
    finally:
        store.close()


# ------------------------------------------------------------------
# Doctor Summary Export Formatters (Real IMEPInferenceEngine)
# ------------------------------------------------------------------


def test_doctor_summary_exports_with_real_engine(engine: IMEPInferenceEngine) -> None:
    result = engine.screen_regimen(["Warfarin", "Aspirin"])
    unsafe_name = "Ahmed <script>alert('xss')</script> & Family"

    text_report = format_doctor_summary_text(unsafe_name, result)
    assert "SAFEMIX CLINICAL MEDICATION SCREENING SUMMARY" in text_report
    assert unsafe_name in text_report
    assert "Warfarin" in text_report
    assert "Aspirin" in text_report
    assert "Major" in text_report
    assert "PAIRWISE INTERACTION FINDINGS" in text_report

    html_report = format_doctor_summary_html(unsafe_name, result)
    assert html_report.startswith("<!DOCTYPE html>")
    assert "<script>" not in html_report
    assert "&lt;script&gt;alert(&#x27;xss&#x27;)&lt;/script&gt;" in html_report
    assert "Warfarin" in html_report
    assert "Aspirin" in html_report
    assert "Major" in html_report


# ------------------------------------------------------------------
# Catalog Brand Aliases & Pakistani Brand Resolution
# ------------------------------------------------------------------


def test_all_brand_aliases_resolve_to_available_catalog_drugs(
    engine: IMEPInferenceEngine,
) -> None:
    available_lower = {drug.strip().lower() for drug in engine.available_drugs()}
    missing = {
        brand: generic
        for brand, generic in BRAND_TO_GENERIC_ALIASES.items()
        if generic.strip().lower() not in available_lower
    }
    assert missing == {}, f"Brand alias targets missing from engine catalog: {missing}"


def test_resolve_free_text_drugs_pakistani_brands_and_sentences(
    engine: IMEPInferenceEngine,
) -> None:
    available = engine.available_drugs()

    matched, unmatched = resolve_free_text_drugs(
        ["Panadol", "Disprin", "Loprin", "Risek", "Calcee", "Lipiget"],
        available,
    )
    matched_lower = {drug.lower() for drug in matched}
    assert unmatched == []
    assert {
        "acetaminophen",
        "aspirin",
        "omeprazole",
        "calcium carbonate",
        "atorvastatin",
    }.issubset(matched_lower)

    sentence = (
        "My mother takes Panadol 500mg, Risek 20mg, Lipiget 10mg, "
        "and Loprin 75mg with Calcee daily."
    )
    sent_matched, _ = resolve_free_text_drugs(sentence, available)
    sent_lower = {drug.lower() for drug in sent_matched}
    assert {
        "acetaminophen",
        "omeprazole",
        "atorvastatin",
        "aspirin",
        "calcium carbonate",
    }.issubset(sent_lower)
