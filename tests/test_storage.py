"""Tests for SafeMix v5 persistent storage, HMAC sessions, exports, and catalog brand aliases."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.catalog import BRAND_TO_GENERIC_ALIASES, resolve_free_text_drugs
from src.inference import IMEPInferenceEngine
from src.storage import (
    HistoryEntry,
    SafeMixStore,
    UserProfile,
    build_demo_session_state,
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
    assert user.is_demo is False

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
# HMAC Session Tokens & Demo Rehydration
# ------------------------------------------------------------------


def test_hmac_session_tokens_and_demo_rehydration(store: SafeMixStore) -> None:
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

    # Demo user token rehydrates without DB lookup
    demo_user, demo_meds, demo_history = build_demo_session_state()
    assert demo_user.id == -1
    assert demo_user.username == "demo_patient"
    assert demo_user.display_name == "Ahmed (Demo Patient)"
    assert demo_user.is_demo is True
    assert demo_meds == ["Warfarin", "Aspirin", "Metformin", "Atorvastatin"]
    assert len(demo_history) == 2
    assert all(isinstance(entry, HistoryEntry) for entry in demo_history)

    demo_token = store.create_session_token(demo_user, ttl_seconds=3600)
    rehydrated = store.verify_session_token(demo_token)
    assert rehydrated is not None
    assert rehydrated.is_demo is True
    assert rehydrated.id == -1
    assert rehydrated.username == "demo_patient"
    assert store.get_user_by_id(-1) is None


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
