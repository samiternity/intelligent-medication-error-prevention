"""Persistent user storage, HMAC session tokens, chat memory, OAuth 2.0/PKCE, and doctor export formatters."""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import sqlite3
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import bcrypt

try:
    import psycopg
except ImportError:  # pragma: no cover - optional if psycopg is absent
    psycopg = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_USERNAME_RE = re.compile(r"^[a-zA-Z0-9_.-]{3,32}$")
_MIN_PASSWORD_LEN = 6
_MAX_PASSWORD_BYTES = 64
_SEVERITY_RANK: dict[str, int] = {"Major": 3, "Moderate": 2, "Minor": 1, "None": 0}


@dataclass(frozen=True)
class UserProfile:
    """Authenticated SafeMix user profile."""

    id: int
    username: str
    display_name: str
    preferred_language: str = "auto"
    ui_mode: str = "patient"


@dataclass(frozen=True)
class HistoryEntry:
    """Single persisted medication safety screening entry for a user."""

    id: int
    user_id: int
    drugs: list[str]
    max_risk: float
    top_severity: str
    summary_text: str
    source: str
    created_at: str


@dataclass(frozen=True)
class ChatMessageRecord:
    """Single persisted website chat message for a user."""

    id: int
    user_id: int
    role: str
    content: str
    language: str
    created_at: str


@dataclass(frozen=True)
class OAuthClient:
    """Registered OAuth 2.0 public client for remote MCP connectors."""

    client_id: str
    client_name: str
    redirect_uris: list[str]
    created_at: str


@dataclass(frozen=True)
class OAuthTokenInfo:
    """Metadata for an issued OAuth 2.0 or personal access Bearer token."""

    id: int
    user_id: int
    client_id: str
    label: str
    scope: str
    created_at: str
    expires_at: str
    revoked: bool


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with second precision."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _epoch_to_iso(epoch_seconds: int) -> str:
    """Convert Unix epoch seconds into an ISO-8601 UTC timestamp string."""
    return datetime.fromtimestamp(int(epoch_seconds), tz=timezone.utc).isoformat(
        timespec="seconds"
    )


def _hash_token(raw_token: str) -> str:
    """Return the SHA-256 hex digest of a raw Bearer token."""
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _b64url_encode(data: bytes) -> str:
    """Encode raw bytes into unpadded URL-safe Base64."""
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(encoded: str) -> bytes:
    """Decode unpadded URL-safe Base64 back to raw bytes."""
    padding = "=" * (-len(encoded) % 4)
    return base64.urlsafe_b64decode(encoded + padding)


class SafeMixStore:
    """Dual-backend (PostgreSQL with automatic SQLite fallback) store for SafeMix user data."""

    def __init__(
        self,
        database_url: str | None = None,
        sqlite_path: str | Path = "data/safemix_app.db",
        session_secret: str | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._sqlite_path = Path(sqlite_path)
        self._session_secret: str = (
            session_secret
            or os.environ.get("SAFEMIX_SESSION_SECRET")
            or secrets.token_hex(32)
        )
        self._conn: Any = None
        self.backend_name: str = "sqlite"

        cleaned_url = (database_url or "").strip()
        if cleaned_url and psycopg is not None:
            try:
                self._conn = psycopg.connect(
                    cleaned_url,
                    sslmode="require",
                    connect_timeout=5,
                    prepare_threshold=None,
                )
                self.backend_name = "postgres"
            except Exception as exc:
                logger.warning(
                    "PostgreSQL connection failed (%s); falling back to SQLite at %s.",
                    exc,
                    self._sqlite_path,
                )
                self._conn = None
                self.backend_name = "sqlite"
        elif cleaned_url and psycopg is None:
            logger.warning(
                "psycopg is not installed; falling back to SQLite at %s.",
                self._sqlite_path,
            )

        if self._conn is None:
            self._init_sqlite_connection()

        self._init_schema()

    def _init_sqlite_connection(self) -> None:
        """Open the SQLite database connection, creating parent directories if needed."""
        path_str = str(self._sqlite_path)
        if path_str != ":memory:":
            self._sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(path_str, check_same_thread=False)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self.backend_name = "sqlite"

    def _translate_sql(self, sql: str) -> str:
        """Translate `?` parameter placeholders to `%s` when connected to PostgreSQL."""
        if self.backend_name == "postgres":
            return sql.replace("?", "%s")
        return sql

    def _execute(
        self,
        sql: str,
        params: Sequence[Any] = (),
        *,
        commit: bool = False,
    ) -> Any:
        """Execute a parameterized SQL statement across SQLite or PostgreSQL."""
        translated = self._translate_sql(sql)
        with self._lock:
            cursor = self._conn.cursor()
            try:
                cursor.execute(translated, tuple(params))
                if commit:
                    self._conn.commit()
                return cursor
            except Exception:
                self._conn.rollback()
                raise

    def _init_schema(self) -> None:
        """Create required tables idempotently on either PostgreSQL or SQLite."""
        pk = (
            "SERIAL PRIMARY KEY"
            if self.backend_name == "postgres"
            else "INTEGER PRIMARY KEY AUTOINCREMENT"
        )
        statements = [
            f"""
            CREATE TABLE IF NOT EXISTS users (
                id {pk},
                username TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                preferred_language TEXT NOT NULL DEFAULT 'auto',
                ui_mode TEXT NOT NULL DEFAULT 'patient',
                created_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS saved_medicines (
                id {pk},
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                drug_name TEXT NOT NULL,
                added_at TEXT NOT NULL,
                UNIQUE(user_id, drug_name)
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS check_history (
                id {pk},
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                drugs_json TEXT NOT NULL,
                max_risk DOUBLE PRECISION NOT NULL,
                top_severity TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'manual',
                created_at TEXT NOT NULL
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS chat_messages (
                id {pk},
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'auto',
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS oauth_clients (
                client_id TEXT PRIMARY KEY,
                client_name TEXT NOT NULL,
                redirect_uris_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS oauth_codes (
                code TEXT PRIMARY KEY,
                client_id TEXT NOT NULL REFERENCES oauth_clients(client_id) ON DELETE CASCADE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                redirect_uri TEXT NOT NULL,
                code_challenge TEXT NOT NULL,
                scope TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                used INTEGER NOT NULL DEFAULT 0
            )
            """,
            f"""
            CREATE TABLE IF NOT EXISTS oauth_tokens (
                id {pk},
                token_hash TEXT NOT NULL UNIQUE,
                user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                client_id TEXT NOT NULL,
                label TEXT NOT NULL,
                scope TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                revoked INTEGER NOT NULL DEFAULT 0
            )
            """,
        ]
        with self._lock:
            cursor = self._conn.cursor()
            try:
                for stmt in statements:
                    cursor.execute(stmt)
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cursor.close()

    def close(self) -> None:
        """Close the underlying database connection."""
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    # ------------------------------------------------------------------
    # Authentication & User Profiles
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_user(row: tuple[Any, ...]) -> UserProfile:
        return UserProfile(
            id=int(row[0]),
            username=str(row[1]),
            display_name=str(row[2]),
            preferred_language=str(row[3]),
            ui_mode=str(row[4]),
        )

    def create_user(
        self,
        username: str,
        display_name: str,
        password: str,
    ) -> UserProfile:
        """Validate credentials, hash password with bcrypt, and persist a new user."""
        cleaned_username = (username or "").strip()
        if not _USERNAME_RE.fullmatch(cleaned_username):
            raise ValueError(
                "Username must be 3-32 characters using only letters, digits, '_', '.', or '-'."
            )

        cleaned_display = (display_name or "").strip()
        if not cleaned_display:
            raise ValueError("Display name must not be empty.")

        if not isinstance(password, str):
            raise ValueError("Password must be a string.")
        password_bytes = password.encode("utf-8")
        if len(password) < _MIN_PASSWORD_LEN or len(password_bytes) < _MIN_PASSWORD_LEN:
            raise ValueError(f"Password must be at least {_MIN_PASSWORD_LEN} characters.")
        if len(password_bytes) > _MAX_PASSWORD_BYTES:
            raise ValueError(
                f"Password must be at most {_MAX_PASSWORD_BYTES} UTF-8 bytes."
            )

        with self._lock:
            existing_cur = self._execute(
                "SELECT id FROM users WHERE LOWER(username) = LOWER(?)",
                (cleaned_username,),
            )
            existing = existing_cur.fetchone()
            existing_cur.close()
            if existing is not None:
                raise ValueError(f"Username '{cleaned_username}' is already taken.")

            password_hash = bcrypt.hashpw(password_bytes, bcrypt.gensalt()).decode("utf-8")
            created_at = _utc_now_iso()

            try:
                if self.backend_name == "postgres":
                    cur = self._execute(
                        """
                        INSERT INTO users (
                            username, display_name, password_hash,
                            preferred_language, ui_mode, created_at
                        )
                        VALUES (?, ?, ?, 'auto', 'patient', ?)
                        RETURNING id
                        """,
                        (cleaned_username, cleaned_display, password_hash, created_at),
                        commit=True,
                    )
                    user_id = int(cur.fetchone()[0])
                    cur.close()
                else:
                    cur = self._execute(
                        """
                        INSERT INTO users (
                            username, display_name, password_hash,
                            preferred_language, ui_mode, created_at
                        )
                        VALUES (?, ?, ?, 'auto', 'patient', ?)
                        """,
                        (cleaned_username, cleaned_display, password_hash, created_at),
                        commit=True,
                    )
                    user_id = int(cur.lastrowid)
                    cur.close()
            except Exception as exc:
                msg = str(exc).lower()
                if "unique" in msg or "duplicate" in msg:
                    raise ValueError(
                        f"Username '{cleaned_username}' is already taken."
                    ) from exc
                raise

        return UserProfile(
            id=user_id,
            username=cleaned_username,
            display_name=cleaned_display,
            preferred_language="auto",
            ui_mode="patient",
        )

    def authenticate_user(self, username: str, password: str) -> UserProfile | None:
        """Verify username and password, returning `UserProfile` or `None` on failure."""
        cleaned_username = (username or "").strip()
        if not cleaned_username or not isinstance(password, str) or not password:
            return None

        password_bytes = password.encode("utf-8")
        if len(password_bytes) > _MAX_PASSWORD_BYTES:
            return None

        cur = self._execute(
            """
            SELECT id, username, display_name, preferred_language, ui_mode, password_hash
            FROM users
            WHERE LOWER(username) = LOWER(?)
            """,
            (cleaned_username,),
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None

        stored_hash = str(row[5]).encode("utf-8")
        try:
            if not bcrypt.checkpw(password_bytes, stored_hash):
                return None
        except ValueError:
            return None

        return self._row_to_user(row[:5])

    def get_user_by_id(self, user_id: int) -> UserProfile | None:
        """Fetch a persisted user by integer primary key, or `None` if not found."""
        cur = self._execute(
            """
            SELECT id, username, display_name, preferred_language, ui_mode
            FROM users
            WHERE id = ?
            """,
            (int(user_id),),
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        return self._row_to_user(row)

    # ------------------------------------------------------------------
    # HMAC Session Tokens
    # ------------------------------------------------------------------

    def _sign_payload(self, payload_b64: str) -> str:
        digest = hmac.new(
            self._session_secret.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
        return _b64url_encode(digest)

    def create_session_token(self, user: UserProfile, ttl_seconds: int = 86400) -> str:
        """Create an HMAC-SHA256 signed session token encoding user identity and expiry."""
        payload = {
            "uid": int(user.id),
            "u": user.username,
            "dn": user.display_name,
            "lang": user.preferred_language,
            "mode": user.ui_mode,
            "exp": int(time.time()) + int(ttl_seconds),
        }
        payload_bytes = json.dumps(
            payload, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        payload_b64 = _b64url_encode(payload_bytes)
        sig_b64 = self._sign_payload(payload_b64)
        return f"{payload_b64}.{sig_b64}"

    def verify_session_token(self, token: str) -> UserProfile | None:
        """Verify an HMAC session token's signature and expiry, returning `UserProfile` or `None`."""
        if not isinstance(token, str) or "." not in token:
            return None
        parts = token.split(".")
        if len(parts) != 2:
            return None

        payload_b64, sig_b64 = parts
        if not payload_b64 or not sig_b64:
            return None

        expected_sig = self._sign_payload(payload_b64)
        if not hmac.compare_digest(sig_b64, expected_sig):
            return None

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception:
            return None

        if not isinstance(payload, dict):
            return None

        exp = payload.get("exp")
        if not isinstance(exp, (int, float)) or exp <= time.time():
            return None

        uid = payload.get("uid")
        if not isinstance(uid, int) or isinstance(uid, bool):
            return None
        return self.get_user_by_id(uid)

    # ------------------------------------------------------------------
    # Medicine Cabinet & Check History CRUD
    # ------------------------------------------------------------------

    def get_saved_medicines(self, user_id: int) -> list[str]:
        """Return the user's saved medicine cabinet in insertion order."""
        cur = self._execute(
            "SELECT drug_name FROM saved_medicines WHERE user_id = ? ORDER BY id ASC",
            (int(user_id),),
        )
        rows = cur.fetchall()
        cur.close()
        return [str(row[0]) for row in rows]

    def set_saved_medicines(self, user_id: int, drugs: list[str]) -> list[str]:
        """Replace the user's saved medicine cabinet with deduplicated drug names."""
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw in drugs:
            name = (raw or "").strip()
            if not name:
                continue
            key = name.lower()
            if key not in seen:
                seen.add(key)
                cleaned.append(name)

        now = _utc_now_iso()
        with self._lock:
            cursor = self._conn.cursor()
            try:
                cursor.execute(
                    self._translate_sql("DELETE FROM saved_medicines WHERE user_id = ?"),
                    (int(user_id),),
                )
                insert_sql = self._translate_sql(
                    "INSERT INTO saved_medicines (user_id, drug_name, added_at) VALUES (?, ?, ?)"
                )
                for drug_name in cleaned:
                    cursor.execute(insert_sql, (int(user_id), drug_name, now))
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cursor.close()

        return cleaned

    def add_history_entry(
        self,
        user_id: int,
        drugs: list[str],
        max_risk: float,
        top_severity: str,
        summary_text: str,
        source: str = "manual",
    ) -> HistoryEntry:
        """Persist a medication screening history entry and return the created record."""
        cleaned_drugs = [(d or "").strip() for d in drugs if (d or "").strip()]
        drugs_json = json.dumps(cleaned_drugs)
        created_at = _utc_now_iso()
        risk_val = float(max_risk)
        sev_val = (top_severity or "None").strip()
        summary_val = (summary_text or "").strip()
        source_val = (source or "manual").strip()

        with self._lock:
            if self.backend_name == "postgres":
                cur = self._execute(
                    """
                    INSERT INTO check_history (
                        user_id, drugs_json, max_risk, top_severity,
                        summary_text, source, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    RETURNING id
                    """,
                    (
                        int(user_id),
                        drugs_json,
                        risk_val,
                        sev_val,
                        summary_val,
                        source_val,
                        created_at,
                    ),
                    commit=True,
                )
                entry_id = int(cur.fetchone()[0])
                cur.close()
            else:
                cur = self._execute(
                    """
                    INSERT INTO check_history (
                        user_id, drugs_json, max_risk, top_severity,
                        summary_text, source, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(user_id),
                        drugs_json,
                        risk_val,
                        sev_val,
                        summary_val,
                        source_val,
                        created_at,
                    ),
                    commit=True,
                )
                entry_id = int(cur.lastrowid)
                cur.close()

        return HistoryEntry(
            id=entry_id,
            user_id=int(user_id),
            drugs=cleaned_drugs,
            max_risk=risk_val,
            top_severity=sev_val,
            summary_text=summary_val,
            source=source_val,
            created_at=created_at,
        )

    def list_history(self, user_id: int, limit: int = 25) -> list[HistoryEntry]:
        """Return recent screening history entries for a user, newest first."""
        safe_limit = max(1, int(limit))
        cur = self._execute(
            """
            SELECT id, user_id, drugs_json, max_risk, top_severity,
                   summary_text, source, created_at
            FROM check_history
            WHERE user_id = ?
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """,
            (int(user_id), safe_limit),
        )
        rows = cur.fetchall()
        cur.close()

        entries: list[HistoryEntry] = []
        for row in rows:
            try:
                parsed_drugs = json.loads(str(row[2]))
                if not isinstance(parsed_drugs, list):
                    parsed_drugs = []
            except json.JSONDecodeError:
                parsed_drugs = []
            entries.append(
                HistoryEntry(
                    id=int(row[0]),
                    user_id=int(row[1]),
                    drugs=[str(d) for d in parsed_drugs],
                    max_risk=float(row[3]),
                    top_severity=str(row[4]),
                    summary_text=str(row[5]),
                    source=str(row[6]),
                    created_at=str(row[7]),
                )
            )
        return entries

    def delete_history_entry(self, user_id: int, entry_id: int) -> bool:
        """Delete a single history entry owned by `user_id`; returns True if deleted."""
        cur = self._execute(
            "DELETE FROM check_history WHERE id = ? AND user_id = ?",
            (int(entry_id), int(user_id)),
            commit=True,
        )
        deleted = (cur.rowcount or 0) > 0
        cur.close()
        return deleted

    # ------------------------------------------------------------------
    # Persistent Website Chat Memory
    # ------------------------------------------------------------------

    def add_chat_message(
        self,
        user_id: int,
        role: str,
        content: str,
        language: str = "auto",
    ) -> ChatMessageRecord:
        """Persist a website chat message for `user_id` and return the created record."""
        cleaned_role = (role or "").strip()
        if not cleaned_role:
            raise ValueError("Chat message role must not be empty.")
        cleaned_content = (content or "").strip()
        if not cleaned_content:
            raise ValueError("Chat message content must not be empty.")
        cleaned_language = (language or "auto").strip() or "auto"
        created_at = _utc_now_iso()

        with self._lock:
            if self.backend_name == "postgres":
                cur = self._execute(
                    """
                    INSERT INTO chat_messages (user_id, role, content, language, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    RETURNING id
                    """,
                    (
                        int(user_id),
                        cleaned_role,
                        cleaned_content,
                        cleaned_language,
                        created_at,
                    ),
                    commit=True,
                )
                msg_id = int(cur.fetchone()[0])
                cur.close()
            else:
                cur = self._execute(
                    """
                    INSERT INTO chat_messages (user_id, role, content, language, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        int(user_id),
                        cleaned_role,
                        cleaned_content,
                        cleaned_language,
                        created_at,
                    ),
                    commit=True,
                )
                msg_id = int(cur.lastrowid)
                cur.close()

        return ChatMessageRecord(
            id=msg_id,
            user_id=int(user_id),
            role=cleaned_role,
            content=cleaned_content,
            language=cleaned_language,
            created_at=created_at,
        )

    def list_chat_messages(self, user_id: int, limit: int = 30) -> list[ChatMessageRecord]:
        """Return the latest `limit` chat messages for `user_id` in chronological order."""
        safe_limit = max(1, int(limit))
        cur = self._execute(
            """
            SELECT id, user_id, role, content, language, created_at
            FROM chat_messages
            WHERE user_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (int(user_id), safe_limit),
        )
        rows = list(cur.fetchall())
        cur.close()
        rows.reverse()

        return [
            ChatMessageRecord(
                id=int(row[0]),
                user_id=int(row[1]),
                role=str(row[2]),
                content=str(row[3]),
                language=str(row[4]),
                created_at=str(row[5]),
            )
            for row in rows
        ]

    def clear_chat_messages(self, user_id: int) -> None:
        """Delete all persisted chat messages belonging to `user_id`."""
        cur = self._execute(
            "DELETE FROM chat_messages WHERE user_id = ?",
            (int(user_id),),
            commit=True,
        )
        cur.close()

    # ------------------------------------------------------------------
    # OAuth 2.0 + PKCE & Personal Connect Tokens
    # ------------------------------------------------------------------

    def register_oauth_client(
        self,
        client_name: str,
        redirect_uris: list[str],
    ) -> OAuthClient:
        """Register an OAuth 2.0 public client with validated non-empty redirect URIs."""
        cleaned_uris: list[str] = []
        seen: set[str] = set()
        for raw_uri in redirect_uris:
            uri = (raw_uri or "").strip()
            if uri and uri not in seen:
                seen.add(uri)
                cleaned_uris.append(uri)
        if not cleaned_uris:
            raise ValueError("At least one non-empty redirect URI is required.")

        cleaned_name = (client_name or "").strip() or "SafeMix OAuth Client"
        client_id = f"safemix_cli_{secrets.token_hex(12)}"
        created_at = _utc_now_iso()

        cur = self._execute(
            """
            INSERT INTO oauth_clients (client_id, client_name, redirect_uris_json, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (client_id, cleaned_name, json.dumps(cleaned_uris), created_at),
            commit=True,
        )
        cur.close()

        return OAuthClient(
            client_id=client_id,
            client_name=cleaned_name,
            redirect_uris=cleaned_uris,
            created_at=created_at,
        )

    def get_oauth_client(self, client_id: str) -> OAuthClient | None:
        """Look up a registered OAuth 2.0 client by `client_id`, or `None` if absent."""
        cleaned_id = (client_id or "").strip()
        if not cleaned_id:
            return None
        cur = self._execute(
            """
            SELECT client_id, client_name, redirect_uris_json, created_at
            FROM oauth_clients
            WHERE client_id = ?
            """,
            (cleaned_id,),
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None
        try:
            parsed_uris = json.loads(str(row[2]))
            if not isinstance(parsed_uris, list):
                parsed_uris = []
        except json.JSONDecodeError:
            parsed_uris = []
        return OAuthClient(
            client_id=str(row[0]),
            client_name=str(row[1]),
            redirect_uris=[str(u) for u in parsed_uris],
            created_at=str(row[3]),
        )

    def create_oauth_code(
        self,
        client_id: str,
        user_id: int,
        redirect_uri: str,
        code_challenge: str,
        scope: str = "read:profile write:medicines",
        ttl_seconds: int = 300,
    ) -> str:
        """Create a short-lived PKCE S256 authorization code for a registered OAuth client."""
        client = self.get_oauth_client(client_id)
        if client is None:
            raise ValueError(f"Unknown OAuth client '{client_id}'.")
        cleaned_redirect = (redirect_uri or "").strip()
        if cleaned_redirect not in client.redirect_uris:
            raise ValueError("Redirect URI is not registered for this OAuth client.")
        cleaned_challenge = (code_challenge or "").strip()
        if not cleaned_challenge:
            raise ValueError("PKCE code_challenge must not be empty.")
        if self.get_user_by_id(user_id) is None:
            raise ValueError(f"Unknown user_id {user_id}.")

        cleaned_scope = (scope or "read:profile write:medicines").strip() or (
            "read:profile write:medicines"
        )
        code = secrets.token_urlsafe(32)
        expires_at = int(time.time()) + int(ttl_seconds)

        cur = self._execute(
            """
            INSERT INTO oauth_codes (
                code, client_id, user_id, redirect_uri,
                code_challenge, scope, expires_at, used
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 0)
            """,
            (
                code,
                client.client_id,
                int(user_id),
                cleaned_redirect,
                cleaned_challenge,
                cleaned_scope,
                expires_at,
            ),
            commit=True,
        )
        cur.close()
        return code

    def _insert_oauth_token(
        self,
        *,
        user_id: int,
        client_id: str,
        label: str,
        scope: str,
        ttl_days: int = 30,
    ) -> tuple[str, OAuthTokenInfo]:
        """Generate a `smx_` Bearer token, persist its SHA-256 hash, and return `(raw, info)`."""
        raw_token = f"smx_{secrets.token_urlsafe(32)}"
        token_hash = _hash_token(raw_token)
        created_at = _utc_now_iso()
        expires_ts = int(time.time()) + int(ttl_days) * 86400

        with self._lock:
            if self.backend_name == "postgres":
                cur = self._execute(
                    """
                    INSERT INTO oauth_tokens (
                        token_hash, user_id, client_id, label,
                        scope, created_at, expires_at, revoked
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                    RETURNING id
                    """,
                    (
                        token_hash,
                        int(user_id),
                        client_id,
                        label,
                        scope,
                        created_at,
                        expires_ts,
                    ),
                    commit=True,
                )
                token_id = int(cur.fetchone()[0])
                cur.close()
            else:
                cur = self._execute(
                    """
                    INSERT INTO oauth_tokens (
                        token_hash, user_id, client_id, label,
                        scope, created_at, expires_at, revoked
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        token_hash,
                        int(user_id),
                        client_id,
                        label,
                        scope,
                        created_at,
                        expires_ts,
                    ),
                    commit=True,
                )
                token_id = int(cur.lastrowid)
                cur.close()

        info = OAuthTokenInfo(
            id=token_id,
            user_id=int(user_id),
            client_id=client_id,
            label=label,
            scope=scope,
            created_at=created_at,
            expires_at=_epoch_to_iso(expires_ts),
            revoked=False,
        )
        return raw_token, info

    def exchange_oauth_code(
        self,
        code: str,
        client_id: str,
        redirect_uri: str,
        code_verifier: str,
    ) -> tuple[str, UserProfile, str]:
        """Verify an OAuth 2.0 authorization code + PKCE S256 verifier and issue a Bearer token."""
        cleaned_code = (code or "").strip()
        if not cleaned_code:
            raise ValueError("Authorization code must not be empty.")
        if not isinstance(code_verifier, str) or not code_verifier:
            raise ValueError("PKCE code_verifier must not be empty.")

        try:
            verifier_bytes = code_verifier.encode("ascii")
        except UnicodeEncodeError as exc:
            raise ValueError("PKCE code_verifier must be ASCII.") from exc

        computed_challenge = (
            base64.urlsafe_b64encode(hashlib.sha256(verifier_bytes).digest())
            .rstrip(b"=")
            .decode("ascii")
        )

        with self._lock:
            cur = self._execute(
                """
                SELECT client_id, user_id, redirect_uri, code_challenge,
                       scope, expires_at, used
                FROM oauth_codes
                WHERE code = ?
                """,
                (cleaned_code,),
            )
            row = cur.fetchone()
            cur.close()

            if row is None:
                raise ValueError("Invalid authorization code.")

            row_client_id = str(row[0])
            row_user_id = int(row[1])
            row_redirect_uri = str(row[2])
            row_challenge = str(row[3])
            row_scope = str(row[4])
            row_expires_at = int(row[5])
            row_used = int(row[6])

            if row_used != 0:
                raise ValueError("Authorization code has already been used.")
            if row_expires_at <= int(time.time()):
                raise ValueError("Authorization code has expired.")
            if row_client_id != (client_id or "").strip():
                raise ValueError("OAuth client_id mismatch.")
            if row_redirect_uri != (redirect_uri or "").strip():
                raise ValueError("OAuth redirect_uri mismatch.")
            if not hmac.compare_digest(computed_challenge, row_challenge):
                raise ValueError("PKCE code_verifier verification failed.")

            user = self.get_user_by_id(row_user_id)
            if user is None:
                raise ValueError("Associated user no longer exists.")

            client = self.get_oauth_client(row_client_id)
            label = client.client_name if client is not None else row_client_id

            mark_cur = self._execute(
                "UPDATE oauth_codes SET used = 1 WHERE code = ?",
                (cleaned_code,),
                commit=True,
            )
            mark_cur.close()

            raw_token, _ = self._insert_oauth_token(
                user_id=user.id,
                client_id=row_client_id,
                label=label,
                scope=row_scope,
                ttl_days=30,
            )

        return raw_token, user, row_scope

    def issue_personal_access_token(
        self,
        user_id: int,
        label: str = "AI Connector",
        scope: str = "read:profile write:medicines",
        ttl_days: int = 30,
    ) -> tuple[str, OAuthTokenInfo]:
        """Issue a personal `smx_` Bearer token for direct remote MCP connector auth."""
        if self.get_user_by_id(user_id) is None:
            raise ValueError(f"Unknown user_id {user_id}.")
        cleaned_label = (label or "AI Connector").strip() or "AI Connector"
        cleaned_scope = (scope or "read:profile write:medicines").strip() or (
            "read:profile write:medicines"
        )
        return self._insert_oauth_token(
            user_id=int(user_id),
            client_id="personal",
            label=cleaned_label,
            scope=cleaned_scope,
            ttl_days=int(ttl_days),
        )

    def verify_oauth_token(self, raw_token: str) -> tuple[UserProfile, str] | None:
        """Verify a raw Bearer token, returning `(UserProfile, scope)` if valid and active."""
        if not isinstance(raw_token, str):
            return None
        cleaned = raw_token.strip()
        if not cleaned:
            return None

        token_hash = _hash_token(cleaned)
        cur = self._execute(
            """
            SELECT user_id, scope, expires_at, revoked
            FROM oauth_tokens
            WHERE token_hash = ?
            """,
            (token_hash,),
        )
        row = cur.fetchone()
        cur.close()
        if row is None:
            return None

        user_id = int(row[0])
        scope = str(row[1])
        expires_at = int(row[2])
        revoked = int(row[3])
        if revoked != 0 or expires_at <= int(time.time()):
            return None

        user = self.get_user_by_id(user_id)
        if user is None:
            return None
        return user, scope

    def list_oauth_tokens(self, user_id: int) -> list[OAuthTokenInfo]:
        """List all OAuth and personal access tokens belonging to `user_id`, newest first."""
        cur = self._execute(
            """
            SELECT id, user_id, client_id, label, scope, created_at, expires_at, revoked
            FROM oauth_tokens
            WHERE user_id = ?
            ORDER BY id DESC
            """,
            (int(user_id),),
        )
        rows = cur.fetchall()
        cur.close()
        return [
            OAuthTokenInfo(
                id=int(row[0]),
                user_id=int(row[1]),
                client_id=str(row[2]),
                label=str(row[3]),
                scope=str(row[4]),
                created_at=str(row[5]),
                expires_at=_epoch_to_iso(int(row[6])),
                revoked=bool(row[7]),
            )
            for row in rows
        ]

    def revoke_oauth_token(self, user_id: int, token_id: int) -> bool:
        """Revoke an active token owned by `user_id`; returns True if newly revoked."""
        cur = self._execute(
            """
            UPDATE oauth_tokens
            SET revoked = 1
            WHERE id = ? AND user_id = ? AND revoked = 0
            """,
            (int(token_id), int(user_id)),
            commit=True,
        )
        revoked = (cur.rowcount or 0) > 0
        cur.close()
        return revoked


# ------------------------------------------------------------------
# Doctor Summary Export Formatters
# ------------------------------------------------------------------


def _extract_result_overview(result: Any) -> tuple[list[str], list[Any], float, str]:
    """Extract drugs, risk-sorted pair analyses, max risk, and top severity from a screening result."""
    drugs = list(getattr(result, "drugs", []) or [])
    pairs = sorted(
        list(getattr(result, "pair_analyses", []) or []),
        key=lambda p: float(getattr(p, "risk_index", 0.0)),
        reverse=True,
    )
    if pairs:
        max_risk = max(float(getattr(p, "risk_index", 0.0)) for p in pairs)
        top_severity = max(
            (str(getattr(p, "severity_label", "Minor")) for p in pairs),
            key=lambda s: _SEVERITY_RANK.get(s, 0),
        )
    else:
        max_risk = 0.0
        top_severity = "None"
    return drugs, pairs, max_risk, top_severity


def format_doctor_summary_text(user_name: str, result: Any) -> str:
    """Format a `RegimenScreeningResult` as a clean plain-text report for clinicians or patients."""
    drugs, pairs, max_risk, top_severity = _extract_result_overview(result)
    guardrails = getattr(result, "guardrails", None)
    recommendations: dict[str, list[Any]] = dict(getattr(result, "recommendations", {}) or {})
    generated_at = _utc_now_iso()

    lines: list[str] = [
        "SAFEMIX CLINICAL MEDICATION SCREENING SUMMARY",
        "=" * 48,
        f"Patient: {user_name or 'Unspecified'}",
        f"Generated (UTC): {generated_at}",
        f"Screened Regimen ({len(drugs)}): {', '.join(drugs) if drugs else 'None'}",
        f"Overall Max Risk Index: {max_risk:.2f} | Highest Severity: {top_severity}",
        "",
        "PAIRWISE INTERACTION FINDINGS",
        "-" * 48,
    ]

    if not pairs:
        lines.append("No drug pairs evaluated.")
    else:
        for pair in pairs:
            drug_a = getattr(pair, "drug_a", "")
            drug_b = getattr(pair, "drug_b", "")
            sev = getattr(pair, "severity_label", "Unknown")
            risk = float(getattr(pair, "risk_index", 0.0))
            prob = float(getattr(pair, "ddi_prob", 0.0))
            tier = getattr(pair, "confidence_tier", "")
            mech = getattr(pair, "clinical_mechanism", None)
            lines.append(
                f"- {drug_a} + {drug_b}: {sev} | Risk Index {risk:.2f} | "
                f"P(DDI) {prob:.2f} | {tier}"
            )
            if mech:
                lines.append(f"  Mechanism: {mech}")

    lines.extend(["", "CLINICAL GUARDRAILS", "-" * 48])
    atc_dups = list(getattr(guardrails, "atc_duplicates", []) or [])
    lasa_alerts = list(getattr(guardrails, "lasa_alerts", []) or [])
    stacking_alerts = list(getattr(guardrails, "stacking_alerts", []) or [])

    if not atc_dups and not lasa_alerts and not stacking_alerts:
        lines.append("No ATC duplicate-therapy, ISMP LASA, or stacking alerts.")
    else:
        for dup in atc_dups:
            lines.append(
                f"- [ATC Duplicate] {dup.drug_a} + {dup.drug_b} "
                f"(ATC {dup.shared_code}, Level {dup.level}): {dup.class_description}"
            )
        for lasa in lasa_alerts:
            lines.append(
                f"- [LASA {lasa.risk_tier}] {lasa.drug_a} / {lasa.drug_b}: {lasa.note}"
            )
        for stack in stacking_alerts:
            stack_drugs = ", ".join(getattr(stack, "drugs", ()))
            lines.append(
                f"- [Stacking {stack.severity}] {stack.title} ({stack_drugs}): {stack.mechanism}"
            )

    lines.extend(["", "SAFER ALTERNATIVE SUGGESTIONS", "-" * 48])
    has_recs = False
    for offending_drug, recs in recommendations.items():
        for rec in recs:
            has_recs = True
            delta = float(getattr(rec, "delta_max_risk", 0.0))
            new_max = float(getattr(rec, "new_regimen_max_risk", 0.0))
            note = getattr(rec, "clinical_note", "")
            lines.append(
                f"- Replace {offending_drug} -> {rec.candidate_drug} "
                f"(New Max Risk: {new_max:.2f}, Delta: {delta:+.2f})"
            )
            if note:
                lines.append(f"  Note: {note}")
    if not has_recs:
        lines.append("No alternative substitutions required or available.")

    lines.extend(
        [
            "",
            "Disclaimer: Decision-support summary only. Do not stop or change "
            "prescribed medications without consulting a licensed clinician.",
        ]
    )
    return "\n".join(lines)


def format_doctor_summary_html(user_name: str, result: Any) -> str:
    """Format a `RegimenScreeningResult` as a self-contained, escaped, printable HTML report."""
    drugs, pairs, max_risk, top_severity = _extract_result_overview(result)
    guardrails = getattr(result, "guardrails", None)
    recommendations: dict[str, list[Any]] = dict(getattr(result, "recommendations", {}) or {})
    generated_at = _utc_now_iso()

    esc = html.escape
    patient_html = esc(user_name or "Unspecified")
    regimen_html = esc(", ".join(drugs) if drugs else "None")

    pair_rows: list[str] = []
    for pair in pairs:
        drug_a = esc(str(getattr(pair, "drug_a", "")))
        drug_b = esc(str(getattr(pair, "drug_b", "")))
        sev = esc(str(getattr(pair, "severity_label", "Unknown")))
        risk = float(getattr(pair, "risk_index", 0.0))
        prob = float(getattr(pair, "ddi_prob", 0.0))
        tier = esc(str(getattr(pair, "confidence_tier", "")))
        mech = getattr(pair, "clinical_mechanism", None)
        mech_html = esc(str(mech)) if mech else "&mdash;"
        pair_rows.append(
            "<tr>"
            f"<td><strong>{drug_a} + {drug_b}</strong></td>"
            f"<td>{sev}</td>"
            f"<td>{risk:.2f}</td>"
            f"<td>{prob:.2f}</td>"
            f"<td>{tier}</td>"
            f"<td>{mech_html}</td>"
            "</tr>"
        )

    pairs_section = (
        "<table><thead><tr>"
        "<th>Drug Pair</th><th>Severity</th><th>Risk Index</th>"
        "<th>P(DDI)</th><th>Confidence</th><th>Clinical Mechanism</th>"
        "</tr></thead><tbody>"
        + "".join(pair_rows)
        + "</tbody></table>"
        if pair_rows
        else "<p>No drug pairs evaluated.</p>"
    )

    guardrail_items: list[str] = []
    for dup in list(getattr(guardrails, "atc_duplicates", []) or []):
        guardrail_items.append(
            f"<li><strong>ATC Duplicate:</strong> {esc(dup.drug_a)} + {esc(dup.drug_b)} "
            f"(<code>{esc(dup.shared_code)}</code>, Level {int(dup.level)}) &mdash; "
            f"{esc(dup.class_description)}</li>"
        )
    for lasa in list(getattr(guardrails, "lasa_alerts", []) or []):
        guardrail_items.append(
            f"<li><strong>LASA ({esc(lasa.risk_tier)}):</strong> "
            f"{esc(lasa.drug_a)} / {esc(lasa.drug_b)} &mdash; {esc(lasa.note)}</li>"
        )
    for stack in list(getattr(guardrails, "stacking_alerts", []) or []):
        stack_drugs = esc(", ".join(getattr(stack, "drugs", ())))
        guardrail_items.append(
            f"<li><strong>Stacking ({esc(stack.severity)}):</strong> "
            f"{esc(stack.title)} ({stack_drugs}) &mdash; {esc(stack.mechanism)}</li>"
        )

    guardrails_section = (
        f"<ul>{''.join(guardrail_items)}</ul>"
        if guardrail_items
        else "<p>No ATC duplicate-therapy, ISMP LASA, or stacking alerts.</p>"
    )

    rec_items: list[str] = []
    for offending_drug, recs in recommendations.items():
        for rec in recs:
            delta = float(getattr(rec, "delta_max_risk", 0.0))
            new_max = float(getattr(rec, "new_regimen_max_risk", 0.0))
            note = esc(str(getattr(rec, "clinical_note", "")))
            rec_items.append(
                f"<li>Replace <strong>{esc(str(offending_drug))}</strong> &rarr; "
                f"<strong>{esc(str(rec.candidate_drug))}</strong> "
                f"(New Max Risk: {new_max:.2f}, Delta: {delta:+.2f})"
                + (f"<br><small>{note}</small>" if note else "")
                + "</li>"
            )

    recs_section = (
        f"<ul>{''.join(rec_items)}</ul>"
        if rec_items
        else "<p>No alternative substitutions required or available.</p>"
    )

    return (
        "<!DOCTYPE html>"
        "<html lang=\"en\"><head><meta charset=\"utf-8\">"
        "<title>SafeMix Clinical Medication Screening Summary</title>"
        "<style>"
        "body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;"
        "color:#1f2937;max-width:900px;margin:24px auto;padding:0 16px;line-height:1.5;}"
        "h1{font-size:1.5rem;margin-bottom:4px;color:#0f172a;}"
        "h2{font-size:1.1rem;margin-top:24px;border-bottom:1px solid #cbd5e1;padding-bottom:4px;}"
        ".meta{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;padding:12px 16px;}"
        "table{width:100%;border-collapse:collapse;margin-top:8px;font-size:0.92rem;}"
        "th,td{border:1px solid #cbd5e1;padding:8px;text-align:left;vertical-align:top;}"
        "th{background:#f1f5f9;}"
        ".disclaimer{margin-top:28px;font-size:0.85rem;color:#475569;border-top:1px solid #e2e8f0;padding-top:10px;}"
        "@media print{body{margin:0;max-width:none;}}"
        "</style></head><body>"
        "<h1>SafeMix Clinical Medication Screening Summary</h1>"
        "<div class=\"meta\">"
        f"<p><strong>Patient:</strong> {patient_html}<br>"
        f"<strong>Generated (UTC):</strong> {esc(generated_at)}<br>"
        f"<strong>Screened Regimen ({len(drugs)}):</strong> {regimen_html}<br>"
        f"<strong>Overall Max Risk Index:</strong> {max_risk:.2f} | "
        f"<strong>Highest Severity:</strong> {esc(top_severity)}</p>"
        "</div>"
        f"<h2>Pairwise Interaction Findings</h2>{pairs_section}"
        f"<h2>Clinical Guardrails</h2>{guardrails_section}"
        f"<h2>Safer Alternative Suggestions</h2>{recs_section}"
        "<p class=\"disclaimer\">Decision-support summary only. Do not stop or modify "
        "prescribed therapy without consulting a licensed physician or pharmacist.</p>"
        "</body></html>"
    )
