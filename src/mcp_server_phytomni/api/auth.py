# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite-backed per-user API key store and inbound auth resolver.

Classes: ApiPrincipal, CreatedApiKey, ApiKeyRecord, ApiKeyStore.
Functions: get_key_store, resolve_principal, require_principal.

Keys are stored as PBKDF2-HMAC-SHA256 with a per-key salt; the plaintext
key is returned once at creation and never persisted or logged.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import sqlite3
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import cache
from pathlib import Path
from typing import Final, TypedDict, Unpack

from fastapi import Depends, Header, HTTPException
from pydantic import BaseModel, ConfigDict

from ..config.defaults import ApiConfig
from ..runtime.request_context import bind_request_user
from ..runtime.sqlite import sqlite_connection

__all__ = [
    "ApiPrincipal",
    "CreatedApiKey",
    "ApiKeyRecord",
    "ApiKeyStore",
    "MintedRunRelayToken",
    "RunRelayTokenOptions",
    "RUN_RELAY_DEFAULT_MAX_REQUESTS",
    "RUN_RELAY_MAX_TTL_SECONDS",
    "RUN_RELAY_TOKEN_SCOPES",
    "get_key_store",
    "resolve_principal",
    "require_principal",
    "require_scope",
    "require_explicit_scope",
    "scopes_satisfy",
    "relay_scope_satisfied",
    "RELAY_RESEARCH_INPUT_SERVICE",
]

_KEY_PREFIX = "ptm_"
_PREFIX_LEN = 12
_PBKDF2_ITERATIONS = 200_000
_UNAUTHORIZED_HEADERS = {"WWW-Authenticate": "Bearer"}
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
RELAY_RESEARCH_INPUT_SERVICE = "research-input"
RUN_RELAY_TOKEN_SCOPES: Final[tuple[str, ...]] = (
    "relay:coder",
    "relay:embed",
)
_ALLOWED_RUN_RELAY_SCOPES: Final[frozenset[str]] = frozenset(
    RUN_RELAY_TOKEN_SCOPES
)
RUN_RELAY_DEFAULT_MAX_REQUESTS: Final[int] = 1000
RUN_RELAY_MAX_TTL_SECONDS: Final[int] = 86_400


def _now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def _unauthorized() -> HTTPException:
    """Build a uniform 401 with a Bearer challenge header."""
    return HTTPException(
        status_code=401,
        detail="Invalid or missing API key",
        headers=dict(_UNAUTHORIZED_HEADERS),
    )


def _is_expired(expires_at: str | None) -> bool:
    """Return True when an ISO expiry timestamp is in the past."""
    if not expires_at:
        return False
    return datetime.fromisoformat(expires_at) <= datetime.now(UTC)


def _pbkdf2(key: str, salt: str) -> str:
    """Return the hex PBKDF2-HMAC-SHA256 digest of a key and hex salt."""
    return hashlib.pbkdf2_hmac(
        "sha256", key.encode(), bytes.fromhex(salt), _PBKDF2_ITERATIONS
    ).hex()


def _serialize_scopes(scopes: Sequence[str] | None) -> str | None:
    """Serialize a scope set to JSON; None for an all-access key."""
    if not scopes:
        return None
    return json.dumps(sorted(set(scopes)))


def _parse_scopes(raw: str | None) -> frozenset[str]:
    """Parse a stored scope string; None or empty means all access."""
    if not raw:
        return frozenset()
    return frozenset(json.loads(raw))


def scopes_satisfy(granted: frozenset[str], needed: Sequence[str]) -> bool:
    """Return True when granted scopes authorize every needed scope.

    An empty granted set means all access (back-compat for keys minted
    before scopes existed). A ``relay:*`` wildcard authorizes any
    ``relay:<service>`` need.

    Args:
        granted: The principal's granted scopes (empty means all access).
        needed: The scopes a route requires.

    Returns:
        True when access is allowed, False otherwise.
    """
    if not granted:
        return True
    for scope in needed:
        if scope in granted:
            continue
        if scope.startswith("relay:") and "relay:*" in granted:
            continue
        return False
    return True


def require_explicit_scope(
    authorized: Callable[..., Awaitable[ApiPrincipal]],
    *needed: str,
) -> Callable[..., Awaitable[ApiPrincipal]]:
    """Build a dependency that rejects legacy scope-less keys."""

    async def _scoped(
        caller: ApiPrincipal = Depends(authorized),
    ) -> ApiPrincipal:
        if not caller.scopes or any(
            scope not in caller.scopes for scope in needed
        ):
            raise HTTPException(status_code=403, detail="insufficient scope")
        return caller

    return _scoped


def require_scope(
    authorized: Callable[..., Awaitable[ApiPrincipal]],
    *needed: str,
) -> Callable[..., Awaitable[ApiPrincipal]]:
    """Build a dependency that accepts legacy all-access keys."""

    async def _scoped(
        caller: ApiPrincipal = Depends(authorized),
    ) -> ApiPrincipal:
        if not scopes_satisfy(caller.scopes, needed):
            raise HTTPException(status_code=403, detail="insufficient scope")
        return caller

    return _scoped


def relay_scope_satisfied(granted: frozenset[str], service: str) -> bool:
    """Return True only when granted explicitly authorizes a relay service.

    Unlike ``scopes_satisfy``, an EMPTY granted set does NOT mean all
    access here: relay routes inject the operator's real upstream
    credentials, so a legacy scope-less key must be denied rather than
    silently granted every upstream. A ``relay:*`` wildcard authorizes
    any service; otherwise the exact ``relay:<service>`` scope is
    required.

    Args:
        granted: The principal's granted scopes (empty means deny here).
        service: The relay service the route fronts (e.g. ``llm``).

    Returns:
        True only when ``relay:<service>`` or ``relay:*`` is granted.
    """
    return f"relay:{service}" in granted or "relay:*" in granted


@dataclass(frozen=True)
class ApiPrincipal:
    """The authenticated caller resolved from a valid API key.

    Attributes:
        user_id: The user the key is bound to.
        key_prefix: The presented key's public prefix, for audit/logging.
        scopes: The granted scopes; an empty set means all access
            (back-compat for keys minted before scopes existed).
        start_key_digest: Optional 64-hex StartKey digest for ephemeral
            run-bound Relay tokens.
    """

    user_id: str
    key_prefix: str
    scopes: frozenset[str] = frozenset()
    start_key_digest: str | None = None


class RunRelayTokenOptions(TypedDict, total=False):
    """Optional deadline, request cap, scope subset, and clock overrides."""

    job_deadline_epoch: int | None
    max_requests: int
    now: datetime | None
    scopes: Sequence[str] | None


@dataclass(frozen=True)
class MintedRunRelayToken:
    """One short-lived StartKey-bound Relay token (coder+embed only)."""

    token: str = field(repr=False)
    prefix: str
    user_id: str
    start_key_digest: str
    scopes: frozenset[str]
    expires_at: str
    max_requests: int


def _validate_run_token_scopes(
    scopes: Sequence[str] | None,
) -> tuple[str, ...]:
    """Enforce that run tokens carry only coder/embed relay scopes."""
    if scopes is None:
        return RUN_RELAY_TOKEN_SCOPES
    cleaned = tuple(sorted({str(scope).strip() for scope in scopes}))
    if not cleaned or not set(cleaned).issubset(_ALLOWED_RUN_RELAY_SCOPES):
        raise ValueError(
            "run relay token scopes are strictly limited to "
            "relay:coder and relay:embed"
        )
    return cleaned


def _resolve_run_token_expiry(
    ttl_seconds: int,
    job_deadline_epoch: int | None,
    now: datetime | None,
) -> str:
    """Compute ISO expiry clamped to ``min(now + ttl, job_deadline)``."""
    if (
        isinstance(ttl_seconds, bool)
        or not isinstance(ttl_seconds, int)
        or not 1 <= ttl_seconds <= RUN_RELAY_MAX_TTL_SECONDS
    ):
        raise ValueError(f"ttl_seconds must be 1..{RUN_RELAY_MAX_TTL_SECONDS}")
    now_utc = (
        datetime.now(UTC)
        if now is None
        else (now.replace(tzinfo=UTC) if now.tzinfo is None else now)
    )
    expires_dt = now_utc + timedelta(seconds=ttl_seconds)
    if job_deadline_epoch is not None:
        if isinstance(job_deadline_epoch, bool) or not isinstance(
            job_deadline_epoch, int
        ):
            raise ValueError("job_deadline_epoch must be an integer epoch")
        deadline_dt = datetime.fromtimestamp(job_deadline_epoch, tz=UTC)
        if deadline_dt <= now_utc:
            raise ValueError("job deadline already passed")
        expires_dt = min(expires_dt, deadline_dt)
    return expires_dt.isoformat()


@dataclass(frozen=True)
class CreatedApiKey:
    """A freshly minted key; the plaintext is shown exactly once.

    Attributes:
        api_key: The full plaintext key (never persisted).
        prefix: The stored public lookup prefix.
        user_id: The bound user id.
    """

    api_key: str
    prefix: str
    user_id: str


class ApiKeyRecord(BaseModel):
    """A non-secret view of a stored key for listing.

    Carries no hash or salt so listing can never leak key material.

    Attributes:
        user_id: The bound user id.
        name: Optional human label.
        prefix: The public lookup prefix.
        created_at: ISO-8601 creation timestamp.
        revoked_at: ISO-8601 revoke timestamp, or None.
        last_used_at: ISO-8601 last successful auth, or None.
        expires_at: ISO-8601 expiry, or None.
        scopes: Granted scopes; an empty set means all access.
        active: Derived; True when neither revoked nor expired.
    """

    model_config = ConfigDict(frozen=True)

    user_id: str
    name: str | None
    prefix: str
    created_at: str
    revoked_at: str | None
    last_used_at: str | None
    expires_at: str | None
    scopes: frozenset[str] = frozenset()

    @property
    def active(self) -> bool:
        """Return True when the key is neither revoked nor expired."""
        return self.revoked_at is None and not _is_expired(self.expires_at)


class ApiKeyStore:
    """SQLite store mapping hashed API keys to user ids.

    The database must stay on a local filesystem; network filesystems
    deadlock under SQLite WAL.

    Attributes:
        db_path: Filesystem path to the SQLite database.
    """

    def __init__(self, db_path: str) -> None:
        """Initialize the store, creating the schema if needed.

        Args:
            db_path: SQLite database path for the key store.
        """
        self.db_path = str(Path(db_path))
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        with sqlite_connection(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS api_keys (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    name TEXT,
                    key_prefix TEXT NOT NULL,
                    salt TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    revoked_at TEXT,
                    last_used_at TEXT,
                    expires_at TEXT
                )
                """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_api_keys_prefix "
                "ON api_keys(key_prefix)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_api_keys_user "
                "ON api_keys(user_id)"
            )
            columns = {
                row[1] for row in conn.execute("PRAGMA table_info(api_keys)")
            }
            if "scopes" not in columns:
                conn.execute("ALTER TABLE api_keys ADD COLUMN scopes TEXT")
            if "start_key_digest" not in columns:
                conn.execute(
                    "ALTER TABLE api_keys ADD COLUMN start_key_digest TEXT"
                )
            if "max_requests" not in columns:
                conn.execute(
                    "ALTER TABLE api_keys ADD COLUMN max_requests INTEGER"
                )
            if "request_count" not in columns:
                conn.execute(
                    "ALTER TABLE api_keys "
                    "ADD COLUMN request_count INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_api_keys_start_digest "
                "ON api_keys(start_key_digest)"
            )

    def create(
        self,
        user_id: str,
        name: str | None = None,
        expires_at: datetime | None = None,
        scopes: Sequence[str] | None = None,
    ) -> CreatedApiKey:
        """Mint and persist a new key, returning the one-time plaintext.

        Args:
            user_id: The user the key authenticates.
            name: Optional human label.
            expires_at: Optional aware datetime after which the key fails.
            scopes: Optional granted scopes; None or empty mints an
                all-access key for backward compatibility.

        Returns:
            The created key; ``api_key`` is the only time the plaintext
            is available.
        """
        api_key = _KEY_PREFIX + secrets.token_urlsafe(32)
        prefix = api_key[:_PREFIX_LEN]
        salt = secrets.token_hex(16)
        with sqlite_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    user_id, name, key_prefix, salt, key_hash,
                    created_at, expires_at, scopes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    name,
                    prefix,
                    salt,
                    _pbkdf2(api_key, salt),
                    _now_iso(),
                    expires_at.isoformat() if expires_at else None,
                    _serialize_scopes(scopes),
                ),
            )
        return CreatedApiKey(api_key=api_key, prefix=prefix, user_id=user_id)

    def mint_run_relay_token(
        self,
        *,
        user_id: str,
        start_key_digest: str,
        ttl_seconds: int,
        **options: Unpack[RunRelayTokenOptions],
    ) -> MintedRunRelayToken:
        """Mint one short-lived StartKey-bound Relay token (coder+embed).

        The token is strictly confined to ``relay:coder`` and ``relay:embed``,
        expires no later than ``job_deadline_epoch`` when provided, enforces
        ``max_requests``, and is revocable by prefix or ``start_key_digest``.
        """
        clean_user = user_id.strip() if isinstance(user_id, str) else ""
        if not clean_user:
            raise ValueError("user_id must be a non-empty string")
        if not isinstance(start_key_digest, str) or not _HEX64_RE.fullmatch(
            start_key_digest
        ):
            raise ValueError("start_key_digest must be a 64-char hex sha256")
        max_requests = options.get(
            "max_requests", RUN_RELAY_DEFAULT_MAX_REQUESTS
        )
        if (
            isinstance(max_requests, bool)
            or not isinstance(max_requests, int)
            or max_requests < 1
        ):
            raise ValueError("max_requests must be a positive integer")
        granted = _validate_run_token_scopes(options.get("scopes"))
        expires_iso = _resolve_run_token_expiry(
            ttl_seconds,
            options.get("job_deadline_epoch"),
            options.get("now"),
        )
        token = _KEY_PREFIX + secrets.token_urlsafe(32)
        prefix = token[:_PREFIX_LEN]
        salt = secrets.token_hex(16)
        with sqlite_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO api_keys (
                    user_id, name, key_prefix, salt, key_hash,
                    created_at, expires_at, scopes,
                    start_key_digest, max_requests, request_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    clean_user,
                    f"ge-run:{start_key_digest[:12]}",
                    prefix,
                    salt,
                    _pbkdf2(token, salt),
                    _now_iso(),
                    expires_iso,
                    _serialize_scopes(granted),
                    start_key_digest,
                    max_requests,
                ),
            )
        return MintedRunRelayToken(
            token=token,
            prefix=prefix,
            user_id=clean_user,
            start_key_digest=start_key_digest,
            scopes=frozenset(granted),
            expires_at=expires_iso,
            max_requests=max_requests,
        )

    def revoke_run_relay_token(
        self,
        *,
        prefix: str | None = None,
        start_key_digest: str | None = None,
    ) -> int:
        """Idempotently revoke StartKey-bound run Relay token(s).

        Only rows carrying a non-null ``start_key_digest`` can be revoked by
        this helper, protecting ordinary long-lived user API keys.
        """
        if not prefix and not start_key_digest:
            raise ValueError("prefix or start_key_digest is required")
        clauses = ["revoked_at IS NULL", "start_key_digest IS NOT NULL"]
        params: list[str] = [_now_iso()]
        if prefix:
            clauses.append("key_prefix = ?")
            params.append(prefix)
        if start_key_digest:
            clauses.append("start_key_digest = ?")
            params.append(start_key_digest)
        with sqlite_connection(self.db_path) as conn:
            cursor = conn.execute(
                f"UPDATE api_keys SET revoked_at = ? "
                f"WHERE {' AND '.join(clauses)}",
                params,
            )
            return int(cursor.rowcount)

    @staticmethod
    def _record_key_usage(
        conn: sqlite3.Connection, row_id: int, max_requests: int | None
    ) -> None:
        if max_requests is None:
            conn.execute(
                "UPDATE api_keys SET last_used_at = ? WHERE id = ?",
                (_now_iso(), row_id),
            )
            return
        updated = conn.execute(
            "UPDATE api_keys "
            "SET last_used_at = ?, request_count = request_count + 1 "
            "WHERE id = ? AND revoked_at IS NULL "
            "AND request_count < max_requests",
            (_now_iso(), row_id),
        )
        if updated.rowcount == 0:
            raise HTTPException(
                status_code=429,
                detail="run relay token request cap exceeded",
            )

    def resolve_key(self, presented_key: str) -> ApiPrincipal:
        """Resolve a plaintext key to its principal or raise 401.

        Args:
            presented_key: The plaintext key supplied by the caller.

        Returns:
            The authenticated principal.

        Raises:
            HTTPException: 401 when the key is unknown, revoked, or
                expired; 429 when a run token exceeds ``max_requests``.
        """
        prefix = presented_key[:_PREFIX_LEN]
        with sqlite_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, salt, key_hash, revoked_at,
                       expires_at, scopes, start_key_digest, max_requests
                FROM api_keys WHERE key_prefix = ?
                """,
                (prefix,),
            ).fetchall()
            for row in rows:
                if not secrets.compare_digest(
                    _pbkdf2(presented_key, row[2]), row[3]
                ):
                    continue
                if row[4] is not None or _is_expired(row[5]):
                    raise _unauthorized()
                self._record_key_usage(conn, row[0], row[8])
                return ApiPrincipal(
                    user_id=row[1],
                    key_prefix=prefix,
                    scopes=_parse_scopes(row[6]),
                    start_key_digest=row[7],
                )
        raise _unauthorized()

    def list(
        self,
        user_id: str | None = None,
        active_only: bool = True,
    ) -> list[ApiKeyRecord]:
        """List stored keys without any secret material.

        Args:
            user_id: Optional filter to a single user.
            active_only: When True (default), exclude revoked and
                expired keys from the result.

        Returns:
            Non-secret key records ordered by creation time.
        """
        query = (
            "SELECT user_id, name, key_prefix, created_at, revoked_at, "
            "last_used_at, expires_at, scopes FROM api_keys"
        )
        conditions: list[str] = []
        params: list[str] = []
        if user_id is not None:
            conditions.append("user_id = ?")
            params.append(user_id)
        if active_only:
            conditions.append("revoked_at IS NULL")
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at"
        with sqlite_connection(self.db_path) as conn:
            rows = conn.execute(query, params).fetchall()
        records = [
            ApiKeyRecord(
                user_id=row[0],
                name=row[1],
                prefix=row[2],
                created_at=row[3],
                revoked_at=row[4],
                last_used_at=row[5],
                expires_at=row[6],
                scopes=_parse_scopes(row[7]),
            )
            for row in rows
        ]
        if active_only:
            records = [r for r in records if r.active]
        return records

    def revoke(self, prefix: str) -> bool:
        """Revoke the active key with the given prefix.

        Args:
            prefix: The public key prefix to revoke.

        Returns:
            True when an active key was revoked, False otherwise.
        """
        with sqlite_connection(self.db_path) as conn:
            cursor = conn.execute(
                "UPDATE api_keys SET revoked_at = ? "
                "WHERE key_prefix = ? AND revoked_at IS NULL",
                (_now_iso(), prefix),
            )
            return cursor.rowcount > 0


@cache
def get_key_store(db_path: str) -> ApiKeyStore:
    """Return a process-cached store for a resolved database path.

    Args:
        db_path: SQLite database path for the key store.

    Returns:
        A shared ``ApiKeyStore`` so the schema is initialized once.
    """
    return ApiKeyStore(str(Path(db_path).resolve()))


def _extract_token(
    authorization: str | None, x_api_key: str | None
) -> str | None:
    """Pull the presented key from Bearer or X-API-Key headers."""
    if authorization and authorization.startswith("Bearer "):
        token = authorization.removeprefix("Bearer ").strip()
        return token or None
    if x_api_key:
        token = x_api_key.strip()
        return token or None
    return None


def resolve_principal(
    store: ApiKeyStore,
    authorization: str | None,
    x_api_key: str | None,
) -> ApiPrincipal:
    """Resolve a request's credentials to a principal or raise 401.

    Args:
        store: The key store to validate against.
        authorization: Raw ``Authorization`` header value, if any.
        x_api_key: Raw ``X-API-Key`` header value, if any.

    Returns:
        The authenticated principal.

    Raises:
        HTTPException: 401 when credentials are missing or invalid.
    """
    token = _extract_token(authorization, x_api_key)
    if token is None:
        raise _unauthorized()
    return store.resolve_key(token)


async def require_principal(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> ApiPrincipal:
    """FastAPI dependency resolving the caller from request headers.

    Args:
        authorization: Bearer authorization header.
        x_api_key: Alternative X-API-Key header.

    Returns:
        The authenticated principal for the configured key store.
    """
    store = get_key_store(ApiConfig().API_KEYS_DB_PATH)
    principal = resolve_principal(store, authorization, x_api_key)
    # Bind for downstream handlers/wrappers. request_context_middleware
    # brackets this contextvar (bound to None then reset on request
    # exit), so no explicit reset is needed here.
    bind_request_user(principal.user_id)
    return principal
