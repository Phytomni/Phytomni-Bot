# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additive SQLite schema, cursor signing, and page/expiry helpers."""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from ..contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    load_strict_json_bytes,
)
from ..contracts.claim_evidence import (
    AnswerIdentity,
    EvidenceBundle,
    EvidencePage,
    EvidenceRef,
    compute_page_sha256,
)
from ._claim_store_io import (
    DEFAULT_TMP_GRACE_SECONDS,
    build_controlled_relpaths,
    iter_file_chunks,
    purge_unreferenced_files,
    read_bundle_items_at,
    read_index_file,
    remove_controlled_file,
    resolve_controlled_path,
    slice_indexed_spans,
    slice_inline_json_items,
    verify_file_digest,
    write_bundle_if_absent,
    write_index_if_absent,
    write_verified_bundle_file,
    write_verified_index_file,
)
from .claim_projection import (
    BundleOffsetIndex,
    encode_bundle_stream,
    iter_canonical_bundle_chunks,
)
from .execution_json_artifact_v2 import MAX_INLINE_JSON_ARTIFACT_BYTES
from .execution_store_support_v2 import (
    initialize_execution_v2_store,
    validate_optional_aware_iso8601,
)
from .sqlite import sqlite_transaction

_CURSOR_SECRET_KEY: Final[str] = "cursor_hmac_key"

_CREATE_CLAIM_META = """
CREATE TABLE IF NOT EXISTS claim_evidence_meta (
    meta_key TEXT PRIMARY KEY,
    meta_value TEXT NOT NULL
)
"""

_CREATE_CLAIM_RECORDS = """
CREATE TABLE IF NOT EXISTS claim_evidence_records (
    record_key TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL,
    tenant_id TEXT,
    identity_kind TEXT NOT NULL CHECK (identity_kind IN ('v2', 'non_v2')),
    execution_id TEXT,
    message_id TEXT,
    output_revision INTEGER,
    answer_id TEXT,
    run_id TEXT,
    session_id TEXT,
    answer_sha256 TEXT NOT NULL,
    verification_id TEXT NOT NULL,
    record_kind TEXT NOT NULL,
    parent_verification_id TEXT,
    claim_count INTEGER NOT NULL CHECK (claim_count >= 0),
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    canonical_sha256 TEXT NOT NULL,
    canonical_size_bytes INTEGER NOT NULL CHECK (canonical_size_bytes >= 0),
    canonical_storage_mode TEXT NOT NULL CHECK (
        canonical_storage_mode IN (
            'execution_json_v2', 'sqlite_inline', 'file'
        )
    ),
    canonical_target_id TEXT,
    canonical_inline_blob BLOB,
    canonical_file_relpath TEXT,
    material_manifest_json TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT,
    tombstoned_at TEXT,
    CHECK (
        (identity_kind = 'v2'
            AND execution_id IS NOT NULL
            AND message_id IS NOT NULL
            AND output_revision IS NOT NULL
            AND answer_id IS NULL)
        OR
        (identity_kind = 'non_v2'
            AND execution_id IS NULL
            AND message_id IS NULL
            AND output_revision IS NULL
            AND answer_id IS NOT NULL
            AND (run_id IS NOT NULL OR session_id IS NOT NULL))
    ),
    CHECK (
        (canonical_storage_mode = 'execution_json_v2'
            AND canonical_target_id IS NOT NULL
            AND canonical_inline_blob IS NULL
            AND canonical_file_relpath IS NULL)
        OR
        (canonical_storage_mode = 'sqlite_inline'
            AND canonical_inline_blob IS NOT NULL
            AND canonical_target_id IS NULL
            AND canonical_file_relpath IS NULL)
        OR
        (canonical_storage_mode = 'file'
            AND canonical_file_relpath IS NOT NULL
            AND canonical_inline_blob IS NULL
            AND canonical_target_id IS NULL)
    )
)
"""

_CREATE_CLAIM_VIEWS = """
CREATE TABLE IF NOT EXISTS claim_evidence_views (
    record_key TEXT NOT NULL,
    view_id TEXT NOT NULL,
    artifact_id TEXT NOT NULL UNIQUE,
    owner_id TEXT NOT NULL,
    tenant_id TEXT,
    content_sha256 TEXT NOT NULL,
    size_bytes INTEGER NOT NULL CHECK (size_bytes >= 0),
    claim_count INTEGER NOT NULL CHECK (claim_count >= 0),
    row_count INTEGER NOT NULL CHECK (row_count >= 0),
    redacted_material_count INTEGER NOT NULL DEFAULT 0 CHECK (
        redacted_material_count >= 0
    ),
    missing_reasons_json TEXT NOT NULL DEFAULT '[]',
    storage_mode TEXT NOT NULL CHECK (
        storage_mode IN (
            'execution_json_v2',
            'sqlite_inline',
            'file',
            'canonical_alias'
        )
    ),
    artifact_target_id TEXT,
    inline_blob BLOB,
    file_relpath TEXT,
    index_relpath TEXT,
    created_at TEXT NOT NULL,
    expires_at TEXT,
    PRIMARY KEY (record_key, view_id),
    CHECK (
        (storage_mode = 'execution_json_v2'
            AND artifact_target_id IS NOT NULL
            AND inline_blob IS NULL
            AND file_relpath IS NULL)
        OR
        (storage_mode = 'sqlite_inline'
            AND inline_blob IS NOT NULL
            AND artifact_target_id IS NULL
            AND file_relpath IS NULL)
        OR
        (storage_mode = 'file'
            AND file_relpath IS NOT NULL
            AND inline_blob IS NULL
            AND artifact_target_id IS NULL)
        OR
        (storage_mode = 'canonical_alias'
            AND redacted_material_count = 0
            AND inline_blob IS NULL
            AND artifact_target_id IS NULL
            AND file_relpath IS NULL)
    )
)
"""

_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS idx_claim_evidence_records_owner_ver "
    "ON claim_evidence_records(owner_id, verification_id)",
    "CREATE INDEX IF NOT EXISTS idx_claim_evidence_records_expires "
    "ON claim_evidence_records(expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_claim_evidence_views_artifact "
    "ON claim_evidence_views(artifact_id)",
)


@dataclass(frozen=True, slots=True)
class CursorScope:
    """Ownership, identity, record, view, and digest bound to a cursor."""

    owner_id: str
    tenant_id: str | None
    identity_key: str
    verification_id: str
    view_id: str
    content_sha256: str


@dataclass(frozen=True, slots=True)
class CursorPayload:
    """Verified cursor binding query shape, offset, and ``CursorScope``."""

    query_kind: str
    claim_id: str | None
    offset: int
    scope: CursorScope


def init_claim_store_schema(db_path: str) -> None:
    """Initialize execution V2 tables and additive claim-evidence tables."""
    initialize_execution_v2_store(db_path)
    with sqlite_transaction(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(_CREATE_CLAIM_META)
        connection.execute(_CREATE_CLAIM_RECORDS)
        existing_cols = {
            row[1]
            for row in connection.execute(
                "PRAGMA table_info(claim_evidence_records)"
            )
        }
        if "material_manifest_json" not in existing_cols:
            connection.execute(
                "ALTER TABLE claim_evidence_records "
                "ADD COLUMN material_manifest_json TEXT"
            )
        connection.execute(_CREATE_CLAIM_VIEWS)
        for statement in _INDEX_DDL:
            connection.execute(statement)
        connection.commit()


def get_or_create_cursor_secret(
    db_path: str, override: bytes | None = None
) -> bytes:
    """Return caller-supplied or persisted random HMAC key for cursors."""
    if override is not None:
        if len(override) < 16:
            raise ValueError("cursor_secret must be at least 16 bytes")
        return override
    with sqlite_transaction(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")
        row = connection.execute(
            "SELECT meta_value FROM claim_evidence_meta WHERE meta_key = ?",
            (_CURSOR_SECRET_KEY,),
        ).fetchone()
        if row is not None:
            return bytes.fromhex(str(row[0]))
        generated = secrets.token_bytes(32)
        connection.execute(
            "INSERT INTO claim_evidence_meta (meta_key, meta_value) "
            "VALUES (?, ?)",
            (_CURSOR_SECRET_KEY, generated.hex()),
        )
        connection.commit()
        return generated


def encode_cursor(payload: CursorPayload, secret: bytes) -> str:
    """Encode and HMAC-sign an opaque cursor token."""
    scope = payload.scope
    body = canonical_json_bytes(
        {
            "v": 1,
            "q": payload.query_kind,
            "c": payload.claim_id,
            "o": payload.offset,
            "w": scope.owner_id,
            "t": scope.tenant_id,
            "a": scope.identity_key,
            "r": scope.verification_id,
            "i": scope.view_id,
            "h": scope.content_sha256,
        }
    )
    encoded = base64.urlsafe_b64encode(body).decode("ascii").rstrip("=")
    sig = hmac.new(secret, encoded.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{encoded}.{sig}"


def _is_optional_str(value: Any) -> bool:
    return value is None or isinstance(value, str)


def _parse_cursor_dict(parsed: Any) -> CursorPayload | None:
    if not isinstance(parsed, dict) or parsed.get("v") != 1:
        return None
    query_kind = parsed.get("q")
    offset = parsed.get("o")
    if (
        query_kind not in ("inventory", "detail")
        or isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset < 0
    ):
        return None
    str_fields = ("w", "a", "r", "i", "h")
    if not all(isinstance(parsed.get(k), str) for k in str_fields):
        return None
    if not _is_optional_str(parsed.get("c")) or not _is_optional_str(
        parsed.get("t")
    ):
        return None
    return CursorPayload(
        query_kind=query_kind,
        claim_id=parsed.get("c"),
        offset=offset,
        scope=CursorScope(
            owner_id=parsed["w"],
            tenant_id=parsed.get("t"),
            identity_key=parsed["a"],
            verification_id=parsed["r"],
            view_id=parsed["i"],
            content_sha256=parsed["h"],
        ),
    )


def decode_cursor(token: str, secret: bytes) -> CursorPayload | None:
    """Decode and verify HMAC for an opaque cursor token, or return None."""
    if not isinstance(token, str) or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) != 2 or not parts[0] or not parts[1]:
        return None
    encoded, sig = parts
    try:
        encoded_bytes = encoded.encode("ascii")
        sig_bytes = sig.encode("ascii")
        expected_bytes = (
            hmac.new(secret, encoded_bytes, hashlib.sha256)
            .hexdigest()
            .encode("ascii")
        )
    except (UnicodeEncodeError, TypeError):
        return None
    if not hmac.compare_digest(sig_bytes, expected_bytes):
        return None
    padding = "=" * (-len(encoded) % 4)
    try:
        raw = base64.urlsafe_b64decode(encoded + padding)
        parsed = load_strict_json_bytes(raw)
    except (ValueError, CanonicalJsonError):
        return None
    return _parse_cursor_dict(parsed)


def normalize_utc(value: datetime) -> datetime:
    """Return a datetime normalized to UTC."""
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def parse_iso_utc(value: str) -> datetime:
    """Parse an ISO-8601 timestamp normalized to UTC."""
    return normalize_utc(datetime.fromisoformat(value.replace("Z", "+00:00")))


def resolve_expires_at(
    expires_at: str | datetime | None,
    ttl_seconds: int | None,
    now: datetime,
) -> str | None:
    """Resolve mutually exclusive expiry timestamp or TTL into UTC ISO."""
    if expires_at is not None and ttl_seconds is not None:
        raise ValueError("expires_at and ttl_seconds are mutually exclusive")
    if ttl_seconds is not None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        return (now + timedelta(seconds=ttl_seconds)).isoformat()
    if expires_at is None:
        return None
    if isinstance(expires_at, datetime):
        return normalize_utc(expires_at).isoformat()
    validated = validate_optional_aware_iso8601(
        expires_at, field_name="expires_at"
    )
    return None if validated is None else parse_iso_utc(validated).isoformat()


def measure_inline_or_none(
    bundle: EvidenceBundle,
) -> tuple[bytes | None, int, str]:
    """Buffer canonical bytes only up to 16 MiB while always hashing."""
    buf: bytearray | None = bytearray()
    hasher = hashlib.sha256()
    total = 0
    for chunk in iter_canonical_bundle_chunks(bundle):
        total += len(chunk)
        hasher.update(chunk)
        if buf is not None:
            if total <= MAX_INLINE_JSON_ARTIFACT_BYTES:
                buf.extend(chunk)
            else:
                buf = None
    return (None if buf is None else bytes(buf)), total, hasher.hexdigest()


def encode_noop_index(bundle: EvidenceBundle) -> BundleOffsetIndex:
    """Compute a compact slice index without writing a duplicate bundle."""

    def _discard(_chunk: bytes) -> None:
        return

    return encode_bundle_stream(bundle, _discard).index


def build_evidence_page(
    ref: EvidenceRef,
    query: tuple[str, str | None, str | None],
    view_digest: tuple[str, str],
    window: tuple[int, int, int],
    items: list[dict[str, Any]],
) -> EvidencePage:
    """Construct and digest-validate one closed ``EvidencePage``."""
    query_kind, claim_id, next_cursor = query
    view_id, content_sha256 = view_digest
    offset, limit, total = window
    body: dict[str, Any] = {
        "schema_version": 2,
        "view": query_kind,
        "claim_id": claim_id,
        "answer_identity": ref.answer_identity.model_dump(mode="json"),
        "verification_id": ref.verification_id,
        "content_sha256": content_sha256,
        "view_id": view_id,
        "offset": offset,
        "limit": limit,
        "total": total,
        "items": items,
        "next_cursor": next_cursor,
    }
    body["page_sha256"] = compute_page_sha256(body)
    return EvidencePage.model_validate(body)


def validate_non_v2_binding(
    identity: AnswerIdentity,
    run_id: str | None,
    session_id: str | None,
) -> None:
    """Require an explicit run or session binding for non-V2 records."""
    if identity.kind == "non_v2" and not (
        (run_id and run_id.strip()) or (session_id and session_id.strip())
    ):
        raise ValueError("non-V2 bundle requires run_id or session_id")


def build_evidence_ref(
    artifact_id: str,
    bundle: EvidenceBundle,
    view_id: str,
    size_bytes: int,
    content_sha256: str,
) -> EvidenceRef:
    """Build a closed ``EvidenceRef`` from verified slot metadata."""
    return EvidenceRef(
        kind="artifact",
        id=artifact_id,
        artifact_type="claim_evidence",
        schema_version=2,
        answer_identity=bundle.answer_identity,
        verification_id=bundle.verification_id,
        view_id=view_id,
        claim_count=bundle.claim_count,
        row_count=bundle.row_count,
        size_bytes=size_bytes,
        content_sha256=content_sha256,
    )


def cursor_matches(parsed: CursorPayload, expected: CursorPayload) -> bool:
    """Return whether a decoded cursor matches query, claim, and scope."""
    return (
        parsed.query_kind == expected.query_kind
        and parsed.claim_id == expected.claim_id
        and parsed.scope == expected.scope
    )


def slot_files(
    file_relpath: str | None, index_relpath: str | None
) -> list[str]:
    """Return non-empty controlled relative paths owned by a stored slot."""
    return [path for path in (file_relpath, index_relpath) if path]


def check_canonical_identity_match(
    stored: tuple[str, int, str, str | None, str],
    incoming: tuple[str, int, str, str | None, str],
) -> bool:
    """Return whether stored and incoming canonical record headers match."""
    return stored == incoming


__all__ = [
    "CursorPayload",
    "CursorScope",
    "DEFAULT_TMP_GRACE_SECONDS",
    "build_controlled_relpaths",
    "build_evidence_page",
    "build_evidence_ref",
    "check_canonical_identity_match",
    "cursor_matches",
    "decode_cursor",
    "encode_cursor",
    "encode_noop_index",
    "get_or_create_cursor_secret",
    "init_claim_store_schema",
    "iter_file_chunks",
    "measure_inline_or_none",
    "normalize_utc",
    "parse_iso_utc",
    "purge_unreferenced_files",
    "read_bundle_items_at",
    "read_index_file",
    "remove_controlled_file",
    "resolve_controlled_path",
    "resolve_expires_at",
    "slice_indexed_spans",
    "slice_inline_json_items",
    "slot_files",
    "validate_non_v2_binding",
    "verify_file_digest",
    "write_bundle_if_absent",
    "write_index_if_absent",
    "write_verified_bundle_file",
    "write_verified_index_file",
]
