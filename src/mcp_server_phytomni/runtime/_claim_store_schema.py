# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additive SQLite schema, controlled file I/O, and cursor helpers."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import os
import secrets
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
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
from ..storage.path_policy import (
    RunIdentity,
    safe_path_segment,
    task_output_key,
    task_tmp_key,
)
from .claim_projection import (
    DEFAULT_STREAM_CHUNK_BYTES,
    BundleOffsetIndex,
    EncodedBundleSummary,
    encode_bundle_stream,
    iter_canonical_bundle_chunks,
)
from .execution_json_artifact_v2 import MAX_INLINE_JSON_ARTIFACT_BYTES
from .execution_store_support_v2 import (
    initialize_execution_v2_store,
    validate_optional_aware_iso8601,
)
from .sqlite import sqlite_transaction

_CLAIM_TASK_NAME: Final[str] = "claim_evidence"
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
    expected = hmac.new(
        secret, encoded.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    padding = "=" * (-len(encoded) % 4)
    try:
        raw = base64.urlsafe_b64decode(encoded + padding)
        parsed = load_strict_json_bytes(raw)
    except (ValueError, CanonicalJsonError):
        return None
    return _parse_cursor_dict(parsed)


def build_controlled_relpaths(
    *,
    owner_id: str,
    record_key: str,
    filename: str,
    created_at: datetime,
) -> tuple[str, str]:
    """Build final and temporary relative keys using storage.path_policy."""
    safe_owner = safe_path_segment(owner_id, "anonymous")
    safe_run = safe_path_segment(f"claim-{record_key[:24]}", "claim")
    safe_name = safe_path_segment(filename, "bundle.json")
    utc_time = (
        created_at.replace(tzinfo=UTC)
        if created_at.tzinfo is None
        else created_at.astimezone(UTC)
    )
    identity = RunIdentity(
        user_id=safe_owner,
        run_id=safe_run,
        created_at=utc_time,
    )
    final_relpath = f"{task_output_key(identity, _CLAIM_TASK_NAME)}{safe_name}"
    tmp_name = f"{safe_name}.tmp-{secrets.token_hex(6)}"
    tmp_relpath = task_tmp_key(identity, _CLAIM_TASK_NAME, tmp_name)
    return final_relpath, tmp_relpath


def resolve_controlled_path(storage_root: Path, relpath: str) -> Path:
    """Resolve a controlled relative key while blocking traversal/symlinks."""
    if not relpath or relpath.startswith(("/", "\\")) or "\\" in relpath:
        raise ValueError("invalid_storage_key")
    if ".." in relpath.split("/"):
        raise ValueError("invalid_storage_key")
    root_resolved = storage_root.resolve()
    candidate = root_resolved / relpath
    probe = root_resolved
    for segment in Path(relpath).parts:
        probe = probe / segment
        if probe.is_symlink():
            raise ValueError("invalid_storage_key")
    resolved = candidate.resolve()
    if not resolved.is_relative_to(root_resolved):
        raise ValueError("invalid_storage_key")
    return resolved


def iter_file_chunks(
    path: Path, chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES
) -> Iterator[bytes]:
    """Yield bounded byte chunks from one local controlled file."""
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            yield chunk


def verify_file_digest(
    path: Path,
    *,
    expected_size: int,
    expected_sha256: str,
    chunk_size: int = DEFAULT_STREAM_CHUNK_BYTES,
) -> bool:
    """Re-read a controlled file in bounded chunks and verify size/SHA-256."""
    hasher = hashlib.sha256()
    actual_size = 0
    for chunk in iter_file_chunks(path, chunk_size):
        actual_size += len(chunk)
        hasher.update(chunk)
    return (
        actual_size == expected_size and hasher.hexdigest() == expected_sha256
    )


def _unlink_quietly(path: Path) -> None:
    with contextlib.suppress(OSError):
        path.unlink()


def write_verified_bundle_file(
    storage_root: Path,
    final_relpath: str,
    tmp_relpath: str,
    bundle: EvidenceBundle,
) -> EncodedBundleSummary:
    """Stream canonical bundle to temp file, verify read-back, then swap."""
    final_path = resolve_controlled_path(storage_root, final_relpath)
    tmp_path = resolve_controlled_path(storage_root, tmp_relpath)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tmp_path.open("wb") as handle:
            summary = encode_bundle_stream(bundle, handle.write)
            handle.flush()
            os.fsync(handle.fileno())
        if not verify_file_digest(
            tmp_path,
            expected_size=summary.size_bytes,
            expected_sha256=summary.content_sha256,
        ):
            raise RuntimeError("bundle_write_verification_failed")
        os.replace(tmp_path, final_path)
        return summary
    except BaseException:
        _unlink_quietly(tmp_path)
        _unlink_quietly(final_path)
        raise


def write_verified_index_file(
    storage_root: Path,
    final_relpath: str,
    tmp_relpath: str,
    index: BundleOffsetIndex,
) -> None:
    """Atomically persist and verify the compact byte-offset slice index."""
    final_path = resolve_controlled_path(storage_root, final_relpath)
    tmp_path = resolve_controlled_path(storage_root, tmp_relpath)
    tmp_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    raw = canonical_json_bytes(index.to_payload())
    expected_sha = hashlib.sha256(raw).hexdigest()
    try:
        with tmp_path.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        if not verify_file_digest(
            tmp_path, expected_size=len(raw), expected_sha256=expected_sha
        ):
            raise RuntimeError("index_write_verification_failed")
        os.replace(tmp_path, final_path)
    except BaseException:
        _unlink_quietly(tmp_path)
        _unlink_quietly(final_path)
        raise


def read_index_file(storage_root: Path, relpath: str) -> dict[str, Any]:
    """Load and strictly parse a controlled compact byte-offset index."""
    path = resolve_controlled_path(storage_root, relpath)
    parsed = load_strict_json_bytes(path.read_bytes())
    if not isinstance(parsed, dict):
        raise ValueError("invalid_index_format")
    return parsed


def read_bundle_items_at(
    storage_root: Path,
    relpath: str,
    spans: Sequence[Sequence[int]],
) -> list[dict[str, Any]]:
    """Seek and decode requested item slices from one controlled file."""
    path = resolve_controlled_path(storage_root, relpath)
    items: list[dict[str, Any]] = []
    with path.open("rb") as handle:
        for span in spans:
            if len(span) != 2:
                raise ValueError("invalid_index_span")
            offset, length = int(span[0]), int(span[1])
            handle.seek(offset)
            raw = handle.read(length)
            if len(raw) != length:
                raise ValueError("truncated_bundle_slice")
            parsed = load_strict_json_bytes(raw)
            if not isinstance(parsed, dict):
                raise ValueError("invalid_bundle_item")
            items.append(parsed)
    return items


def remove_controlled_file(storage_root: Path, relpath: str | None) -> bool:
    """Delete one controlled file safely if it exists."""
    if not relpath:
        return False
    try:
        path = resolve_controlled_path(storage_root, relpath)
    except ValueError:
        return False
    if not path.is_file():
        return False
    try:
        path.unlink()
    except OSError:
        return False
    return True


def purge_unreferenced_files(
    storage_root: Path, referenced_relpaths: set[str]
) -> int:
    """Delete temp residue and unreferenced files under ``storage_root``."""
    base = storage_root / "agent_data"
    if not base.exists():
        return 0
    root_resolved = storage_root.resolve()
    removed = 0
    for path in sorted(base.rglob("*"), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        rel = path.resolve().relative_to(root_resolved).as_posix()
        if rel in referenced_relpaths and ".tmp-" not in path.name:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            continue
    return removed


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
