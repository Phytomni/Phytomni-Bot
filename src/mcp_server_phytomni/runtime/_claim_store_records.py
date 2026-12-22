# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite row, blob, and error helpers for ClaimEvidenceStore."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

from ..contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
    load_strict_json_bytes,
)
from ..contracts.claim_evidence import (
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    EvidenceBundle,
    parse_bundle,
)
from ._claim_store_schema import (
    remove_controlled_file,
    resolve_controlled_path,
)
from .claim_projection import (
    DEFAULT_STREAM_CHUNK_BYTES,
    MaterialManifestEntry,
    MaterialType,
    ProjectedBundle,
    SourceChannel,
    extract_material_manifest,
)
from .sqlite import sqlite_transaction

JSON_MEDIA_TYPE: Final[str] = "application/json"
CLAIM_ARTIFACT_ROLE: Final[str] = "claim_evidence"
CANONICAL_ARTIFACT_ROLE: Final[str] = "claim_evidence_canonical"

SQL_SELECT_RECORD = (
    "SELECT record_key, owner_id, tenant_id, identity_kind, execution_id, "
    "message_id, output_revision, answer_id, run_id, session_id, "
    "answer_sha256, verification_id, record_kind, parent_verification_id, "
    "claim_count, row_count, canonical_sha256, canonical_size_bytes, "
    "canonical_storage_mode, canonical_target_id, canonical_file_relpath, "
    "created_at, expires_at, tombstoned_at, material_manifest_json "
    "FROM claim_evidence_records WHERE verification_id = ?"
)

SQL_SELECT_RECORD_BY_KEY = (
    "SELECT record_key, owner_id, tenant_id, identity_kind, execution_id, "
    "message_id, output_revision, answer_id, run_id, session_id, "
    "answer_sha256, verification_id, record_kind, parent_verification_id, "
    "claim_count, row_count, canonical_sha256, canonical_size_bytes, "
    "canonical_storage_mode, canonical_target_id, canonical_file_relpath, "
    "created_at, expires_at, tombstoned_at, material_manifest_json "
    "FROM claim_evidence_records WHERE record_key = ?"
)

SQL_SELECT_VIEW = (
    "SELECT record_key, view_id, artifact_id, owner_id, tenant_id, "
    "content_sha256, size_bytes, claim_count, row_count, "
    "redacted_material_count, missing_reasons_json, storage_mode, "
    "artifact_target_id, file_relpath, index_relpath, expires_at "
    "FROM claim_evidence_views WHERE record_key = ? AND view_id = ?"
)


class ClaimStoreError(RuntimeError):
    """Base error exposing only a controlled reason code, never paths."""

    def __init__(self, reason_code: str) -> None:
        super().__init__(reason_code)
        self.reason_code = reason_code


class ClaimAccessDeniedError(ClaimStoreError):
    """Raised when ownership, tenant, tombstone, or view auth fails."""


class ClaimRecordExpiredError(ClaimStoreError):
    """Raised when a verification record or view has expired."""


class ClaimStoreConflictError(ClaimStoreError):
    """Raised when the same record key is published with different bytes."""


class ClaimCursorError(ClaimStoreError):
    """Raised when a pagination cursor is invalid or cross-bound."""


class ClaimStoreIntegrityError(ClaimStoreError):
    """Raised when write-then-read or stream digest verification fails."""


class ClaimNotFoundError(ClaimStoreError):
    """Raised when a requested record, view, or claim does not exist."""


@dataclass(frozen=True, slots=True)
class StoredSlot:
    """Internal descriptor for one persisted inline or controlled-file slot."""

    mode: str
    size_bytes: int
    content_sha256: str
    target_id: str | None = None
    inline_blob: bytes | None = None
    file_relpath: str | None = None
    index_relpath: str | None = None


@dataclass(frozen=True, slots=True)
class BlobCheck:
    """Parameterized query specification for inline BLOB verification."""

    sql_len: str
    sql_chunk: str
    params: tuple[object, ...]
    expected_size: int
    expected_sha256: str


@dataclass(frozen=True, slots=True)
class RecordScope:
    """Ownership, tenant, run/session, and lineage metadata for a record."""

    owner_id: str
    tenant_id: str | None
    run_id: str | None
    session_id: str | None
    verification_id: str
    record_kind: str
    parent_verification_id: str | None


@dataclass(frozen=True, slots=True)
class RecordStorage:
    """Canonical payload location and integrity metadata."""

    canonical_sha256: str
    canonical_size_bytes: int
    mode: str
    target_id: str | None
    file_relpath: str | None
    material_manifest_json: str | None = None


@dataclass(frozen=True, slots=True)
class RecordLifecycle:
    """Creation, expiry, and tombstone timestamps for a record."""

    created_at: str
    expires_at: str | None
    tombstoned_at: str | None


@dataclass(frozen=True, slots=True)
class RecordRow:
    """Decoded row from ``claim_evidence_records``."""

    record_key: str
    scope: RecordScope
    answer_identity: AnswerIdentity
    claim_count: int
    row_count: int
    storage: RecordStorage
    lifecycle: RecordLifecycle


@dataclass(frozen=True, slots=True)
class ViewStorage:
    """Storage descriptor for one authorized view row."""

    mode: str
    artifact_target_id: str | None
    file_relpath: str | None
    index_relpath: str | None


@dataclass(frozen=True, slots=True)
class ViewMeta:
    """Digest, counts, and redaction summary for one authorized view."""

    content_sha256: str
    size_bytes: int
    claim_count: int
    row_count: int
    redacted_material_count: int
    missing_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ViewOwner:
    """Owner, tenant, and optional view expiry."""

    owner_id: str
    tenant_id: str | None
    expires_at: str | None = None


@dataclass(frozen=True, slots=True)
class ViewRow:
    """Decoded row from ``claim_evidence_views``."""

    record_key: str
    view_id: str
    artifact_id: str
    owner: ViewOwner
    meta: ViewMeta
    storage: ViewStorage


@dataclass(frozen=True, slots=True)
class ViewInsertMeta:
    """Identity, artifact, and timestamp metadata for one view insert."""

    record_key: str
    owner_id: str
    tenant_id: str | None
    artifact_id: str
    created_at: str
    expires_at: str | None


@dataclass(frozen=True, slots=True)
class ViewInsertSpec:
    """Bundled parameters for inserting one view row."""

    meta: ViewInsertMeta
    identity: AnswerIdentity
    projected: ProjectedBundle
    view_slot: StoredSlot


@dataclass(frozen=True, slots=True)
class InsertPayload:
    """Bundled arguments for atomic record + view registration."""

    record_key: str
    bundle: EvidenceBundle
    incoming: tuple[int, str]
    binding: tuple[str | None, str | None]
    canonical_slot: StoredSlot
    view: ViewInsertSpec


def identity_key(identity: AnswerIdentity) -> str:
    """Return canonical digest identifying one answer identity/revision."""
    return canonical_sha256(identity.model_dump(mode="json"))


def record_key_for(
    owner_id: str,
    tenant_id: str | None,
    identity: AnswerIdentity,
    verification_id: str,
) -> str:
    """Return deterministic primary key for one owned verification record."""
    return canonical_sha256(
        {
            "owner_id": owner_id,
            "tenant_id": tenant_id,
            "answer_identity": identity.model_dump(mode="json"),
            "verification_id": verification_id,
        }
    )


def artifact_id_for(record_key: str, view_id: str) -> str:
    """Return deterministic closed-pattern artifact ID for one view."""
    digest = canonical_sha256({"record_key": record_key, "view_id": view_id})
    return f"art-{digest[:32]}"


def require_live_v2_run(
    connection: sqlite3.Connection, owner_id: str, execution_id: str
) -> None:
    """Ensure the owning Execution V2 run exists and is not tombstoned."""
    row = connection.execute(
        "SELECT 1 FROM runs WHERE user_id = ? "
        "AND execution_id = ? AND execution_tombstoned_at IS NULL LIMIT 1",
        (owner_id, execution_id),
    ).fetchone()
    if row is None:
        raise ClaimAccessDeniedError("execution_unavailable")


def verify_inline_blob_in_db(
    connection: sqlite3.Connection, spec: BlobCheck
) -> None:
    """Read back an inline SQLite BLOB in chunks and verify size/SHA-256."""
    row = connection.execute(spec.sql_len, spec.params).fetchone()
    if row is None or int(row[0]) != spec.expected_size:
        raise ClaimStoreIntegrityError("inline_write_verification_failed")
    hasher = hashlib.sha256()
    pos = 1
    while pos <= spec.expected_size:
        chunk_row = connection.execute(
            spec.sql_chunk, (pos, DEFAULT_STREAM_CHUNK_BYTES, *spec.params)
        ).fetchone()
        if chunk_row is None or chunk_row[0] is None:
            raise ClaimStoreIntegrityError("inline_write_verification_failed")
        data = bytes(chunk_row[0])
        hasher.update(data)
        pos += len(data)
    if hasher.hexdigest() != spec.expected_sha256:
        raise ClaimStoreIntegrityError("inline_write_verification_failed")


def _insert_v2_blob(
    connection: sqlite3.Connection,
    target: tuple[str, str, str],
    slot: StoredSlot,
    created_at: str,
) -> None:
    owner_id, execution_id, role = target
    assert slot.inline_blob is not None and slot.target_id is not None
    require_live_v2_run(connection, owner_id, execution_id)
    params: tuple[object, ...] = (owner_id, execution_id, slot.target_id)
    existing = connection.execute(
        "SELECT role, media_type, content_sha256, size_bytes "
        "FROM execution_json_artifacts_v2 "
        "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?",
        params,
    ).fetchone()
    expected = (role, JSON_MEDIA_TYPE, slot.content_sha256, slot.size_bytes)
    if existing is None:
        connection.execute(
            "INSERT INTO execution_json_artifacts_v2 ("
            "owner_ref, execution_id, target_id, role, media_type, "
            "content_blob, content_sha256, size_bytes, created_at"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                owner_id,
                execution_id,
                slot.target_id,
                role,
                JSON_MEDIA_TYPE,
                slot.inline_blob,
                slot.content_sha256,
                slot.size_bytes,
                created_at,
            ),
        )
    elif tuple(existing) != expected:
        raise ClaimStoreConflictError("verification_record_conflict")
    verify_inline_blob_in_db(
        connection,
        BlobCheck(
            sql_len=(
                "SELECT LENGTH(content_blob) FROM execution_json_artifacts_v2 "
                "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?"
            ),
            sql_chunk=(
                "SELECT SUBSTR(content_blob, ?, ?) "
                "FROM execution_json_artifacts_v2 "
                "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?"
            ),
            params=params,
            expected_size=slot.size_bytes,
            expected_sha256=slot.content_sha256,
        ),
    )


def _identity_columns(
    identity: AnswerIdentity,
) -> tuple[str, str | None, str | None, int | None, str | None]:
    if isinstance(identity, AnswerIdentityV2):
        return (
            "v2",
            identity.execution_id,
            identity.message_id,
            identity.output_revision,
            None,
        )
    return ("non_v2", None, None, None, identity.answer_id)


def serialize_material_manifest(bundle: EvidenceBundle) -> str:
    """Serialize lightweight material metadata for auth checks without I/O."""
    entries = [entry.to_dict() for entry in extract_material_manifest(bundle)]
    return canonical_json_bytes(entries).decode("utf-8")


def deserialize_material_manifest(
    raw: str | None,
) -> tuple[MaterialManifestEntry, ...] | None:
    """Decode persisted lightweight material metadata, or return None."""
    if raw is None:
        return None
    parsed = load_strict_json_bytes(raw.encode("utf-8"))
    if not isinstance(parsed, list):
        return None
    valid_types: dict[str, MaterialType] = {
        "paper": "paper",
        "preprint": "preprint",
        "patent": "patent",
        "book": "book",
        "database_annotation": "database_annotation",
        "uploaded_document": "uploaded_document",
    }
    valid_channels: dict[str, SourceChannel] = {
        "retrieval": "retrieval",
        "upload": "upload",
        "database": "database",
        "supplement": "supplement",
    }
    entries: list[MaterialManifestEntry] = []
    for item in parsed:
        if not isinstance(item, dict):
            return None
        mat_raw = item.get("material_type")
        mat_type = (
            valid_types.get(mat_raw) if isinstance(mat_raw, str) else None
        )
        raw_channels = item.get("source_channels", [])
        if not isinstance(raw_channels, list):
            return None
        channels: tuple[SourceChannel, ...] = tuple(
            valid_channels[ch]
            for ch in raw_channels
            if isinstance(ch, str) and ch in valid_channels
        )
        entries.append(
            MaterialManifestEntry(
                doc_id=str(item["doc_id"]),
                version=(
                    None
                    if item.get("version") is None
                    else str(item["version"])
                ),
                material_type=mat_type,
                source_channels=channels,
            )
        )
    return tuple(entries)


def require_record_live(
    tombstoned_at: str | None,
    expires_at: str | None,
    now: datetime,
) -> None:
    """Reject tombstoned or expired records using a UTC timestamp."""
    if tombstoned_at is not None:
        raise ClaimAccessDeniedError("record_tombstoned")
    if expires_at is not None and now >= _parse_utc(str(expires_at)):
        raise ClaimRecordExpiredError("record_expired")


def insert_record_and_view(
    connection: sqlite3.Connection, payload: InsertPayload
) -> None:
    """Atomically insert record (if absent) and view with read-back check."""
    identity = payload.bundle.answer_identity
    v_meta = payload.view.meta
    if isinstance(identity, AnswerIdentityV2):
        require_live_v2_run(connection, v_meta.owner_id, identity.execution_id)
    existing = connection.execute(
        "SELECT canonical_sha256, canonical_size_bytes, record_kind, "
        "parent_verification_id, answer_sha256, tombstoned_at, expires_at "
        "FROM claim_evidence_records WHERE record_key = ?",
        (payload.record_key,),
    ).fetchone()
    if existing is not None:
        require_record_live(
            existing[5], existing[6], _parse_utc(v_meta.created_at)
        )
        incoming_size, incoming_sha = payload.incoming
        expected = (
            incoming_sha,
            incoming_size,
            payload.bundle.record_kind,
            payload.bundle.parent_verification_id,
            identity.answer_sha256,
        )
        if tuple(existing[:5]) != expected:
            raise ClaimStoreConflictError("verification_record_conflict")
    else:
        _insert_new_record(connection, payload)
    insert_view_row(connection, payload.view)


def _insert_new_record(
    connection: sqlite3.Connection, payload: InsertPayload
) -> None:
    identity = payload.bundle.answer_identity
    c_slot = payload.canonical_slot
    v_meta = payload.view.meta
    if c_slot.mode == "execution_json_v2":
        assert isinstance(identity, AnswerIdentityV2)
        _insert_v2_blob(
            connection,
            (v_meta.owner_id, identity.execution_id, CANONICAL_ARTIFACT_ROLE),
            c_slot,
            v_meta.created_at,
        )
    kind, exec_id, msg_id, out_rev, ans_id = _identity_columns(identity)
    run_id, session_id = payload.binding
    blob = c_slot.inline_blob if c_slot.mode == "sqlite_inline" else None
    manifest_json = serialize_material_manifest(payload.bundle)
    connection.execute(
        "INSERT INTO claim_evidence_records ("
        "record_key, owner_id, tenant_id, identity_kind, "
        "execution_id, message_id, output_revision, answer_id, "
        "run_id, session_id, answer_sha256, verification_id, "
        "record_kind, parent_verification_id, claim_count, row_count, "
        "canonical_sha256, canonical_size_bytes, canonical_storage_mode, "
        "canonical_target_id, canonical_inline_blob, "
        "canonical_file_relpath, material_manifest_json, "
        "created_at, expires_at, tombstoned_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        "?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        (
            payload.record_key,
            v_meta.owner_id,
            v_meta.tenant_id,
            kind,
            exec_id,
            msg_id,
            out_rev,
            ans_id,
            run_id,
            session_id,
            identity.answer_sha256,
            payload.bundle.verification_id,
            payload.bundle.record_kind,
            payload.bundle.parent_verification_id,
            payload.bundle.claim_count,
            payload.bundle.row_count,
            c_slot.content_sha256,
            c_slot.size_bytes,
            c_slot.mode,
            c_slot.target_id,
            blob,
            c_slot.file_relpath,
            manifest_json,
            v_meta.created_at,
            v_meta.expires_at,
        ),
    )
    if c_slot.mode == "sqlite_inline":
        verify_inline_blob_in_db(
            connection,
            BlobCheck(
                sql_len=(
                    "SELECT LENGTH(canonical_inline_blob) "
                    "FROM claim_evidence_records WHERE record_key = ?"
                ),
                sql_chunk=(
                    "SELECT SUBSTR(canonical_inline_blob, ?, ?) "
                    "FROM claim_evidence_records WHERE record_key = ?"
                ),
                params=(payload.record_key,),
                expected_size=c_slot.size_bytes,
                expected_sha256=c_slot.content_sha256,
            ),
        )


def insert_view_row(
    connection: sqlite3.Connection, spec: ViewInsertSpec
) -> None:
    """Insert or idempotently confirm one authorized view row."""
    view_slot = spec.view_slot
    meta = spec.meta
    if isinstance(spec.identity, AnswerIdentityV2):
        require_live_v2_run(
            connection, meta.owner_id, spec.identity.execution_id
        )
    parent = connection.execute(
        "SELECT tombstoned_at, expires_at FROM claim_evidence_records "
        "WHERE record_key = ?",
        (meta.record_key,),
    ).fetchone()
    if parent is None:
        raise ClaimNotFoundError("record_not_found")
    require_record_live(parent[0], parent[1], _parse_utc(meta.created_at))
    existing = connection.execute(
        "SELECT content_sha256, size_bytes, artifact_id "
        "FROM claim_evidence_views WHERE record_key = ? AND view_id = ?",
        (meta.record_key, spec.projected.view_id),
    ).fetchone()
    if existing is not None:
        if (
            existing[0] != view_slot.content_sha256
            or int(existing[1]) != view_slot.size_bytes
        ):
            raise ClaimStoreConflictError("view_record_conflict")
        return
    if view_slot.mode == "execution_json_v2":
        assert isinstance(spec.identity, AnswerIdentityV2)
        _insert_v2_blob(
            connection,
            (meta.owner_id, spec.identity.execution_id, CLAIM_ARTIFACT_ROLE),
            view_slot,
            meta.created_at,
        )
    reasons_json = canonical_json_bytes(
        list(spec.projected.missing_material_reasons)
    ).decode("utf-8")
    blob = view_slot.inline_blob if view_slot.mode == "sqlite_inline" else None
    connection.execute(
        "INSERT INTO claim_evidence_views ("
        "record_key, view_id, artifact_id, owner_id, tenant_id, "
        "content_sha256, size_bytes, claim_count, row_count, "
        "redacted_material_count, missing_reasons_json, storage_mode, "
        "artifact_target_id, inline_blob, file_relpath, index_relpath, "
        "created_at, expires_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            meta.record_key,
            spec.projected.view_id,
            meta.artifact_id,
            meta.owner_id,
            meta.tenant_id,
            view_slot.content_sha256,
            view_slot.size_bytes,
            spec.projected.bundle.claim_count,
            spec.projected.bundle.row_count,
            spec.projected.redacted_material_count,
            reasons_json,
            view_slot.mode,
            view_slot.target_id,
            blob,
            view_slot.file_relpath,
            view_slot.index_relpath,
            meta.created_at,
            meta.expires_at,
        ),
    )
    if view_slot.mode == "sqlite_inline":
        verify_inline_blob_in_db(
            connection,
            BlobCheck(
                sql_len=(
                    "SELECT LENGTH(inline_blob) FROM claim_evidence_views "
                    "WHERE record_key = ? AND view_id = ?"
                ),
                sql_chunk=(
                    "SELECT SUBSTR(inline_blob, ?, ?) "
                    "FROM claim_evidence_views "
                    "WHERE record_key = ? AND view_id = ?"
                ),
                params=(meta.record_key, spec.projected.view_id),
                expected_size=view_slot.size_bytes,
                expected_sha256=view_slot.content_sha256,
            ),
        )


def row_to_record(row: tuple[Any, ...]) -> RecordRow:
    """Decode one tuple from ``SQL_SELECT_RECORD*``."""
    answer: AnswerIdentity
    if row[3] == "v2":
        answer = AnswerIdentityV2(
            kind="v2",
            execution_id=row[4],
            message_id=row[5],
            output_revision=row[6],
            answer_sha256=row[10],
        )
    else:
        answer = AnswerIdentityNonV2(
            kind="non_v2",
            answer_id=row[7],
            answer_sha256=row[10],
        )
    return RecordRow(
        record_key=row[0],
        scope=RecordScope(
            owner_id=row[1],
            tenant_id=row[2],
            run_id=row[8],
            session_id=row[9],
            verification_id=row[11],
            record_kind=row[12],
            parent_verification_id=row[13],
        ),
        answer_identity=answer,
        claim_count=int(row[14]),
        row_count=int(row[15]),
        storage=RecordStorage(
            canonical_sha256=row[16],
            canonical_size_bytes=int(row[17]),
            mode=row[18],
            target_id=row[19],
            file_relpath=row[20],
            material_manifest_json=row[24],
        ),
        lifecycle=RecordLifecycle(
            created_at=row[21],
            expires_at=row[22],
            tombstoned_at=row[23],
        ),
    )


def row_to_view(row: tuple[Any, ...]) -> ViewRow:
    """Decode one tuple from ``SQL_SELECT_VIEW``."""
    reasons_raw = load_strict_json_bytes(str(row[10]).encode("utf-8"))
    reasons = tuple(str(item) for item in reasons_raw)
    return ViewRow(
        record_key=row[0],
        view_id=row[1],
        artifact_id=row[2],
        owner=ViewOwner(
            owner_id=row[3],
            tenant_id=row[4],
            expires_at=row[15],
        ),
        meta=ViewMeta(
            content_sha256=row[5],
            size_bytes=int(row[6]),
            claim_count=int(row[7]),
            row_count=int(row[8]),
            redacted_material_count=int(row[9]),
            missing_reasons=reasons,
        ),
        storage=ViewStorage(
            mode=row[11],
            artifact_target_id=row[12],
            file_relpath=row[13],
            index_relpath=row[14],
        ),
    )


def _inline_blob_query(
    record: RecordRow, view: ViewRow, *, chunked: bool
) -> tuple[str, tuple[object, ...]]:
    mode = (
        record.storage.mode
        if view.storage.mode == "canonical_alias"
        else view.storage.mode
    )
    expr = "SUBSTR(content_blob, ?, ?)" if chunked else "content_blob"
    if mode == "execution_json_v2":
        assert isinstance(record.answer_identity, AnswerIdentityV2)
        target = (
            record.storage.target_id
            if view.storage.mode == "canonical_alias"
            else view.storage.artifact_target_id
        )
        assert target is not None
        return (
            f"SELECT {expr} FROM execution_json_artifacts_v2 "
            "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?",
            (
                record.scope.owner_id,
                record.answer_identity.execution_id,
                target,
            ),
        )
    if view.storage.mode == "canonical_alias":
        col = (
            "SUBSTR(canonical_inline_blob, ?, ?)"
            if chunked
            else "canonical_inline_blob"
        )
        return (
            f"SELECT {col} FROM claim_evidence_records WHERE record_key = ?",
            (record.record_key,),
        )
    col = "SUBSTR(inline_blob, ?, ?)" if chunked else "inline_blob"
    return (
        f"SELECT {col} FROM claim_evidence_views "
        "WHERE record_key = ? AND view_id = ?",
        (record.record_key, view.view_id),
    )


def read_inline_view_bytes(
    db_path: str, record: RecordRow, view: ViewRow
) -> bytes:
    """Read and digest-check inline bytes for one authorized view."""
    sql, params = _inline_blob_query(record, view, chunked=False)
    with sqlite_transaction(db_path) as connection:
        row = connection.execute(sql, params).fetchone()
    if row is None or row[0] is None:
        raise ClaimStoreIntegrityError("view_payload_missing")
    raw = bytes(row[0])
    if (
        len(raw) != view.meta.size_bytes
        or hashlib.sha256(raw).hexdigest() != view.meta.content_sha256
    ):
        raise ClaimStoreIntegrityError("view_integrity_mismatch")
    return raw


def iter_inline_view_chunks(
    db_path: str,
    record: RecordRow,
    view: ViewRow,
    chunk_size: int,
) -> Iterator[bytes]:
    """Yield inline SQLite BLOB slices via ``SUBSTR`` without full copies."""
    sql, params = _inline_blob_query(record, view, chunked=True)
    pos = 1
    while pos <= view.meta.size_bytes:
        with sqlite_transaction(db_path) as connection:
            row = connection.execute(
                sql, (pos, chunk_size, *params)
            ).fetchone()
        if row is None or row[0] is None:
            raise ClaimStoreIntegrityError("view_payload_missing")
        chunk = bytes(row[0])
        if not chunk:
            break
        pos += len(chunk)
        yield chunk


def collect_referenced_relpaths(db_path: str) -> set[str]:
    """Return every live controlled file relpath referenced by SQLite."""
    referenced: set[str] = set()
    with sqlite_transaction(db_path) as connection:
        for (rel,) in connection.execute(
            "SELECT canonical_file_relpath FROM claim_evidence_records "
            "WHERE canonical_file_relpath IS NOT NULL"
        ).fetchall():
            referenced.add(str(rel))
        for file_rel, idx_rel in connection.execute(
            "SELECT file_relpath, index_relpath FROM claim_evidence_views "
            "WHERE file_relpath IS NOT NULL OR index_relpath IS NOT NULL"
        ).fetchall():
            if file_rel:
                referenced.add(str(file_rel))
            if idx_rel:
                referenced.add(str(idx_rel))
    return referenced


def load_canonical_bundle(
    db_path: str, storage_root: Path, record: RecordRow
) -> EvidenceBundle:
    """Read, integrity-check, and parse one immutable canonical bundle."""
    storage = record.storage
    if storage.mode == "file":
        assert storage.file_relpath is not None
        raw = resolve_controlled_path(
            storage_root, storage.file_relpath
        ).read_bytes()
    elif storage.mode == "execution_json_v2":
        assert isinstance(record.answer_identity, AnswerIdentityV2)
        assert storage.target_id is not None
        with sqlite_transaction(db_path) as connection:
            row = connection.execute(
                "SELECT content_blob FROM execution_json_artifacts_v2 "
                "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?",
                (
                    record.scope.owner_id,
                    record.answer_identity.execution_id,
                    storage.target_id,
                ),
            ).fetchone()
        if row is None:
            raise ClaimStoreIntegrityError("canonical_payload_missing")
        raw = bytes(row[0])
    else:
        with sqlite_transaction(db_path) as connection:
            row = connection.execute(
                "SELECT canonical_inline_blob "
                "FROM claim_evidence_records WHERE record_key = ?",
                (record.record_key,),
            ).fetchone()
        if row is None or row[0] is None:
            raise ClaimStoreIntegrityError("canonical_payload_missing")
        raw = bytes(row[0])
    if (
        len(raw) != storage.canonical_size_bytes
        or hashlib.sha256(raw).hexdigest() != storage.canonical_sha256
    ):
        raise ClaimStoreIntegrityError("canonical_integrity_mismatch")
    return parse_bundle(raw)


def _parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (
        parsed.replace(tzinfo=UTC)
        if parsed.tzinfo is None
        else parsed.astimezone(UTC)
    )


def _delete_one_expired_record(
    connection: sqlite3.Connection, row: tuple[Any, ...]
) -> list[str]:
    rec_key, owner_id, exec_id, canon_tid, canon_rel = row[:5]
    files: list[str] = [str(canon_rel)] if canon_rel else []
    if exec_id and canon_tid:
        connection.execute(
            "DELETE FROM execution_json_artifacts_v2 "
            "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?",
            (owner_id, exec_id, canon_tid),
        )
    view_rows = connection.execute(
        "SELECT artifact_target_id, file_relpath, index_relpath "
        "FROM claim_evidence_views WHERE record_key = ?",
        (rec_key,),
    ).fetchall()
    for art_tid, file_rel, idx_rel in view_rows:
        if file_rel:
            files.append(str(file_rel))
        if idx_rel:
            files.append(str(idx_rel))
        if exec_id and art_tid:
            connection.execute(
                "DELETE FROM execution_json_artifacts_v2 "
                "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?",
                (owner_id, exec_id, art_tid),
            )
    connection.execute(
        "DELETE FROM claim_evidence_views WHERE record_key = ?", (rec_key,)
    )
    connection.execute(
        "DELETE FROM claim_evidence_records WHERE record_key = ?", (rec_key,)
    )
    return files


def delete_expired_records(
    db_path: str, storage_root: Path, now: datetime
) -> int:
    """Purge expired records, views, inline blobs, and controlled files."""
    deleted = 0
    files_to_remove: list[str] = []
    with sqlite_transaction(db_path, timeout=10) as connection:
        connection.execute("PRAGMA busy_timeout=5000")
        connection.execute("BEGIN IMMEDIATE")
        rows = connection.execute(
            "SELECT record_key, owner_id, execution_id, "
            "canonical_target_id, canonical_file_relpath, expires_at "
            "FROM claim_evidence_records WHERE expires_at IS NOT NULL"
        ).fetchall()
        for row in rows:
            if now >= _parse_utc(str(row[5])):
                deleted += 1
                files_to_remove.extend(
                    _delete_one_expired_record(connection, row)
                )
        connection.commit()
    for rel in files_to_remove:
        remove_controlled_file(storage_root, rel)
    return deleted
