# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Owner-scoped SQLite store for V2 inline JSON artifact payloads."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import (
    NotRequired,
    Protocol,
    TypedDict,
    Unpack,
    runtime_checkable,
)

from .execution_reservation_v2 import ExecutionReservationConflictError
from .execution_runtime_contracts import (
    INLINE_ARTIFACT_REF_PREFIX,
    DriverOutcome,
    ExecutionArtifactRef,
    ExecutionContext,
    TransportNeutralResult,
)
from .execution_runtime_support_v2 import (
    RuntimeEventPublication,
    build_artifact_publication,
    build_artifact_target_binding,
)
from .execution_store_support_v2 import initialize_execution_v2_store
from .execution_target_store_v2 import (
    ExecutionTargetBindingFenceError,
    ExecutionTargetStore,
)
from .sqlite import sqlite_transaction

MAX_INLINE_JSON_ARTIFACT_BYTES = 16 * 1024 * 1024
_TARGET_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")


class JsonArtifactPutFields(TypedDict):
    """Keyword arguments accepted by ``ExecutionJsonArtifactStore.put``."""

    owner: str
    execution_id: str
    target_id: str
    role: str
    payload: bytes
    media_type: NotRequired[str]


@dataclass(frozen=True, slots=True)
class ExecutionJsonArtifactV2:
    """Private storage descriptor for one inline JSON artifact."""

    target_id: str
    role: str
    media_type: str
    size_bytes: int
    content_sha256: str
    delivery_ref: str


@runtime_checkable
class ExecutionJsonArtifactStore(Protocol):
    """Storage-neutral boundary used by Runtime and authorized delivery."""

    def put(
        self, **fields: Unpack[JsonArtifactPutFields]
    ) -> ExecutionJsonArtifactV2:
        """Persist immutable JSON artifact bytes and return their binding."""
        raise NotImplementedError

    def get(
        self,
        *,
        owner: str,
        execution_id: str,
        target_id: str,
    ) -> bytes | None:
        """Read immutable JSON bytes through an owner-scoped target."""
        raise NotImplementedError


def _validate_put_args(
    *,
    target_id: str,
    role: str,
    media_type: str,
    payload: bytes,
) -> None:
    if not isinstance(target_id, str) or not _TARGET_ID_PATTERN.fullmatch(
        target_id
    ):
        raise ValueError("invalid inline json artifact target_id")
    if not isinstance(role, str) or not role or len(role) > 128:
        raise ValueError("invalid inline json artifact role")
    if (
        not isinstance(media_type, str)
        or not media_type
        or len(media_type) > 128
    ):
        raise ValueError("invalid inline json artifact media_type")
    if not isinstance(payload, bytes):
        raise TypeError("inline json artifact payload must be bytes")
    if len(payload) > MAX_INLINE_JSON_ARTIFACT_BYTES:
        raise ValueError("inline json artifact payload exceeds limit")


_SQL_CHECK_LIVE_RUN = (
    "SELECT 1 FROM runs WHERE user_id = ? "
    "AND execution_id = ? AND execution_tombstoned_at IS NULL"
)
_SQL_FIND_EXISTING_JSON_ARTIFACT = (
    "SELECT role, media_type, content_sha256, size_bytes "
    "FROM execution_json_artifacts_v2 "
    "WHERE owner_ref = ? AND execution_id = ? AND target_id = ?"
)
_SQL_INSERT_JSON_ARTIFACT = (
    "INSERT INTO execution_json_artifacts_v2 ("
    "owner_ref, execution_id, target_id, role, media_type, "
    "content_blob, content_sha256, size_bytes, created_at"
    ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
)
_SQL_READ_LIVE_JSON_BLOB = (
    "SELECT artifact.content_blob "
    "FROM execution_json_artifacts_v2 AS artifact "
    "INNER JOIN runs AS run_row "
    "ON run_row.user_id = artifact.owner_ref "
    "AND run_row.execution_id = artifact.execution_id "
    "WHERE artifact.owner_ref = ? AND artifact.execution_id = ? "
    "AND artifact.target_id = ? AND run_row.execution_tombstoned_at IS NULL"
)


@dataclass(frozen=True, slots=True)
class _JsonArtifactRow:
    key: tuple[str, str, str]
    metadata: tuple[str, str, str, int]
    payload: bytes


def _require_live_run(
    connection: sqlite3.Connection, owner: str, execution_id: str
) -> None:
    row = connection.execute(
        _SQL_CHECK_LIVE_RUN, (owner, execution_id)
    ).fetchone()
    if row is None:
        connection.rollback()
        raise LookupError("execution json artifact unavailable")


def _upsert_json_artifact_row(
    connection: sqlite3.Connection, item: _JsonArtifactRow
) -> None:
    existing = connection.execute(
        _SQL_FIND_EXISTING_JSON_ARTIFACT, item.key
    ).fetchone()
    if existing is None:
        role, media_type, digest, size_bytes = item.metadata
        values = (
            *item.key,
            role,
            media_type,
            item.payload,
            digest,
            size_bytes,
            datetime.now(UTC).isoformat(),
        )
        connection.execute(_SQL_INSERT_JSON_ARTIFACT, values)
        return
    if tuple(existing) != item.metadata:
        connection.rollback()
        raise RuntimeError("execution json artifact conflict")


class SQLiteExecutionJsonArtifactStore:
    """Immutable inline JSON artifacts with owner/tombstone authorization."""

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        initialize_execution_v2_store(self.db_path)

    def put(
        self, **fields: Unpack[JsonArtifactPutFields]
    ) -> ExecutionJsonArtifactV2:
        """Persist immutable bytes once for a live owned execution."""
        owner = fields["owner"]
        execution_id = fields["execution_id"]
        target_id = fields["target_id"]
        role = fields["role"]
        media_type = fields.get("media_type", "application/json")
        payload = fields["payload"]
        _validate_put_args(
            target_id=target_id,
            role=role,
            media_type=media_type,
            payload=payload,
        )
        digest = hashlib.sha256(payload).hexdigest()
        size_bytes = len(payload)
        item = _JsonArtifactRow(
            key=(owner, execution_id, target_id),
            metadata=(role, media_type, digest, size_bytes),
            payload=payload,
        )
        with sqlite_transaction(self.db_path, timeout=10) as connection:
            connection.execute("PRAGMA busy_timeout=5000")
            connection.execute("BEGIN IMMEDIATE")
            _require_live_run(connection, owner, execution_id)
            _upsert_json_artifact_row(connection, item)
            connection.commit()
        return ExecutionJsonArtifactV2(
            target_id=target_id,
            role=role,
            media_type=media_type,
            size_bytes=size_bytes,
            content_sha256=digest,
            delivery_ref=f"{INLINE_ARTIFACT_REF_PREFIX}{target_id}",
        )

    def get(
        self,
        *,
        owner: str,
        execution_id: str,
        target_id: str,
    ) -> bytes | None:
        """Return bytes only for a live execution owned by the caller."""
        params = (owner, execution_id, target_id)
        with sqlite_transaction(self.db_path) as connection:
            row = connection.execute(
                _SQL_READ_LIVE_JSON_BLOB, params
            ).fetchone()
        return None if row is None else bytes(row[0])


def persist_inline_json_artifact(
    store: ExecutionJsonArtifactStore | None,
    context: ExecutionContext,
    result: TransportNeutralResult,
    artifact: ExecutionArtifactRef,
) -> None:
    """Persist inline JSON bytes for one artifact when present."""
    if store is None:
        return
    inline_ref = f"{INLINE_ARTIFACT_REF_PREFIX}{artifact.target_id}"
    if artifact.private_delivery_ref != inline_ref:
        return
    inline_artifacts = getattr(result.private_value, "inline_artifacts", None)
    if not isinstance(inline_artifacts, Mapping):
        return
    payload = inline_artifacts.get(artifact.target_id)
    if payload is None:
        return
    store.put(
        owner=context.owner_ref,
        execution_id=context.execution_id,
        target_id=artifact.target_id,
        role=artifact.role,
        media_type=artifact.media_type,
        payload=payload,
    )


def publish_outcome_artifacts(
    *,
    json_store: ExecutionJsonArtifactStore | None,
    target_store: ExecutionTargetStore | None,
    context: ExecutionContext,
    outcome: DriverOutcome,
    append_publication: Callable[
        [ExecutionContext, RuntimeEventPublication], None
    ],
) -> None:
    """Persist inline JSON and target bindings, then emit artifact events."""
    result = outcome.result
    if result is None:
        return
    for artifact in result.artifacts:
        persist_inline_json_artifact(json_store, context, result, artifact)
        if (
            target_store is not None
            and artifact.private_delivery_ref is not None
        ):
            try:
                target_store.put(
                    build_artifact_target_binding(context, artifact)
                )
            except ExecutionTargetBindingFenceError as exc:
                raise ExecutionReservationConflictError(
                    "provider_join_lease_lost"
                ) from exc
        append_publication(
            context,
            build_artifact_publication(outcome, artifact),
        )


__all__ = [
    "ExecutionJsonArtifactStore",
    "ExecutionJsonArtifactV2",
    "JsonArtifactPutFields",
    "MAX_INLINE_JSON_ARTIFACT_BYTES",
    "SQLiteExecutionJsonArtifactStore",
    "persist_inline_json_artifact",
    "publish_outcome_artifacts",
]
