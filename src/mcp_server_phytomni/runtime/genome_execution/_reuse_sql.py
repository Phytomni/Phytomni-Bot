# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, replay decisions, delivery lineage, and invalidation rows."""

from __future__ import annotations

import json
import sqlite3
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ._groups_models import GroupMember
from ._publication_models import (
    CANCEL_STATE_CONFIRMED,
    REF_VISIBILITY_VISIBLE,
    TERMINAL_CANCELLED,
)
from ._publication_sql import is_artifact_row_invalid
from ._qualification_checks import normalize_bare_digest
from ._reuse_models import REUSE_TABLE_NAMES
from .exit_obligations import table_exists

__all__ = [
    "REUSE_TABLE_NAMES",
    "InvalidationWrite",
    "ReuseDecisionRow",
    "ReuseDeliveryRow",
    "ensure_reuse_schema",
    "fetch_reuse_decision",
    "fetch_reuse_delivery",
    "fetch_source_publication_block",
    "find_reuse_invalidation",
    "has_reuse_delivery_for_parent",
    "insert_reuse_delivery",
    "is_member_artifact_invalid",
    "list_reuse_deliveries_for_source",
    "mark_version_invalidation_row",
    "upsert_reuse_decision",
]

_CREATE_DECISIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_reuse_decisions ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "request_key TEXT NOT NULL, "
    "reuse_fingerprint TEXT, "
    "hit INTEGER NOT NULL CHECK (hit IN (0, 1)), "
    "force_recompute INTEGER NOT NULL CHECK (force_recompute IN (0, 1)), "
    "needs_choice INTEGER NOT NULL CHECK (needs_choice IN (0, 1)), "
    "should_compute INTEGER NOT NULL CHECK (should_compute IN (0, 1)), "
    "source_group_id TEXT, "
    "source_category TEXT, "
    "source_owner_id TEXT, "
    "new_logical_id TEXT, "
    "reasons_json TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id))"
)
_CREATE_DELIVERIES_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_reuse_deliveries ("
    "new_logical_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "source_owner_id TEXT NOT NULL, "
    "source_parent_id TEXT NOT NULL, "
    "source_group_id TEXT NOT NULL, "
    "source_group_digest TEXT NOT NULL, "
    "source_category TEXT NOT NULL, "
    "reuse_fingerprint TEXT NOT NULL, "
    "revision_id TEXT, "
    "fabricated_execution INTEGER NOT NULL CHECK (fabricated_execution = 0), "
    "compute_starts INTEGER NOT NULL CHECK (compute_starts = 0), "
    "published_at INTEGER NOT NULL CHECK (published_at >= 0))"
)
_CREATE_DELIVERIES_SOURCE_IDX: Final[str] = (
    "CREATE INDEX IF NOT EXISTS idx_ge_reuse_deliveries_source "
    "ON ge_reuse_deliveries (source_group_id)"
)
_CREATE_DELIVERIES_PARENT_IDX: Final[str] = (
    "CREATE INDEX IF NOT EXISTS idx_ge_reuse_deliveries_parent "
    "ON ge_reuse_deliveries (owner_id, parent_id)"
)
_CREATE_INVALIDATIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_reuse_invalidations ("
    "target_id TEXT NOT NULL, "
    "owner_id TEXT NOT NULL, "
    "scope_kind TEXT NOT NULL CHECK (scope_kind IN ("
    "'group', 'artifact', 'logical_delivery', 'propagation_pending')), "
    "reason TEXT NOT NULL, "
    "correction_id TEXT, "
    "invalidated_at INTEGER NOT NULL CHECK (invalidated_at >= 0), "
    "PRIMARY KEY (target_id, owner_id, scope_kind))"
)


class ReuseDecisionRow(NamedTuple):
    """Persisted replay-safe reuse decision keyed by ``(owner, parent)``."""

    owner_id: str
    parent_id: str
    request_key: str
    reuse_fingerprint: str | None
    hit: bool
    force_recompute: bool
    needs_choice: bool
    should_compute: bool
    source_group_id: str | None
    source_category: str | None
    source_owner_id: str | None
    new_logical_id: str | None
    reasons: tuple[str, ...]
    recorded_at: int


class ReuseDeliveryRow(NamedTuple):
    """Lineage record binding a new logical delivery to its reused source."""

    new_logical_id: str
    owner_id: str
    parent_id: str
    source_owner_id: str
    source_parent_id: str
    source_group_id: str
    source_group_digest: str
    source_category: str
    reuse_fingerprint: str
    revision_id: str | None
    published_at: int


class InvalidationWrite(NamedTuple):
    """Correction invalidation entry scoped to a logical target and owner."""

    target_id: str
    owner_id: str
    scope_kind: str
    reason: str
    correction_id: str | None
    invalidated_at: int


def ensure_reuse_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_reuse_*`` tables and indexes when missing."""
    conn.execute(_CREATE_DECISIONS_DDL)
    conn.execute(_CREATE_DELIVERIES_DDL)
    conn.execute(_CREATE_DELIVERIES_SOURCE_IDX)
    conn.execute(_CREATE_DELIVERIES_PARENT_IDX)
    conn.execute(_CREATE_INVALIDATIONS_DDL)


def _opt_str(value: object) -> str | None:
    return str(value) if value is not None else None


def fetch_reuse_decision(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> ReuseDecisionRow | None:
    """Load a persisted reuse decision for replay-first resolution."""
    if not table_exists(conn, "ge_reuse_decisions"):
        return None
    row = conn.execute(
        "SELECT owner_id, parent_id, request_key, reuse_fingerprint, hit, "
        "force_recompute, needs_choice, should_compute, source_group_id, "
        "source_category, source_owner_id, new_logical_id, reasons_json, "
        "recorded_at FROM ge_reuse_decisions "
        "WHERE owner_id = ? AND parent_id = ?",
        (owner_id, parent_id),
    ).fetchone()
    if row is None:
        return None
    raw_reasons = json.loads(str(row[12]))
    reasons = (
        tuple(str(item) for item in raw_reasons)
        if isinstance(raw_reasons, list)
        else ()
    )
    return ReuseDecisionRow(
        owner_id=str(row[0]),
        parent_id=str(row[1]),
        request_key=str(row[2]),
        reuse_fingerprint=_opt_str(row[3]),
        hit=bool(row[4]),
        force_recompute=bool(row[5]),
        needs_choice=bool(row[6]),
        should_compute=bool(row[7]),
        source_group_id=_opt_str(row[8]),
        source_category=_opt_str(row[9]),
        source_owner_id=_opt_str(row[10]),
        new_logical_id=_opt_str(row[11]),
        reasons=reasons,
        recorded_at=int(str(row[13])),
    )


def has_reuse_delivery_for_parent(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> bool:
    """Return True when a reuse delivery already published for ``parent``."""
    if not table_exists(conn, "ge_reuse_deliveries"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_reuse_deliveries "
        "WHERE owner_id = ? AND parent_id = ? LIMIT 1",
        (owner_id, parent_id),
    ).fetchone()
    return row is not None


def upsert_reuse_decision(
    conn: sqlite3.Connection, row: ReuseDecisionRow
) -> None:
    """Persist one reuse decision unless a delivery already finalized."""
    if has_reuse_delivery_for_parent(conn, row.owner_id, row.parent_id):
        return
    reasons_json = canonical_json_bytes(list(row.reasons)).decode("utf-8")
    conn.execute(
        "INSERT INTO ge_reuse_decisions ("
        "owner_id, parent_id, request_key, reuse_fingerprint, hit, "
        "force_recompute, needs_choice, should_compute, source_group_id, "
        "source_category, source_owner_id, new_logical_id, reasons_json, "
        "recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(owner_id, parent_id) DO UPDATE SET "
        "request_key = excluded.request_key, "
        "reuse_fingerprint = excluded.reuse_fingerprint, "
        "hit = excluded.hit, "
        "force_recompute = excluded.force_recompute, "
        "needs_choice = excluded.needs_choice, "
        "should_compute = excluded.should_compute, "
        "source_group_id = excluded.source_group_id, "
        "source_category = excluded.source_category, "
        "source_owner_id = excluded.source_owner_id, "
        "new_logical_id = excluded.new_logical_id, "
        "reasons_json = excluded.reasons_json, "
        "recorded_at = excluded.recorded_at",
        (
            row.owner_id,
            row.parent_id,
            row.request_key,
            row.reuse_fingerprint,
            int(row.hit),
            int(row.force_recompute),
            int(row.needs_choice),
            int(row.should_compute),
            row.source_group_id,
            row.source_category,
            row.source_owner_id,
            row.new_logical_id,
            reasons_json,
            row.recorded_at,
        ),
    )


def insert_reuse_delivery(
    conn: sqlite3.Connection, row: ReuseDeliveryRow
) -> None:
    """Record one idempotent pure-reuse delivery lineage entry."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_reuse_deliveries ("
        "new_logical_id, owner_id, parent_id, source_owner_id, "
        "source_parent_id, source_group_id, source_group_digest, "
        "source_category, reuse_fingerprint, revision_id, "
        "fabricated_execution, compute_starts, published_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0, ?)",
        (
            row.new_logical_id,
            row.owner_id,
            row.parent_id,
            row.source_owner_id,
            row.source_parent_id,
            row.source_group_id,
            row.source_group_digest,
            row.source_category,
            row.reuse_fingerprint,
            row.revision_id,
            row.published_at,
        ),
    )


def _row_to_delivery(row: tuple[object, ...]) -> ReuseDeliveryRow:
    return ReuseDeliveryRow(
        new_logical_id=str(row[0]),
        owner_id=str(row[1]),
        parent_id=str(row[2]),
        source_owner_id=str(row[3]),
        source_parent_id=str(row[4]),
        source_group_id=str(row[5]),
        source_group_digest=str(row[6]),
        source_category=str(row[7]),
        reuse_fingerprint=str(row[8]),
        revision_id=_opt_str(row[9]),
        published_at=int(str(row[10])),
    )


def fetch_reuse_delivery(
    conn: sqlite3.Connection, new_logical_id: str
) -> ReuseDeliveryRow | None:
    """Load one pure-reuse delivery lineage record by logical ID."""
    if not table_exists(conn, "ge_reuse_deliveries"):
        return None
    row = conn.execute(
        "SELECT new_logical_id, owner_id, parent_id, source_owner_id, "
        "source_parent_id, source_group_id, source_group_digest, "
        "source_category, reuse_fingerprint, revision_id, published_at "
        "FROM ge_reuse_deliveries WHERE new_logical_id = ?",
        (new_logical_id,),
    ).fetchone()
    return _row_to_delivery(row) if row is not None else None


def list_reuse_deliveries_for_source(
    conn: sqlite3.Connection, source_group_id: str
) -> tuple[ReuseDeliveryRow, ...]:
    """Return downstream pure-reuse deliveries citing ``source_group_id``."""
    if not table_exists(conn, "ge_reuse_deliveries"):
        return ()
    rows = conn.execute(
        "SELECT new_logical_id, owner_id, parent_id, source_owner_id, "
        "source_parent_id, source_group_id, source_group_digest, "
        "source_category, reuse_fingerprint, revision_id, published_at "
        "FROM ge_reuse_deliveries WHERE source_group_id = ? "
        "ORDER BY published_at ASC, new_logical_id ASC",
        (source_group_id,),
    ).fetchall()
    return tuple(_row_to_delivery(row) for row in rows)


def mark_version_invalidation_row(
    conn: sqlite3.Connection, item: InvalidationWrite
) -> None:
    """Insert an immutable invalidation marker for downstream blocking."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_reuse_invalidations ("
        "target_id, owner_id, scope_kind, reason, correction_id, "
        "invalidated_at) VALUES (?, ?, ?, ?, ?, ?)",
        (
            item.target_id,
            item.owner_id,
            item.scope_kind,
            item.reason,
            item.correction_id,
            item.invalidated_at,
        ),
    )


def find_reuse_invalidation(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    target_ids: tuple[str, ...],
) -> str | None:
    """Return invalidation reason matching logical targets for ``owner_id``."""
    if not target_ids or not table_exists(conn, "ge_reuse_invalidations"):
        return None
    placeholders = ", ".join("?" for _ in target_ids)
    row = conn.execute(
        "SELECT reason FROM ge_reuse_invalidations "
        f"WHERE target_id IN ({placeholders}) AND owner_id IN (?, '*') "
        "ORDER BY invalidated_at ASC LIMIT 1",
        (*target_ids, owner_id),
    ).fetchone()
    return str(row[0]) if row is not None else None


def fetch_source_publication_block(
    conn: sqlite3.Connection,
    source_owner_id: str,
    source_parent_id: str,
    source_group_id: str,
) -> str | None:
    """Return error code if persisted publication blocks source reuse."""
    if table_exists(conn, "ge_parent_publications"):
        pub = conn.execute(
            "SELECT terminal_status, cancel_state, deleted_at "
            "FROM ge_parent_publications "
            "WHERE owner_id = ? AND parent_id = ? "
            "ORDER BY business_attempt DESC, updated_at DESC, version DESC "
            "LIMIT 1",
            (source_owner_id, source_parent_id),
        ).fetchone()
        if pub is not None:
            if pub[2] is not None:
                return "source_deleted"
            if (
                str(pub[0] or "") == TERMINAL_CANCELLED
                or str(pub[1]) == CANCEL_STATE_CONFIRMED
            ):
                return "source_cancelled"
    if table_exists(conn, "ge_publication_refs"):
        ref = conn.execute(
            "SELECT visibility, downloadable, staged_only "
            "FROM ge_publication_refs "
            "WHERE owner_id = ? AND parent_id = ? AND group_id = ? "
            "ORDER BY business_attempt DESC, updated_at DESC, "
            "group_revision DESC LIMIT 1",
            (source_owner_id, source_parent_id, source_group_id),
        ).fetchone()
        if ref is not None:
            vis, downloadable, staged_only = (
                str(ref[0]),
                bool(ref[1]),
                bool(ref[2]),
            )
            if staged_only or vis != REF_VISIBILITY_VISIBLE:
                return "source_not_delivered"
            if not downloadable:
                return "source_not_downloadable"
    return None


def is_member_artifact_invalid(
    conn: sqlite3.Connection, owner_id: str, member: GroupMember
) -> bool:
    """Return True if an owned source member artifact is deleted or bad."""
    bare = normalize_bare_digest(member.digest)
    digests = (member.digest, bare)
    return is_artifact_row_invalid(
        conn, owner_id, member.candidate_id, digests
    )
