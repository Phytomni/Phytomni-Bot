# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, row codecs, CAS updates, and audit helpers for publication."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Final, NamedTuple

from ...contracts.genome_execution import CONTRACT_GENERATION
from ._groups_models import Group
from ._ledger_sql import read_write_mode
from ._publication_models import (
    PUBLICATION_TABLE_NAMES,
    REF_VISIBILITY_PREPARED,
    REF_VISIBILITY_REJECTED_CANCELLED,
    REF_VISIBILITY_VISIBLE,
    TERMINAL_CANCELLED,
    TERMINAL_FAILED,
    TERMINAL_SUCCEEDED,
    PublicationRef,
    PublicationRow,
    RunKey,
)
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .records import (
    WRITE_MODE_ACTIVE,
    Event,
    LedgerError,
    LedgerWriteBlockedError,
    Tx,
)

__all__ = [
    "DownloadRefRow",
    "PUBLICATION_TABLE_NAMES",
    "PubAuditEvent",
    "PubUpdate",
    "RefWrite",
    "RunsRowState",
    "RunsSettleSpec",
    "cas_update_publication",
    "cas_update_runs_terminal",
    "emit_publication_event",
    "ensure_publication_schema",
    "fetch_active_pins",
    "fetch_child_cancel_flag",
    "fetch_download_ref_row",
    "fetch_group_members_json",
    "fetch_latest_publication_deleted",
    "fetch_parent_cancel_flag",
    "fetch_parent_deadline",
    "fetch_publication_by_run_id",
    "fetch_publication_refs",
    "fetch_publication_row",
    "fetch_publication_status_row",
    "fetch_runs_row",
    "insert_publication_if_absent",
    "is_artifact_row_invalid",
    "mark_prepared_refs_rejected",
    "require_publication_write_mode",
    "upsert_publication_ref",
]

_CREATE_PUBLICATIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_parent_publications ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "run_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "execution_id TEXT NOT NULL, "
    "submission_id TEXT NOT NULL, "
    "pure_reuse INTEGER NOT NULL CHECK (pure_reuse IN (0, 1)), "
    "terminal_status TEXT CHECK (terminal_status IS NULL "
    "OR terminal_status IN ('succeeded', 'failed', 'cancelled')), "
    "cancel_state TEXT NOT NULL CHECK (cancel_state IN ("
    "'none', 'pending', 'confirmed', 'conflict')), "
    "auth_generation INTEGER NOT NULL CHECK (auth_generation >= 1), "
    "version INTEGER NOT NULL CHECK (version >= 1), "
    "bound_revision_id TEXT, "
    "bound_revision_number INTEGER, "
    "bound_mapping_digest TEXT, "
    "partial_deliverable INTEGER NOT NULL DEFAULT 0 "
    "CHECK (partial_deliverable IN (0, 1)), "
    "pending_late_delivery_stopped INTEGER NOT NULL DEFAULT 0 "
    "CHECK (pending_late_delivery_stopped IN (0, 1)), "
    "failure_reason TEXT, "
    "parent_deadline_utc INTEGER, "
    "late_delivery_window_seconds INTEGER NOT NULL DEFAULT 0 "
    "CHECK (late_delivery_window_seconds >= 0), "
    "late_delivery_max_attempts INTEGER NOT NULL DEFAULT 0 "
    "CHECK (late_delivery_max_attempts >= 0), "
    "deleted_at INTEGER, "
    "settled_at INTEGER, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "PRIMARY KEY (owner_id, parent_id, business_attempt, manifest_digest))"
)
_CREATE_PUB_RUN_INDEX: Final[str] = (
    "CREATE INDEX IF NOT EXISTS idx_ge_parent_publications_run "
    "ON ge_parent_publications (owner_id, run_id)"
)
_CREATE_PUB_REFS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_publication_refs ("
    "owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "group_id TEXT NOT NULL, "
    "child_id TEXT NOT NULL, "
    "category TEXT NOT NULL CHECK (category IN ('formal', 'supplemental')), "
    "group_revision INTEGER NOT NULL CHECK (group_revision >= 1), "
    "group_digest TEXT NOT NULL, "
    "revision_id TEXT NOT NULL, "
    "visibility TEXT NOT NULL CHECK (visibility IN ("
    "'prepared', 'visible', 'rejected_cancelled', 'rejected_expired', "
    "'withdrawn')), "
    "downloadable INTEGER NOT NULL CHECK (downloadable IN (0, 1)), "
    "staged_only INTEGER NOT NULL CHECK (staged_only IN (0, 1)), "
    "delivery_phase TEXT NOT NULL DEFAULT 'normal' "
    "CHECK (delivery_phase IN ('normal', 'late')), "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "CHECK (NOT (staged_only = 1 AND downloadable = 1)), "
    "CHECK (NOT (visibility != 'visible' AND downloadable = 1)), "
    "PRIMARY KEY (owner_id, parent_id, business_attempt, manifest_digest, "
    "group_id))"
)
_CREATE_PUB_REFS_GROUP_IDX: Final[str] = (
    "CREATE INDEX IF NOT EXISTS idx_ge_publication_refs_group "
    "ON ge_publication_refs (owner_id, parent_id, group_id)"
)
_PUB_COLS: Final[str] = (
    "owner_id, parent_id, run_id, business_attempt, manifest_digest, "
    "execution_id, submission_id, pure_reuse, terminal_status, cancel_state, "
    "auth_generation, version, bound_revision_id, bound_revision_number, "
    "bound_mapping_digest, partial_deliverable, "
    "pending_late_delivery_stopped, failure_reason, parent_deadline_utc, "
    "late_delivery_window_seconds, late_delivery_max_attempts, deleted_at, "
    "settled_at, created_at, updated_at"
)
_REF_COLS: Final[str] = (
    "owner_id, parent_id, business_attempt, manifest_digest, group_id, "
    "child_id, category, group_revision, group_digest, revision_id, "
    "visibility, downloadable, staged_only, delivery_phase, created_at, "
    "updated_at"
)


class PubUpdate(NamedTuple):
    """Atomic CAS transition payload for ``ge_parent_publications``."""

    expected_version: int
    terminal_status: str | None
    cancel_state: str
    auth_generation: int
    revision: tuple[str | None, int | None, str | None]
    flags: tuple[bool, bool]
    failure_reason: str | None
    deleted_at: int | None
    settled_at: int | None
    updated_at: int


class RefWrite(NamedTuple):
    """Upsert specification for one ``ge_publication_refs`` row."""

    run: RunKey
    group: Group
    revision_id: str
    visibility: str
    downloadable: bool
    staged_only: bool
    now: int
    delivery_phase: str = "normal"


class RunsRowState(NamedTuple):
    """Minimal authoritative projection of a matching legacy ``runs`` row."""

    status: str
    revision: int


class RunsSettleSpec(NamedTuple):
    """Target terminal state and timestamp for syncing a ``runs`` row."""

    status: str
    now: int
    error: str | None = None


class PubAuditEvent(NamedTuple):
    """Structured audit event emitted through ``ledger.record``."""

    event_key: str
    event_type: str
    payload: Mapping[str, object]
    generation: int


class DownloadRefRow(NamedTuple):
    """Deterministic projection of the latest ref row for download checks."""

    revision_id: str
    visibility: str
    downloadable: bool
    staged_only: bool
    business_attempt: int
    manifest_digest: str
    child_id: str


def ensure_publication_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_parent_publications`` and ref tables."""
    conn.execute(_CREATE_PUBLICATIONS_DDL)
    conn.execute(_CREATE_PUB_RUN_INDEX)
    conn.execute(_CREATE_PUB_REFS_DDL)
    conn.execute(_CREATE_PUB_REFS_GROUP_IDX)


def require_publication_write_mode(conn: sqlite3.Connection) -> None:
    """Fail closed while the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; publication writes are blocked",
        )


def _row_to_pub(row: tuple[object, ...]) -> PublicationRow:
    return PublicationRow(
        owner_id=str(row[0]),
        parent_id=str(row[1]),
        run_id=str(row[2]),
        business_attempt=int(str(row[3])),
        manifest_digest=str(row[4]),
        execution_id=str(row[5]),
        submission_id=str(row[6]),
        pure_reuse=bool(row[7]),
        terminal_status=str(row[8]) if row[8] is not None else None,
        cancel_state=str(row[9]),
        auth_generation=int(str(row[10])),
        version=int(str(row[11])),
        bound_revision_id=str(row[12]) if row[12] is not None else None,
        bound_revision_number=(
            int(str(row[13])) if row[13] is not None else None
        ),
        bound_mapping_digest=str(row[14]) if row[14] is not None else None,
        partial_deliverable=bool(row[15]),
        pending_late_delivery_stopped=bool(row[16]),
        failure_reason=str(row[17]) if row[17] is not None else None,
        parent_deadline_utc=(
            int(str(row[18])) if row[18] is not None else None
        ),
        late_delivery_window_seconds=int(str(row[19])),
        late_delivery_max_attempts=int(str(row[20])),
        deleted_at=int(str(row[21])) if row[21] is not None else None,
        settled_at=int(str(row[22])) if row[22] is not None else None,
        created_at=int(str(row[23])),
        updated_at=int(str(row[24])),
    )


def _row_to_ref(row: tuple[object, ...]) -> PublicationRef:
    return PublicationRef(
        owner_id=str(row[0]),
        parent_id=str(row[1]),
        business_attempt=int(str(row[2])),
        manifest_digest=str(row[3]),
        group_id=str(row[4]),
        child_id=str(row[5]),
        category=str(row[6]),
        group_revision=int(str(row[7])),
        group_digest=str(row[8]),
        revision_id=str(row[9]),
        visibility=str(row[10]),
        downloadable=bool(row[11]),
        staged_only=bool(row[12]),
        delivery_phase=str(row[13]),
        created_at=int(str(row[14])),
        updated_at=int(str(row[15])),
    )


def fetch_publication_row(
    conn: sqlite3.Connection, run: RunKey
) -> PublicationRow | None:
    """Load the authoritative publication row for ``run`` if present."""
    if not table_exists(conn, "ge_parent_publications"):
        return None
    row = conn.execute(
        f"SELECT {_PUB_COLS} FROM ge_parent_publications "
        "WHERE owner_id = ? AND parent_id = ? "
        "AND business_attempt = ? AND manifest_digest = ?",
        (
            run.owner_id,
            run.parent_id,
            run.business_attempt,
            run.manifest_digest,
        ),
    ).fetchone()
    return _row_to_pub(row) if row is not None else None


def fetch_publication_by_run_id(
    conn: sqlite3.Connection, owner_id: str, run_id: str
) -> PublicationRow | None:
    """Load the latest publication row matching ``(owner_id, run_id)``."""
    if not table_exists(conn, "ge_parent_publications"):
        return None
    row = conn.execute(
        f"SELECT {_PUB_COLS} FROM ge_parent_publications "
        "WHERE owner_id = ? AND run_id = ? "
        "ORDER BY business_attempt DESC, version DESC LIMIT 1",
        (owner_id, run_id),
    ).fetchone()
    return _row_to_pub(row) if row is not None else None


def insert_publication_if_absent(
    conn: sqlite3.Connection, run: RunKey, now: int
) -> PublicationRow:
    """Ensure a baseline non-terminal publication row exists inside ``tx``."""
    conn.execute(
        f"INSERT OR IGNORE INTO ge_parent_publications ({_PUB_COLS}) VALUES ("
        + ", ".join("?" for _ in range(25))
        + ")",
        (
            run.owner_id,
            run.parent_id,
            run.run_id,
            run.business_attempt,
            run.manifest_digest,
            run.execution_id,
            run.submission_id,
            int(run.pure_reuse),
            None,
            "none",
            1,
            1,
            None,
            None,
            None,
            0,
            0,
            None,
            run.parent_deadline_utc,
            run.late_delivery_window_seconds,
            run.late_delivery_max_attempts,
            None,
            None,
            now,
            now,
        ),
    )
    row = fetch_publication_row(conn, run)
    if row is None:
        raise LedgerError("publication_row_missing", run.parent_id)
    return row


def cas_update_publication(
    conn: sqlite3.Connection, run: RunKey, update: PubUpdate
) -> bool:
    """Apply an optimistic CAS update guarded by ``expected_version``."""
    cur = conn.execute(
        "UPDATE ge_parent_publications SET "
        "terminal_status = ?, cancel_state = ?, auth_generation = ?, "
        "version = version + 1, bound_revision_id = ?, "
        "bound_revision_number = ?, bound_mapping_digest = ?, "
        "partial_deliverable = ?, pending_late_delivery_stopped = ?, "
        "failure_reason = ?, deleted_at = ?, settled_at = ?, "
        "updated_at = MAX(updated_at, ?) "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND version = ?",
        (
            update.terminal_status,
            update.cancel_state,
            update.auth_generation,
            update.revision[0],
            update.revision[1],
            update.revision[2],
            int(update.flags[0]),
            int(update.flags[1]),
            update.failure_reason,
            update.deleted_at,
            update.settled_at,
            update.updated_at,
            run.owner_id,
            run.parent_id,
            run.business_attempt,
            run.manifest_digest,
            update.expected_version,
        ),
    )
    return cur.rowcount == 1


def upsert_publication_ref(conn: sqlite3.Connection, spec: RefWrite) -> None:
    """Insert or transition one revision-bound publication group ref."""
    run = spec.run
    grp = spec.group
    conn.execute(
        f"INSERT INTO ge_publication_refs ({_REF_COLS}) VALUES ("
        + ", ".join("?" for _ in range(16))
        + ") ON CONFLICT(owner_id, parent_id, business_attempt, "
        "manifest_digest, group_id) DO UPDATE SET "
        "revision_id = excluded.revision_id, "
        "visibility = excluded.visibility, "
        "downloadable = excluded.downloadable, "
        "staged_only = excluded.staged_only, "
        "delivery_phase = excluded.delivery_phase, "
        "updated_at = MAX("
        "ge_publication_refs.updated_at, excluded.updated_at) "
        "WHERE ge_publication_refs.visibility = 'prepared'",
        (
            run.owner_id,
            run.parent_id,
            run.business_attempt,
            run.manifest_digest,
            grp.id,
            grp.child_id,
            grp.category,
            grp.group_revision,
            grp.group_digest,
            spec.revision_id,
            spec.visibility,
            int(spec.downloadable),
            int(spec.staged_only),
            spec.delivery_phase,
            spec.now,
            spec.now,
        ),
    )


def mark_prepared_refs_rejected(
    conn: sqlite3.Connection, run: RunKey, now: int
) -> None:
    """Permanently block prepared-only refs after confirmed cancellation."""
    conn.execute(
        "UPDATE ge_publication_refs SET visibility = ?, downloadable = 0, "
        "staged_only = 1, updated_at = MAX(updated_at, ?) "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? AND visibility = ?",
        (
            REF_VISIBILITY_REJECTED_CANCELLED,
            now,
            run.owner_id,
            run.parent_id,
            run.business_attempt,
            run.manifest_digest,
            REF_VISIBILITY_PREPARED,
        ),
    )


def fetch_publication_refs(
    conn: sqlite3.Connection, run: RunKey
) -> tuple[PublicationRef, ...]:
    """Return every staged, visible, or rejected ref for ``run``."""
    if not table_exists(conn, "ge_publication_refs"):
        return ()
    rows = conn.execute(
        f"SELECT {_REF_COLS} FROM ge_publication_refs "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ? ORDER BY category ASC, child_id ASC, "
        "group_id ASC",
        (
            run.owner_id,
            run.parent_id,
            run.business_attempt,
            run.manifest_digest,
        ),
    ).fetchall()
    return tuple(_row_to_ref(row) for row in rows)


def fetch_parent_deadline(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> int | None:
    """Read immutable parent deadline from ``ge_parents`` when present."""
    if not table_exists(conn, "ge_parents"):
        return None
    row = conn.execute(
        "SELECT deadline FROM ge_parents WHERE owner_id = ? AND parent_id = ?",
        (owner_id, parent_id),
    ).fetchone()
    return int(str(row[0])) if row is not None and row[0] is not None else None


def fetch_parent_cancel_flag(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> bool:
    """Return True if parent sentinel dispatch control is cancelled."""
    if not table_exists(conn, "ge_dispatch_controls"):
        return False
    row = conn.execute(
        "SELECT cancelled FROM ge_dispatch_controls "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = '*'",
        (owner_id, parent_id),
    ).fetchone()
    return bool(row[0]) if row is not None else False


def fetch_child_cancel_flag(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> bool:
    """Return True if a specific child dispatch control is cancelled."""
    if not table_exists(conn, "ge_dispatch_controls"):
        return False
    row = conn.execute(
        "SELECT cancelled FROM ge_dispatch_controls "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, child_id),
    ).fetchone()
    return bool(row[0]) if row is not None else False


def fetch_active_pins(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> tuple[tuple[str, int, int, str], ...]:
    """Return active pinned artifact keys and digests for ``parent_id``."""
    if not table_exists(conn, "ge_reference_pins"):
        return ()
    rows = conn.execute(
        "SELECT artifact_id, logical_version, file_version, content_digest "
        "FROM ge_reference_pins "
        "WHERE owner_id = ? AND parent_id = ? AND state = 'active'",
        (owner_id, parent_id),
    ).fetchall()
    return tuple(
        (str(r[0]), int(str(r[1])), int(str(r[2])), str(r[3])) for r in rows
    )


def is_artifact_row_invalid(
    conn: sqlite3.Connection,
    owner_id: str,
    candidate_id: str,
    digests: tuple[str, ...],
) -> bool:
    """Return True if an owned matching artifact is deleted or unusable."""
    if not table_exists(conn, "ge_artifact_versions"):
        return False
    placeholders = ", ".join("?" for _ in digests)
    row = conn.execute(
        "SELECT 1 FROM ge_artifact_versions "
        "WHERE owner_id = ? AND (artifact_id = ? "
        f"OR content_digest IN ({placeholders})) "
        "AND (deleted_at IS NOT NULL OR available = 0 OR contaminated = 1) "
        "LIMIT 1",
        (owner_id, candidate_id, *digests),
    ).fetchone()
    return row is not None


def fetch_runs_row(
    conn: sqlite3.Connection, owner_id: str, run_id: str
) -> RunsRowState | None:
    """Load matching ``runs`` status and CAS revision when table exists."""
    if not table_exists(conn, "runs"):
        return None
    row = conn.execute(
        "SELECT status, revision FROM runs WHERE run_id = ? AND user_id = ?",
        (run_id, owner_id),
    ).fetchone()
    if row is None:
        return None
    return RunsRowState(str(row[0]), int(str(row[1])))


def cas_update_runs_terminal(
    conn: sqlite3.Connection,
    run: RunKey,
    runs_row: RunsRowState,
    spec: RunsSettleSpec,
) -> bool:
    """Atomically settle a still-running ``runs`` row inside the same tx."""
    if spec.status not in {
        TERMINAL_SUCCEEDED,
        TERMINAL_FAILED,
        TERMINAL_CANCELLED,
    }:
        return False
    updated_iso = datetime.fromtimestamp(spec.now, tz=UTC).isoformat()
    cur = conn.execute(
        "UPDATE runs SET status = ?, stage = NULL, error = ?, "
        "updated_at = ?, revision = revision + 1 "
        "WHERE run_id = ? AND user_id = ? AND status = 'running' "
        "AND revision = ?",
        (
            spec.status,
            spec.error,
            updated_iso,
            run.run_id,
            run.owner_id,
            runs_row.revision,
        ),
    )
    return cur.rowcount == 1


def emit_publication_event(
    tx: Tx,
    run: RunKey,
    spec: PubAuditEvent,
) -> None:
    """Persist an idempotent durable publication audit event via ``record``."""
    scope_id = (
        f"publication:{run.owner_id}:{run.parent_id}:"
        f"{run.business_attempt}:{run.manifest_digest[:16]}"
    )
    expected = get_aggregate_version(tx.conn, run.owner_id, scope_id)
    evt = Event.create(
        Event(
            owner_id=run.owner_id,
            scope_id=scope_id,
            event_key=spec.event_key,
            event_type=spec.event_type,
            payload=dict(spec.payload),
            recorded_at=tx.now,
            generation=spec.generation,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, evt, expected=expected)
    receipt = (
        record(tx, evt, expected=receipt.version)
        if receipt.version_conflict
        else receipt
    )
    if receipt.applied or receipt.duplicate:
        return
    raise LedgerError(
        receipt.reason or "publication_audit_failed", spec.event_type
    )


def fetch_latest_publication_deleted(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> bool:
    """Return True if the latest publication attempt for parent is deleted."""
    if not table_exists(conn, "ge_parent_publications"):
        return False
    row = conn.execute(
        "SELECT deleted_at FROM ge_parent_publications "
        "WHERE owner_id = ? AND parent_id = ? "
        "ORDER BY business_attempt DESC, updated_at DESC, version DESC "
        "LIMIT 1",
        (owner_id, parent_id),
    ).fetchone()
    return row is not None and row[0] is not None


def fetch_publication_status_row(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    ref: DownloadRefRow,
) -> tuple[str | None, str, int | None] | None:
    """Load status, cancel state, and deletion timestamp matching ``ref``."""
    row = conn.execute(
        "SELECT terminal_status, cancel_state, deleted_at "
        "FROM ge_parent_publications "
        "WHERE owner_id = ? AND parent_id = ? AND business_attempt = ? "
        "AND manifest_digest = ?",
        (owner_id, parent_id, ref.business_attempt, ref.manifest_digest),
    ).fetchone()
    if row is None:
        return None
    return (
        str(row[0]) if row[0] is not None else None,
        str(row[1]),
        int(str(row[2])) if row[2] is not None else None,
    )


def fetch_download_ref_row(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    group_id: str,
) -> DownloadRefRow | None:
    """Load the latest ref row deterministically for download authorization."""
    row = conn.execute(
        "SELECT revision_id, visibility, downloadable, staged_only, "
        "business_attempt, manifest_digest, child_id "
        "FROM ge_publication_refs "
        "WHERE owner_id = ? AND parent_id = ? AND group_id = ? "
        "ORDER BY business_attempt DESC, updated_at DESC, "
        "group_revision DESC LIMIT 1",
        (owner_id, parent_id, group_id),
    ).fetchone()
    if row is None:
        return None
    return DownloadRefRow(
        revision_id=str(row[0]),
        visibility=str(row[1]),
        downloadable=bool(row[2]),
        staged_only=bool(row[3]),
        business_attempt=int(str(row[4])),
        manifest_digest=str(row[5]),
        child_id=str(row[6]),
    )


def _parse_member_entry(
    item: object,
) -> tuple[str, str, tuple[str, ...]] | None:
    if not isinstance(item, Mapping):
        return None
    cand_id = item.get("candidate_id")
    digest = item.get("digest")
    raw_grounds = item.get("grounding_digests", ())
    valid_strings = isinstance(cand_id, str) and bool(cand_id)
    valid_digest = isinstance(digest, str) and bool(digest)
    valid_grounds = isinstance(raw_grounds, (list, tuple)) and all(
        isinstance(g, str) and g for g in raw_grounds
    )
    if not (valid_strings and valid_digest and valid_grounds):
        return None
    return (str(cand_id), str(digest), tuple(raw_grounds))


def _decode_members_json(
    raw_json: object,
) -> tuple[tuple[tuple[str, str, tuple[str, ...]], ...] | None, str | None]:
    try:
        parsed = json.loads(str(raw_json))
    except (TypeError, ValueError):
        return None, "group_members_corrupt"
    if not isinstance(parsed, list):
        return None, "group_members_corrupt"
    members: list[tuple[str, str, tuple[str, ...]]] = []
    for item in parsed:
        entry = _parse_member_entry(item)
        if entry is None:
            return None, "group_members_corrupt"
        members.append(entry)
    return tuple(members), None


def fetch_group_members_json(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    group_id: str,
) -> tuple[tuple[tuple[str, str, tuple[str, ...]], ...] | None, str | None]:
    """Load ``(candidate_id, digest, grounding)`` rows from ``ge_groups``."""
    if not table_exists(conn, "ge_groups"):
        return None, None
    row = conn.execute(
        "SELECT owner_id, parent_id, members_json FROM ge_groups "
        "WHERE group_id = ?",
        (group_id,),
    ).fetchone()
    if row is None:
        return None, None
    if str(row[0]) != owner_id or str(row[1]) != parent_id:
        return None, "group_scope_mismatch"
    return _decode_members_json(row[2])


def ref_is_visible(ref: PublicationRef) -> bool:
    """Return True strictly when a ref is visible and not staged-only."""
    return ref.visibility == REF_VISIBILITY_VISIBLE and not ref.staged_only
