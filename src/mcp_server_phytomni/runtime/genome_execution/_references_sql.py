# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, row codecs, and safe hold probes for artifact references."""

from __future__ import annotations

import sqlite3
from typing import Final, NamedTuple

from ._capacity_models import validate_proof
from ._references_models import (
    DEFAULT_DELEGATION_SCOPES,
    PIN_STATE_ACTIVE,
    PIN_STATE_RELEASED,
    ArtifactRow,
    ArtifactVersion,
    CopyNeed,
    CopyOutcome,
    PinnedRef,
    PinRow,
    Ref,
    artifact_insert_params,
    decode_str_tuple,
    is_authorized_for_row,
)
from .admission_record import Parent
from .capacity import (
    Allocation,
    CapacityProof,
    Demand,
    allocate,
    ensure_capacity_schema,
    realize,
    settle_failed_copy,
)
from .exit_obligations import table_exists
from .incidents import is_artifact_frozen, is_evidence_preserved
from .records import Tx

__all__ = [
    "CandidateFilter",
    "ensure_references_schema",
    "fetch_artifact_row",
    "list_candidate_artifact_rows",
    "insert_artifact_row",
    "mark_artifact_deleted",
    "next_pin_group_seq",
    "insert_pin_rows",
    "fetch_pin_rows_by_group",
    "count_active_pins_for_artifact",
    "count_active_pins_for_physical",
    "list_artifacts_for_physical",
    "release_pin_rows",
    "is_artifact_frozen_safe",
    "is_evidence_preserved_safe",
    "check_copy_artifact_state",
    "reserve_copy_need_in_tx",
    "settle_copy_need_in_tx",
]

_REFERENCES_SCHEMA_DDL: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS ge_artifact_versions (
        artifact_id TEXT NOT NULL,
        logical_version INTEGER NOT NULL,
        file_version INTEGER NOT NULL,
        content_digest TEXT NOT NULL,
        physical_object_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        source_kind TEXT NOT NULL,
        source_task_id TEXT,
        conversation_id TEXT,
        display_name TEXT NOT NULL,
        delivery_entry TEXT,
        delegated_to_json TEXT NOT NULL,
        delegation_scope TEXT,
        derived_from_json TEXT NOT NULL,
        available INTEGER NOT NULL,
        deleted_at INTEGER,
        contaminated INTEGER NOT NULL,
        version INTEGER NOT NULL,
        created_at INTEGER NOT NULL,
        PRIMARY KEY (artifact_id, logical_version, file_version)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_artifact_versions_owner_conv
    ON ge_artifact_versions (owner_id, conversation_id, display_name)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_artifact_versions_physical
    ON ge_artifact_versions (physical_object_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_artifact_versions_digest
    ON ge_artifact_versions (content_digest)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_reference_pins (
        pin_group_id TEXT NOT NULL,
        group_seq INTEGER NOT NULL,
        owner_id TEXT NOT NULL,
        parent_id TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        logical_version INTEGER NOT NULL,
        file_version INTEGER NOT NULL,
        content_digest TEXT NOT NULL,
        physical_object_id TEXT NOT NULL,
        display_name TEXT NOT NULL,
        source_kind TEXT NOT NULL,
        source_task_id TEXT,
        artifact_owner_id TEXT NOT NULL,
        delegated_scope TEXT,
        delivery_entry TEXT,
        provenance_label TEXT NOT NULL,
        access_mode TEXT NOT NULL,
        copy_reason TEXT,
        copy_written INTEGER NOT NULL,
        state TEXT NOT NULL,
        bound_at INTEGER NOT NULL,
        released_at INTEGER,
        PRIMARY KEY (
            pin_group_id, artifact_id, logical_version, file_version
        )
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_reference_pins_artifact
    ON ge_reference_pins (artifact_id, logical_version, file_version, state)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_reference_pins_parent
    ON ge_reference_pins (owner_id, parent_id, state)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_reference_pins_physical
    ON ge_reference_pins (physical_object_id, state)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_reference_pins_digest
    ON ge_reference_pins (content_digest, state)
    """,
)

_ARTIFACT_COLS: Final[str] = (
    "artifact_id, logical_version, file_version, content_digest, "
    "physical_object_id, owner_id, source_kind, source_task_id, "
    "conversation_id, display_name, delivery_entry, delegated_to_json, "
    "delegation_scope, derived_from_json, available, deleted_at, "
    "contaminated, version, created_at"
)

_PIN_COLS: Final[str] = (
    "pin_group_id, group_seq, owner_id, parent_id, artifact_id, "
    "logical_version, file_version, content_digest, physical_object_id, "
    "display_name, source_kind, source_task_id, artifact_owner_id, "
    "delegated_scope, delivery_entry, provenance_label, access_mode, "
    "copy_reason, copy_written, state, bound_at, released_at"
)


class CandidateFilter(NamedTuple):
    """Exact optional SQL column filters for candidate lookup."""

    artifact_id: str | None = None
    logical_version: int | None = None
    file_version: int | None = None
    display_name: str | None = None
    source_kind: str | None = None
    source_task_id: str | None = None


def _opt_str(value: object) -> str | None:
    return str(value) if value is not None else None


def _opt_int(value: object) -> int | None:
    return int(str(value)) if value is not None else None


def _row_to_artifact(row: tuple[object, ...]) -> ArtifactRow:
    return ArtifactVersion(
        artifact_id=str(row[0]),
        logical_version=int(str(row[1])),
        file_version=int(str(row[2])),
        content_digest=str(row[3]),
        physical_object_id=str(row[4]),
        owner_id=str(row[5]),
        source_kind=str(row[6]),
        source_task_id=_opt_str(row[7]),
        conversation_id=_opt_str(row[8]),
        display_name=str(row[9]),
        delivery_entry=_opt_str(row[10]),
        delegated_to_owner_ids=decode_str_tuple(str(row[11])),
        delegation_scope=_opt_str(row[12]),
        derived_from_artifact_ids=decode_str_tuple(str(row[13])),
        available=bool(int(str(row[14]))),
        deleted_at=_opt_int(row[15]),
        contaminated=bool(int(str(row[16]))),
        version=int(str(row[17])),
        created_at=int(str(row[18])),
    )


def _row_to_pin(row: tuple[object, ...]) -> PinRow:
    ref = Ref(
        artifact_id=str(row[4]),
        logical_version=int(str(row[5])),
        file_version=int(str(row[6])),
        content_digest=str(row[7]),
        display_name=str(row[9]),
        source_kind=str(row[10]),
        source_task_id=_opt_str(row[11]),
        delegated_scope=_opt_str(row[13]),
        delivery_entry=_opt_str(row[14]),
        copy_reason=_opt_str(row[17]),
        provenance_label=str(row[15]),
    )
    return PinRow(
        pin_group_id=str(row[0]),
        group_seq=int(str(row[1])),
        owner_id=str(row[2]),
        parent_id=str(row[3]),
        pinned=PinnedRef(
            ref=ref,
            artifact_owner_id=str(row[12]),
            physical_object_id=str(row[8]),
            provenance_label=str(row[15]),
            access_mode=str(row[16]),
            copy_reason=_opt_str(row[17]),
            copy_written=bool(int(str(row[18]))),
            state=str(row[19]),
            bound_at=int(str(row[20])),
            released_at=_opt_int(row[21]),
        ),
    )


def _pin_insert_params(row: PinRow) -> tuple[object, ...]:
    pinned = row.pinned
    ref = pinned.ref
    return (
        row.pin_group_id,
        row.group_seq,
        row.owner_id,
        row.parent_id,
        ref.artifact_id,
        ref.logical_version,
        ref.file_version,
        ref.content_digest,
        pinned.physical_object_id,
        ref.display_name,
        ref.source_kind,
        ref.source_task_id,
        pinned.artifact_owner_id,
        ref.delegated_scope,
        ref.delivery_entry,
        pinned.provenance_label,
        pinned.access_mode,
        pinned.copy_reason,
        int(pinned.copy_written),
        pinned.state,
        pinned.bound_at,
        pinned.released_at,
    )


def ensure_references_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_*`` artifact reference and pin tables."""
    for ddl in _REFERENCES_SCHEMA_DDL:
        conn.execute(ddl)


def fetch_artifact_row(
    conn: sqlite3.Connection,
    artifact_id: str,
    logical_version: int,
    file_version: int,
) -> ArtifactRow | None:
    """Load one exact artifact version row if the table and key exist."""
    if not table_exists(conn, "ge_artifact_versions"):
        return None
    row = conn.execute(
        f"SELECT {_ARTIFACT_COLS} FROM ge_artifact_versions "
        "WHERE artifact_id = ? AND logical_version = ? AND file_version = ?",
        (artifact_id, logical_version, file_version),
    ).fetchone()
    return _row_to_artifact(row) if row is not None else None


def list_candidate_artifact_rows(
    conn: sqlite3.Connection, filters: CandidateFilter
) -> tuple[ArtifactRow, ...]:
    """Query live non-deleted artifact candidates using bound filters."""
    if not table_exists(conn, "ge_artifact_versions"):
        return ()
    clauses = ["available = 1", "deleted_at IS NULL", "contaminated = 0"]
    params: list[object] = []
    for col, value in (
        ("artifact_id", filters.artifact_id),
        ("logical_version", filters.logical_version),
        ("file_version", filters.file_version),
        ("display_name", filters.display_name),
        ("source_kind", filters.source_kind),
        ("source_task_id", filters.source_task_id),
    ):
        if value is not None:
            clauses.append(f"{col} = ?")
            params.append(value)
    where_sql = " AND ".join(clauses)
    rows = conn.execute(
        f"SELECT {_ARTIFACT_COLS} FROM ge_artifact_versions "
        f"WHERE {where_sql} "
        "ORDER BY artifact_id ASC, logical_version ASC, file_version ASC",
        tuple(params),
    ).fetchall()
    return tuple(_row_to_artifact(row) for row in rows)


def insert_artifact_row(conn: sqlite3.Connection, row: ArtifactRow) -> None:
    """Insert one validated immutable artifact version row."""
    placeholders = ", ".join("?" for _ in range(19))
    conn.execute(
        f"INSERT INTO ge_artifact_versions ({_ARTIFACT_COLS}) "
        f"VALUES ({placeholders})",
        artifact_insert_params(row),
    )


def mark_artifact_deleted(
    conn: sqlite3.Connection,
    artifact_id: str,
    logical_version: int,
    file_version: int,
    deleted_at: int,
) -> None:
    """Soft-delete one logical artifact version without cascading."""
    conn.execute(
        "UPDATE ge_artifact_versions SET available = 0, deleted_at = ?, "
        "version = version + 1 "
        "WHERE artifact_id = ? AND logical_version = ? AND file_version = ?",
        (deleted_at, artifact_id, logical_version, file_version),
    )


def next_pin_group_seq(conn: sqlite3.Connection) -> int:
    """Allocate the next monotonic pin group sequence number."""
    row = conn.execute(
        "SELECT COALESCE(MAX(group_seq), 0) + 1 FROM ge_reference_pins"
    ).fetchone()
    return int(str(row[0])) if row is not None else 1


def insert_pin_rows(
    conn: sqlite3.Connection, rows: tuple[PinRow, ...]
) -> None:
    """Insert every pin row of an authorized group inside caller's Tx."""
    placeholders = ", ".join("?" for _ in range(22))
    conn.executemany(
        f"INSERT INTO ge_reference_pins ({_PIN_COLS}) VALUES ({placeholders})",
        [_pin_insert_params(row) for row in rows],
    )


def fetch_pin_rows_by_group(
    conn: sqlite3.Connection,
    pin_group_id: str,
    *,
    owner_id: str | None = None,
) -> tuple[PinRow, ...]:
    """Fetch all pin rows belonging to one pin group."""
    if not table_exists(conn, "ge_reference_pins"):
        return ()
    if owner_id is None:
        rows = conn.execute(
            f"SELECT {_PIN_COLS} FROM ge_reference_pins "
            "WHERE pin_group_id = ? "
            "ORDER BY artifact_id ASC, logical_version ASC, file_version ASC",
            (pin_group_id,),
        ).fetchall()
    else:
        rows = conn.execute(
            f"SELECT {_PIN_COLS} FROM ge_reference_pins "
            "WHERE pin_group_id = ? AND owner_id = ? "
            "ORDER BY artifact_id ASC, logical_version ASC, file_version ASC",
            (pin_group_id, owner_id),
        ).fetchall()
    return tuple(_row_to_pin(row) for row in rows)


def count_active_pins_for_artifact(
    conn: sqlite3.Connection,
    artifact_id: str,
    logical_version: int,
    file_version: int,
) -> int:
    """Count active dependency pins protecting one logical artifact version."""
    if not table_exists(conn, "ge_reference_pins"):
        return 0
    row = conn.execute(
        "SELECT COUNT(*) FROM ge_reference_pins "
        "WHERE artifact_id = ? AND logical_version = ? "
        "AND file_version = ? AND state = ?",
        (artifact_id, logical_version, file_version, PIN_STATE_ACTIVE),
    ).fetchone()
    return int(str(row[0])) if row is not None else 0


def count_active_pins_for_physical(
    conn: sqlite3.Connection, physical_object_id: str
) -> int:
    """Count active dependency pins referencing one physical object."""
    if not table_exists(conn, "ge_reference_pins"):
        return 0
    row = conn.execute(
        "SELECT COUNT(*) FROM ge_reference_pins "
        "WHERE physical_object_id = ? AND state = ?",
        (physical_object_id, PIN_STATE_ACTIVE),
    ).fetchone()
    return int(str(row[0])) if row is not None else 0


def list_artifacts_for_physical(
    conn: sqlite3.Connection, physical_object_id: str
) -> tuple[ArtifactRow, ...]:
    """List all logical artifact versions backed by one physical object."""
    if not table_exists(conn, "ge_artifact_versions"):
        return ()
    rows = conn.execute(
        f"SELECT {_ARTIFACT_COLS} FROM ge_artifact_versions "
        "WHERE physical_object_id = ? "
        "ORDER BY artifact_id ASC, logical_version ASC, file_version ASC",
        (physical_object_id,),
    ).fetchall()
    return tuple(_row_to_artifact(row) for row in rows)


def release_pin_rows(
    conn: sqlite3.Connection,
    pin_group_id: str,
    *,
    released_at: int,
    owner_id: str | None = None,
) -> int:
    """Transition active pins in one group to released state."""
    if not table_exists(conn, "ge_reference_pins"):
        return 0
    if owner_id is None:
        cursor = conn.execute(
            "UPDATE ge_reference_pins SET state = ?, released_at = ? "
            "WHERE pin_group_id = ? AND state = ?",
            (
                PIN_STATE_RELEASED,
                released_at,
                pin_group_id,
                PIN_STATE_ACTIVE,
            ),
        )
    else:
        cursor = conn.execute(
            "UPDATE ge_reference_pins SET state = ?, released_at = ? "
            "WHERE pin_group_id = ? AND owner_id = ? AND state = ?",
            (
                PIN_STATE_RELEASED,
                released_at,
                pin_group_id,
                owner_id,
                PIN_STATE_ACTIVE,
            ),
        )
    return max(0, int(cursor.rowcount))


def is_artifact_frozen_safe(
    tx: Tx,
    *,
    artifact_id: str,
    content_digest: str,
    owner_id: str,
    is_historical: bool = True,
) -> bool:
    """Check containment holds safely even before incident tables exist."""
    if not table_exists(tx.conn, "ge_containment_holds"):
        return False
    return is_artifact_frozen(
        tx,
        artifact_id=artifact_id,
        content_digest=content_digest,
        owner_id=owner_id,
        is_historical=is_historical,
    )


def is_evidence_preserved_safe(
    tx: Tx, *, artifact_id: str, owner_id: str
) -> bool:
    """Check evidence preservation holds safely before table creation."""
    if not table_exists(tx.conn, "ge_containment_holds"):
        return False
    return is_evidence_preserved(
        tx, artifact_id=artifact_id, owner_id=owner_id
    )


def _has_active_parent_pin(
    conn: sqlite3.Connection, parent: Parent, art: ArtifactRow
) -> bool:
    if not table_exists(conn, "ge_reference_pins"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_reference_pins "
        "WHERE owner_id = ? AND parent_id = ? AND artifact_id = ? "
        "AND logical_version = ? AND file_version = ? AND state = ? LIMIT 1",
        (
            parent.owner_id,
            parent.id,
            art.artifact_id,
            art.logical_version,
            art.file_version,
            PIN_STATE_ACTIVE,
        ),
    ).fetchone()
    return row is not None


def _check_artifact_access(
    tx: Tx, parent: Parent, art: ArtifactRow
) -> str | None:
    pinned = _has_active_parent_pin(tx.conn, parent, art)
    auth = pinned or is_authorized_for_row(
        art,
        parent.owner_id,
        include_delegated=True,
        allowed_scopes=DEFAULT_DELEGATION_SCOPES,
    )
    checks = (
        (not auth, "unauthorized_ref"),
        (not pinned and art.deleted_at is not None, "artifact_deleted"),
        (not pinned and not art.available, "artifact_unavailable"),
        (art.contaminated, "artifact_contaminated"),
        (
            is_artifact_frozen_safe(
                tx,
                artifact_id=art.artifact_id,
                content_digest=art.content_digest,
                owner_id=art.owner_id,
            ),
            "artifact_frozen_by_hold",
        ),
    )
    return next((code for bad, code in checks if bad), None)


def check_copy_artifact_state(
    tx: Tx, parent: Parent, copy_need: CopyNeed
) -> str | None:
    """Verify parent acceptance, artifact auth, digest, deletion, and holds."""
    if not parent.accepted or not parent.owner_id or not parent.id:
        return "parent_not_accepted"
    art = fetch_artifact_row(
        tx.conn,
        copy_need.artifact_id,
        copy_need.logical_version,
        copy_need.file_version,
    )
    if art is None:
        return "artifact_version_not_found"
    if art.content_digest != copy_need.content_digest:
        return "content_digest_mismatch"
    return _check_artifact_access(tx, parent, art)


def _to_copy_outcome(alloc: Allocation) -> CopyOutcome:
    return CopyOutcome(
        alloc.allowed,
        alloc.written,
        alloc.copy_writers,
        alloc.allocation_id,
        alloc.actual,
        alloc.reserved,
        alloc.reconcile_required,
        alloc.rejection_reasons,
    )


def reserve_copy_need_in_tx(
    tx: Tx,
    parent: Parent,
    copy_need: CopyNeed,
    spec: tuple[int, str, str, str],
    proof: object,
) -> CopyOutcome:
    """Validate proof and artifact state, then reserve copy capacity."""
    copy_bytes, copy_slot_key, demand_key, access_mode = spec
    conn = tx.require_writable()
    ensure_references_schema(conn)
    ensure_capacity_schema(conn)
    checked_proof = validate_proof(CapacityProof() if proof is None else proof)
    if access_mode not in {"read_only", "copy_needed"}:
        return CopyOutcome(
            False, False, 0, None, 0, 0, False, ("invalid_access_mode",)
        )
    err = check_copy_artifact_state(tx, parent, copy_need)
    if err is not None:
        return CopyOutcome(False, False, 0, None, 0, 0, False, (err,))
    is_ro = access_mode == "read_only"
    demand = Demand(
        parent.owner_id,
        parent.id,
        demand_key,
        "copy",
        0 if is_ro else copy_bytes,
        copy_slot_key=copy_slot_key,
        read_only=is_ro,
    )
    return _to_copy_outcome(allocate(tx, demand, checked_proof))


def settle_copy_need_in_tx(
    tx: Tx,
    allocation_id: str,
    *,
    actual_written: int | None,
    succeeded: bool,
    reason: str,
) -> CopyOutcome:
    """Realize a succeeded copy or settle a failed copy by actual bytes."""
    alloc = (
        realize(tx, allocation_id, actual_general=actual_written)
        if succeeded
        else settle_failed_copy(
            tx, allocation_id, actual_written=actual_written, reason=reason
        )
    )
    return _to_copy_outcome(alloc)
