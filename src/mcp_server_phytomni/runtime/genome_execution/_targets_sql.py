# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal SQLite DDL, row codecs, and CAS queries for target delivery."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

from ...contracts.canonical_json import canonical_json_bytes
from ._ledger_sql import read_write_mode
from ._targets_models import (
    ParentGuardRow,
    TargetArchive,
    TargetClaim,
    TargetPointer,
    TargetPublicationRow,
    TargetReceipt,
)
from .exit_obligations import table_exists
from .records import WRITE_MODE_ACTIVE, LedgerWriteBlockedError

__all__ = [
    "ensure_targets_schema",
    "fetch_archive",
    "fetch_authoritative_parent_bounds",
    "fetch_child_cancelled",
    "fetch_claim",
    "fetch_group_digest",
    "fetch_obligation_blocked",
    "fetch_parent_pub_guard",
    "fetch_pointer",
    "fetch_publication",
    "fetch_receipt",
    "list_unresolved_publications",
    "require_targets_write_mode",
    "resolve_eligibility_scope",
    "update_claim_state",
    "upsert_archive",
    "upsert_claim",
    "upsert_pointer_monotonic",
    "upsert_publication",
    "upsert_receipt",
]

_CREATE_PUBLICATIONS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_target_publications ("
    "publication_key TEXT PRIMARY KEY, "
    "target TEXT NOT NULL CHECK (target IN ('bot', 'web')), "
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
    "run_id TEXT NOT NULL, child_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, source INTEGER NOT NULL CHECK "
    "(source >= 0), category TEXT NOT NULL CHECK (category IN "
    "('formal', 'supplemental')), group_id TEXT NOT NULL, "
    "group_revision INTEGER NOT NULL CHECK (group_revision >= 1), "
    "group_digest TEXT NOT NULL, revision_id TEXT NOT NULL, "
    "revision_number INTEGER NOT NULL CHECK (revision_number >= 1), "
    "mapping_digest TEXT NOT NULL, phase TEXT NOT NULL, "
    "state TEXT NOT NULL CHECK (state IN ('pending', 'open', "
    "'frozen_unknown', 'intercepted', 'rejected', 'superseded')), "
    "effective_at INTEGER, closed_at INTEGER, "
    "visible INTEGER NOT NULL CHECK (visible IN (0, 1)), "
    "delivery_index INTEGER, original_delivery_closed INTEGER NOT NULL "
    "CHECK (original_delivery_closed IN (0, 1)), "
    "linked_late INTEGER NOT NULL CHECK (linked_late IN (0, 1)), "
    "attempt_count INTEGER NOT NULL CHECK (attempt_count >= 0), "
    "reason TEXT, updated_at INTEGER NOT NULL CHECK (updated_at >= 0))"
)
_CREATE_POINTERS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_target_pointers ("
    "target TEXT NOT NULL CHECK (target IN ('bot', 'web')), "
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, current_revision_id TEXT NOT NULL, "
    "current_revision_number INTEGER NOT NULL CHECK "
    "(current_revision_number >= 1), current_mapping_digest TEXT NOT NULL, "
    "formal_map_json TEXT NOT NULL, "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
    "PRIMARY KEY (target, owner_id, parent_id, business_attempt, "
    "manifest_digest))"
)
_CREATE_RECEIPTS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_target_receipts ("
    "publication_key TEXT NOT NULL, "
    "target TEXT NOT NULL CHECK (target IN ('bot', 'web')), "
    "revision_id TEXT NOT NULL, receipt_digest TEXT NOT NULL, "
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, child_id TEXT NOT NULL, "
    "group_id TEXT NOT NULL, category TEXT NOT NULL CHECK (category IN "
    "('formal', 'supplemental')), effective_at INTEGER, "
    "saved INTEGER NOT NULL CHECK (saved IN (0, 1)), "
    "owner_readable INTEGER NOT NULL CHECK (owner_readable IN (0, 1)), "
    "credential_digest TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "PRIMARY KEY (publication_key, target, revision_id, receipt_digest))"
)
_CREATE_ARCHIVES_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_target_archives ("
    "target TEXT NOT NULL CHECK (target IN ('bot', 'web')), "
    "revision_id TEXT NOT NULL, owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, "
    "business_attempt INTEGER NOT NULL CHECK (business_attempt >= 0), "
    "manifest_digest TEXT NOT NULL, "
    "revision_number INTEGER NOT NULL CHECK (revision_number >= 1), "
    "mapping_digest TEXT NOT NULL, formal_map_json TEXT NOT NULL, "
    "group_digests_json TEXT NOT NULL, supplemental_ids_json TEXT NOT NULL, "
    "close_order_known INTEGER NOT NULL CHECK (close_order_known IN (0, 1)), "
    "closed_at INTEGER, verified_at INTEGER NOT NULL CHECK "
    "(verified_at >= 0), PRIMARY KEY (target, revision_id))"
)
_CREATE_CLAIMS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_target_claims ("
    "target TEXT NOT NULL CHECK (target IN ('bot', 'web')), "
    "object_key TEXT NOT NULL, owner_id TEXT NOT NULL, "
    "parent_id TEXT NOT NULL, worker_id TEXT NOT NULL, "
    "generation INTEGER NOT NULL CHECK (generation >= 1), "
    "lease_expires_at INTEGER NOT NULL CHECK (lease_expires_at >= 0), "
    "state TEXT NOT NULL CHECK (state IN ('claimed', 'completed', "
    "'released')), updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
    "PRIMARY KEY (target, object_key))"
)
_PUB_COLS: Final[str] = (
    "publication_key, target, owner_id, parent_id, run_id, child_id, "
    "business_attempt, manifest_digest, source, category, group_id, "
    "group_revision, group_digest, revision_id, revision_number, "
    "mapping_digest, phase, state, effective_at, closed_at, visible, "
    "delivery_index, original_delivery_closed, linked_late, attempt_count, "
    "reason, updated_at"
)


def _encode_map(values: Mapping[str, str]) -> str:
    return canonical_json_bytes(dict(sorted(values.items()))).decode("utf-8")


def _decode_map(raw: str) -> Mapping[str, str]:
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        return MappingProxyType({})
    return MappingProxyType(
        {str(k): str(v) for k, v in parsed.items() if isinstance(k, str)}
    )


def _decode_str_tuple(raw: str) -> tuple[str, ...]:
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        return ()
    return tuple(str(item) for item in parsed if isinstance(item, str))


def _row_to_pub(row: tuple[object, ...]) -> TargetPublicationRow:
    return TargetPublicationRow(
        str(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]),
        str(row[4]),
        str(row[5]),
        int(str(row[6])),
        str(row[7]),
        str(row[10]),
        int(str(row[11])),
        str(row[12]),
        int(str(row[8])),
        str(row[9]),
        str(row[13]),
        int(str(row[14])),
        str(row[15]),
        str(row[16]),
        str(row[17]),
        int(str(row[18])) if row[18] is not None else None,
        int(str(row[19])) if row[19] is not None else None,
        bool(row[20]),
        int(str(row[21])) if row[21] is not None else None,
        bool(row[22]),
        bool(row[23]),
        int(str(row[24])),
        str(row[25]) if row[25] is not None else None,
        int(str(row[26])),
    )


def ensure_targets_schema(conn: sqlite3.Connection) -> None:
    """Create all ``ge_target_*`` tables idempotently."""
    for ddl in (
        _CREATE_PUBLICATIONS_DDL,
        _CREATE_POINTERS_DDL,
        _CREATE_RECEIPTS_DDL,
        _CREATE_ARCHIVES_DDL,
        _CREATE_CLAIMS_DDL,
    ):
        conn.execute(ddl)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_target_pub_state "
        "ON ge_target_publications (state, owner_id, parent_id)"
    )


def require_targets_write_mode(conn: sqlite3.Connection) -> None:
    """Fail closed when the authoritative ledger is drained."""
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; target recovery writes are blocked",
        )


def fetch_claim(
    conn: sqlite3.Connection, target: str, object_key: str
) -> TargetClaim | None:
    """Fetch one persisted target claim without mutating it."""
    if not table_exists(conn, "ge_target_claims"):
        return None
    row = conn.execute(
        "SELECT target, object_key, worker_id, generation, "
        "lease_expires_at, state FROM ge_target_claims "
        "WHERE target = ? AND object_key = ?",
        (target, object_key),
    ).fetchone()
    if row is None:
        return None
    return TargetClaim(
        False,
        str(row[0]),
        str(row[1]),
        str(row[2]),
        int(str(row[3])),
        int(str(row[4])),
        str(row[5]),
        str(row[5]),
    )


def upsert_claim(
    conn: sqlite3.Connection,
    claim: TargetClaim,
    owner_parent: tuple[str, str],
    now: int,
) -> None:
    """Insert or replace one verified claim row under ``BEGIN IMMEDIATE``."""
    conn.execute(
        "INSERT INTO ge_target_claims (target, object_key, owner_id, "
        "parent_id, worker_id, generation, lease_expires_at, state, "
        "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(target, object_key) DO UPDATE SET "
        "worker_id = excluded.worker_id, generation = excluded.generation, "
        "lease_expires_at = excluded.lease_expires_at, "
        "state = excluded.state, "
        "updated_at = MAX(ge_target_claims.updated_at, excluded.updated_at)",
        (
            claim.target,
            claim.object_key,
            owner_parent[0],
            owner_parent[1],
            claim.worker_id,
            claim.generation,
            claim.lease_expires_at,
            claim.state,
            now,
        ),
    )


def update_claim_state(
    conn: sqlite3.Connection,
    key: tuple[str, str, str, int],
    state: str,
    now: int,
) -> bool:
    """Transition a matching ``(target, object_key, worker_id, gen)``."""
    if not table_exists(conn, "ge_target_claims"):
        return False
    cur = conn.execute(
        "UPDATE ge_target_claims SET state = ?, "
        "updated_at = MAX(updated_at, ?) WHERE target = ? "
        "AND object_key = ? AND worker_id = ? AND generation = ?",
        (state, now, key[0], key[1], key[2], key[3]),
    )
    return cur.rowcount == 1


def fetch_publication(
    conn: sqlite3.Connection, publication_key: str
) -> TargetPublicationRow | None:
    """Fetch one persisted target publication row by publication key."""
    if not table_exists(conn, "ge_target_publications"):
        return None
    row = conn.execute(
        f"SELECT {_PUB_COLS} FROM ge_target_publications "
        "WHERE publication_key = ?",
        (publication_key,),
    ).fetchone()
    return None if row is None else _row_to_pub(row)


def upsert_publication(
    conn: sqlite3.Connection, row: TargetPublicationRow
) -> None:
    """Persist one target publication row atomically."""
    placeholders = ", ".join("?" for _ in range(27))
    conn.execute(
        f"INSERT INTO ge_target_publications ({_PUB_COLS}) "
        f"VALUES ({placeholders}) ON CONFLICT(publication_key) DO UPDATE SET "
        "revision_id = excluded.revision_id, "
        "revision_number = excluded.revision_number, "
        "mapping_digest = excluded.mapping_digest, phase = excluded.phase, "
        "state = excluded.state, effective_at = COALESCE("
        "excluded.effective_at, ge_target_publications.effective_at), "
        "closed_at = COALESCE(excluded.closed_at, "
        "ge_target_publications.closed_at), visible = excluded.visible, "
        "delivery_index = COALESCE(excluded.delivery_index, "
        "ge_target_publications.delivery_index), "
        "original_delivery_closed = excluded.original_delivery_closed, "
        "linked_late = excluded.linked_late, "
        "attempt_count = excluded.attempt_count, reason = excluded.reason, "
        "updated_at = MAX(ge_target_publications.updated_at, "
        "excluded.updated_at)",
        (
            row.publication_key,
            row.target,
            row.owner_id,
            row.parent_id,
            row.run_id,
            row.child_id,
            row.business_attempt,
            row.manifest_digest,
            row.source,
            row.category,
            row.group_id,
            row.group_revision,
            row.group_digest,
            row.revision_id,
            row.revision_number,
            row.mapping_digest,
            row.phase,
            row.state,
            row.effective_at,
            row.closed_at,
            int(row.visible),
            row.delivery_index,
            int(row.original_delivery_closed),
            int(row.linked_late),
            row.attempt_count,
            row.reason,
            row.updated_at,
        ),
    )


def list_unresolved_publications(
    conn: sqlite3.Connection,
    *,
    owner_id: str | None = None,
    parent_id: str | None = None,
) -> tuple[TargetPublicationRow, ...]:
    """List pending or frozen-unknown target publications independently."""
    if not table_exists(conn, "ge_target_publications"):
        return ()
    clauses = ["state IN ('pending', 'frozen_unknown')"]
    params: list[object] = []
    if owner_id is not None:
        clauses.append("owner_id = ?")
        params.append(owner_id)
    if parent_id is not None:
        clauses.append("parent_id = ?")
        params.append(parent_id)
    rows = conn.execute(
        f"SELECT {_PUB_COLS} FROM ge_target_publications "
        f"WHERE {' AND '.join(clauses)} ORDER BY updated_at, publication_key",
        tuple(params),
    ).fetchall()
    return tuple(_row_to_pub(row) for row in rows)


def fetch_pointer(
    conn: sqlite3.Connection, scope: tuple[str, str, str, int, str]
) -> TargetPointer | None:
    """Return the monotonic formal revision pointer for one target scope."""
    if not table_exists(conn, "ge_target_pointers"):
        return None
    row = conn.execute(
        "SELECT target, owner_id, parent_id, business_attempt, "
        "manifest_digest, current_revision_id, current_revision_number, "
        "current_mapping_digest, formal_map_json, updated_at "
        "FROM ge_target_pointers WHERE target = ? AND owner_id = ? "
        "AND parent_id = ? AND business_attempt = ? AND manifest_digest = ?",
        scope,
    ).fetchone()
    if row is None:
        return None
    return TargetPointer(
        str(row[0]),
        str(row[1]),
        str(row[2]),
        int(str(row[3])),
        str(row[4]),
        str(row[5]),
        int(str(row[6])),
        str(row[7]),
        _decode_map(str(row[8])),
        int(str(row[9])),
    )


def upsert_pointer_monotonic(
    conn: sqlite3.Connection, pointer: TargetPointer
) -> tuple[bool, bool]:
    """Advance pointer only on strictly newer revision; never regress."""
    scope = (
        pointer.target,
        pointer.owner_id,
        pointer.parent_id,
        pointer.business_attempt,
        pointer.manifest_digest,
    )
    existing = fetch_pointer(conn, scope)
    if (
        existing is not None
        and pointer.current_revision_number <= existing.current_revision_number
    ):
        return False, False
    conn.execute(
        "INSERT INTO ge_target_pointers (target, owner_id, parent_id, "
        "business_attempt, manifest_digest, current_revision_id, "
        "current_revision_number, current_mapping_digest, formal_map_json, "
        "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(target, owner_id, parent_id, business_attempt, "
        "manifest_digest) DO UPDATE SET "
        "current_revision_id = excluded.current_revision_id, "
        "current_revision_number = excluded.current_revision_number, "
        "current_mapping_digest = excluded.current_mapping_digest, "
        "formal_map_json = excluded.formal_map_json, "
        "updated_at = MAX(ge_target_pointers.updated_at, excluded.updated_at) "
        "WHERE excluded.current_revision_number > "
        "ge_target_pointers.current_revision_number",
        (
            pointer.target,
            pointer.owner_id,
            pointer.parent_id,
            pointer.business_attempt,
            pointer.manifest_digest,
            pointer.current_revision_id,
            pointer.current_revision_number,
            pointer.current_mapping_digest,
            _encode_map(pointer.formal_map),
            pointer.updated_at,
        ),
    )
    return True, False


def upsert_receipt(conn: sqlite3.Connection, receipt: TargetReceipt) -> None:
    """Persist one target-isolated receipt/credential idempotently."""
    conn.execute(
        "INSERT INTO ge_target_receipts (publication_key, target, "
        "revision_id, receipt_digest, owner_id, parent_id, business_attempt, "
        "manifest_digest, child_id, group_id, category, effective_at, saved, "
        "owner_readable, credential_digest, recorded_at) VALUES "
        "(?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(publication_key, target, revision_id, receipt_digest) "
        "DO UPDATE SET saved = MAX(ge_target_receipts.saved, excluded.saved), "
        "owner_readable = MAX(ge_target_receipts.owner_readable, "
        "excluded.owner_readable), effective_at = COALESCE("
        "ge_target_receipts.effective_at, excluded.effective_at)",
        (
            receipt.publication_key,
            receipt.target,
            receipt.revision_id,
            receipt.receipt_digest,
            receipt.owner_id,
            receipt.parent_id,
            receipt.business_attempt,
            receipt.manifest_digest,
            receipt.child_id,
            receipt.group_id,
            receipt.category,
            receipt.effective_at,
            int(receipt.saved),
            int(receipt.owner_readable),
            receipt.credential_digest,
            receipt.recorded_at,
        ),
    )


def fetch_receipt(
    conn: sqlite3.Connection,
    target: str,
    publication_key: str,
    revision_id: str,
    receipt_digest: str | None = None,
) -> TargetReceipt | None:
    """Read one target-isolated durable receipt/credential."""
    if not table_exists(conn, "ge_target_receipts"):
        return None
    cols = (
        "publication_key, target, revision_id, receipt_digest, owner_id, "
        "parent_id, business_attempt, manifest_digest, child_id, group_id, "
        "category, effective_at, saved, owner_readable, credential_digest, "
        "recorded_at"
    )
    if receipt_digest is not None:
        row = conn.execute(
            f"SELECT {cols} FROM ge_target_receipts WHERE target = ? "
            "AND publication_key = ? AND revision_id = ? "
            "AND receipt_digest = ?",
            (target, publication_key, revision_id, receipt_digest),
        ).fetchone()
    else:
        row = conn.execute(
            f"SELECT {cols} FROM ge_target_receipts WHERE target = ? "
            "AND publication_key = ? AND revision_id = ? "
            "ORDER BY recorded_at DESC LIMIT 1",
            (target, publication_key, revision_id),
        ).fetchone()
    if row is None:
        return None
    return TargetReceipt(
        str(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]),
        str(row[4]),
        str(row[5]),
        int(str(row[6])),
        str(row[7]),
        str(row[8]),
        str(row[9]),
        str(row[10]),
        int(str(row[11])) if row[11] is not None else None,
        bool(row[12]),
        bool(row[13]),
        str(row[14]),
        int(str(row[15])),
    )


def _archive_identity_matches(
    prev: TargetArchive, archive: TargetArchive
) -> bool:
    prev_id = (
        prev.owner_id,
        prev.parent_id,
        prev.business_attempt,
        prev.manifest_digest,
        prev.revision_number,
        prev.mapping_digest,
        dict(prev.formal_map),
    )
    new_id = (
        archive.owner_id,
        archive.parent_id,
        archive.business_attempt,
        archive.manifest_digest,
        archive.revision_number,
        archive.mapping_digest,
        dict(archive.formal_map),
    )
    return prev_id == new_id


def upsert_archive(conn: sqlite3.Connection, archive: TargetArchive) -> bool:
    """Persist one whole-manifest archive; reject immutable-field conflicts."""
    prev = fetch_archive(conn, archive.target, archive.revision_id)
    merged_digests = dict(archive.group_digests)
    merged_supp = archive.supplemental_ids
    close_known = archive.close_order_known
    closed_at = archive.closed_at
    if prev is not None:
        if not _archive_identity_matches(prev, archive):
            return False
        if any(
            gid in prev.group_digests and prev.group_digests[gid] != gdig
            for gid, gdig in archive.group_digests.items()
        ):
            return False
        merged_digests = {**prev.group_digests, **archive.group_digests}
        merged_supp = tuple(
            dict.fromkeys((*prev.supplemental_ids, *archive.supplemental_ids))
        )
        close_known = prev.close_order_known and archive.close_order_known
        closed_at = closed_at if closed_at is not None else prev.closed_at
    conn.execute(
        "INSERT INTO ge_target_archives (target, revision_id, owner_id, "
        "parent_id, business_attempt, manifest_digest, revision_number, "
        "mapping_digest, formal_map_json, group_digests_json, "
        "supplemental_ids_json, close_order_known, closed_at, verified_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(target, revision_id) DO UPDATE SET "
        "group_digests_json = excluded.group_digests_json, "
        "supplemental_ids_json = excluded.supplemental_ids_json, "
        "close_order_known = excluded.close_order_known, "
        "closed_at = COALESCE(excluded.closed_at, "
        "ge_target_archives.closed_at), verified_at = MAX("
        "ge_target_archives.verified_at, excluded.verified_at)",
        (
            archive.target,
            archive.revision_id,
            archive.owner_id,
            archive.parent_id,
            archive.business_attempt,
            archive.manifest_digest,
            archive.revision_number,
            archive.mapping_digest,
            _encode_map(archive.formal_map),
            _encode_map(merged_digests),
            canonical_json_bytes(list(merged_supp)).decode("utf-8"),
            int(close_known),
            closed_at,
            archive.verified_at,
        ),
    )
    return True


def fetch_archive(
    conn: sqlite3.Connection, target: str, revision_id: str
) -> TargetArchive | None:
    """Read back one target-side whole-manifest archive."""
    if not table_exists(conn, "ge_target_archives"):
        return None
    row = conn.execute(
        "SELECT target, revision_id, owner_id, parent_id, business_attempt, "
        "manifest_digest, revision_number, mapping_digest, formal_map_json, "
        "group_digests_json, supplemental_ids_json, close_order_known, "
        "closed_at, verified_at FROM ge_target_archives "
        "WHERE target = ? AND revision_id = ?",
        (target, revision_id),
    ).fetchone()
    if row is None:
        return None
    return TargetArchive(
        target=str(row[0]),
        revision_id=str(row[1]),
        owner_id=str(row[2]),
        parent_id=str(row[3]),
        business_attempt=int(str(row[4])),
        manifest_digest=str(row[5]),
        revision_number=int(str(row[6])),
        mapping_digest=str(row[7]),
        formal_map=_decode_map(str(row[8])),
        group_digests=_decode_map(str(row[9])),
        supplemental_ids=_decode_str_tuple(str(row[10])),
        close_order_known=bool(row[11]),
        closed_at=int(str(row[12])) if row[12] is not None else None,
        verified_at=int(str(row[13])),
    )


def fetch_parent_pub_guard(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, run_id: str
) -> ParentGuardRow | None:
    """Fetch authoritative cancel/auth/delete/deadline state if present."""
    if not table_exists(conn, "ge_parent_publications"):
        return None
    sql = (
        "SELECT terminal_status, cancel_state, auth_generation, "
        "pending_late_delivery_stopped, deleted_at, parent_deadline_utc, "
        "late_delivery_window_seconds FROM ge_parent_publications "
        "WHERE owner_id = ? AND "
    )
    if run_id:
        row = conn.execute(
            sql + "(parent_id = ? OR run_id = ?) ORDER BY updated_at DESC "
            "LIMIT 1",
            (owner_id, parent_id, run_id),
        ).fetchone()
    else:
        row = conn.execute(
            sql + "parent_id = ? ORDER BY updated_at DESC LIMIT 1",
            (owner_id, parent_id),
        ).fetchone()
    if row is None:
        return None
    return ParentGuardRow(
        str(row[0]) if row[0] is not None else None,
        str(row[1]),
        int(str(row[2])),
        bool(row[3]),
        int(str(row[4])) if row[4] is not None else None,
        int(str(row[5])) if row[5] is not None else None,
        int(str(row[6])),
    )


def fetch_child_cancelled(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> bool:
    """Return True when ``ge_dispatch_controls`` marks scope cancelled."""
    if not table_exists(conn, "ge_dispatch_controls"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_dispatch_controls WHERE owner_id = ? "
        "AND parent_id = ? AND child_id IN ('*', ?) AND cancelled = 1 LIMIT 1",
        (owner_id, parent_id, child_id),
    ).fetchone()
    return row is not None


def fetch_obligation_blocked(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    run_id: str,
    dispatch_key: str,
) -> str | None:
    """Return blocking reason if an exit obligation cancels or is unknown."""
    if not table_exists(conn, "ge_exit_obligations"):
        return None
    scope: list[str] = []
    params: list[object] = [owner_id]
    for col, val in (
        ("dispatch_key", dispatch_key),
        ("run_id", run_id),
        ("parent_id", parent_id),
    ):
        if val:
            scope.append(f"{col} = ?")
            params.append(val)
    if not scope:
        return None
    row = conn.execute(
        "SELECT cancelled, state FROM ge_exit_obligations WHERE owner_id = ? "
        f"AND ({' OR '.join(scope)}) AND (cancelled = 1 OR state IN "
        "('dispatched_unknown', 'cancelling')) LIMIT 1",
        tuple(params),
    ).fetchone()
    if row is None:
        return None
    if bool(row[0]) or str(row[1]) == "cancelling":
        return "obligation_cancelled"
    return "obligation_unknown"


def fetch_group_digest(conn: sqlite3.Connection, group_id: str) -> str | None:
    """Return persisted ``ge_groups.group_digest`` when table exists."""
    if not table_exists(conn, "ge_groups"):
        return None
    row = conn.execute(
        "SELECT group_digest FROM ge_groups WHERE group_id = ?", (group_id,)
    ).fetchone()
    return str(row[0]) if row is not None else None


def fetch_authoritative_parent_bounds(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, run_id: str
) -> tuple[int | None, int | None]:
    """Return authoritative ``(deadline, cutoff)`` from ledger tables."""
    guard = fetch_parent_pub_guard(conn, owner_id, parent_id, run_id)
    if guard is not None and guard.parent_deadline_utc is not None:
        return (
            guard.parent_deadline_utc,
            guard.parent_deadline_utc + guard.late_delivery_window_seconds,
        )
    if not table_exists(conn, "ge_parents"):
        return None, None
    sql = (
        "SELECT deadline, late_delivery_window_seconds FROM ge_parents "
        "WHERE owner_id = ? AND "
    )
    row = (
        conn.execute(
            sql + "(parent_id = ? OR run_id = ?) ORDER BY accepted_at DESC "
            "LIMIT 1",
            (owner_id, parent_id, run_id),
        ).fetchone()
        if run_id
        else conn.execute(
            sql + "parent_id = ? ORDER BY accepted_at DESC LIMIT 1",
            (owner_id, parent_id),
        ).fetchone()
    )
    if row is None:
        return None, None
    deadline = int(str(row[0]))
    window = int(str(row[1]))
    return deadline, deadline + window


def _resolve_from_obligations(
    conn: sqlite3.Connection,
    owner_id: str,
    run_id: str,
    dispatch_key: str,
) -> tuple[str, str, str]:
    if not table_exists(conn, "ge_exit_obligations"):
        return "", "", ""
    if dispatch_key:
        row = conn.execute(
            "SELECT parent_id, child_id, dispatch_key "
            "FROM ge_exit_obligations WHERE owner_id = ? "
            "AND dispatch_key = ? LIMIT 1",
            (owner_id, dispatch_key),
        ).fetchone()
    elif run_id:
        row = conn.execute(
            "SELECT parent_id, child_id, dispatch_key "
            "FROM ge_exit_obligations WHERE owner_id = ? AND run_id = ? "
            "ORDER BY updated_at DESC LIMIT 1",
            (owner_id, run_id),
        ).fetchone()
    else:
        return "", "", ""
    if row is None:
        return "", "", ""
    return str(row[0]), str(row[1]), str(row[2])


def resolve_eligibility_scope(
    conn: sqlite3.Connection,
    owner_id: str,
    ids: tuple[str, str, str, str, str],
) -> tuple[str, str, str]:
    """Resolve ``(parent_id, child_id, dispatch_key)`` from ledger tables."""
    parent_id, run_id, execution_id, dispatch_key, child_id = ids
    key = run_id or execution_id
    if not parent_id and key and table_exists(conn, "ge_parent_publications"):
        row = conn.execute(
            "SELECT parent_id FROM ge_parent_publications "
            "WHERE owner_id = ? AND (run_id = ? OR execution_id = ?) "
            "ORDER BY updated_at DESC LIMIT 1",
            (owner_id, key, execution_id or key),
        ).fetchone()
        if row is not None:
            parent_id = str(row[0])
    if not parent_id and key and table_exists(conn, "ge_parents"):
        row = conn.execute(
            "SELECT parent_id FROM ge_parents "
            "WHERE owner_id = ? AND (run_id = ? OR execution_id = ?) "
            "ORDER BY accepted_at DESC LIMIT 1",
            (owner_id, key, execution_id or key),
        ).fetchone()
        if row is not None:
            parent_id = str(row[0])
    if not (parent_id and child_id and dispatch_key):
        o_parent, o_child, o_dk = _resolve_from_obligations(
            conn, owner_id, key, dispatch_key
        )
        parent_id = parent_id or o_parent
        child_id = child_id or o_child
        dispatch_key = dispatch_key or o_dk
    return parent_id, child_id, dispatch_key
