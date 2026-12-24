# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Additive SQLite schema and cycle-free queries for upstream corrections."""

from __future__ import annotations

import sqlite3
from collections import deque
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_json_bytes
from ._corrections_models import AffectedNode, InFlightVerdict
from .exit_obligations import table_exists

__all__ = [
    "CorrectionRowWrite",
    "RevocationWrite",
    "AffectedRowWrite",
    "InFlightRowWrite",
    "DecisionRowWrite",
    "ensure_corrections_schema",
    "fetch_correction_row",
    "insert_correction_row",
    "insert_revocation_row",
    "insert_affected_row",
    "insert_inflight_row",
    "fetch_decision_row",
    "insert_decision_row",
    "next_correction_auth_generation",
    "find_revocation_for_artifact",
    "has_pending_correction_propagation",
    "find_correction_block_for_group",
    "check_parent_upstream_corrections",
    "check_dispatch_upstream_correction",
]

_SCHEMA_DDL: Final[tuple[str, ...]] = (
    """
    CREATE TABLE IF NOT EXISTS ge_corrections (
        correction_id TEXT PRIMARY KEY,
        request_digest TEXT NOT NULL,
        actor_id TEXT NOT NULL,
        actor_owner_id TEXT NOT NULL,
        target_key TEXT NOT NULL,
        artifact_id TEXT NOT NULL,
        logical_version INTEGER NOT NULL CHECK (logical_version >= 0),
        file_version INTEGER NOT NULL CHECK (file_version >= 0),
        content_digest TEXT,
        kind TEXT NOT NULL,
        scope TEXT NOT NULL CHECK (scope IN ('private', 'public')),
        status TEXT NOT NULL,
        publisher_confirmed INTEGER NOT NULL
            CHECK (publisher_confirmed IN (0, 1)),
        publisher_id TEXT,
        auth_generation INTEGER NOT NULL CHECK (auth_generation >= 1),
        propagation_status TEXT NOT NULL,
        propagation_pending INTEGER NOT NULL
            CHECK (propagation_pending IN (0, 1)),
        reason TEXT NOT NULL,
        confirmed_at INTEGER NOT NULL CHECK (confirmed_at >= 0),
        recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0),
        result_json TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_correction_auth_revocations (
        target_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        scope TEXT NOT NULL CHECK (scope IN ('private', 'public')),
        auth_generation INTEGER NOT NULL CHECK (auth_generation >= 1),
        correction_id TEXT NOT NULL,
        propagation_pending INTEGER NOT NULL
            CHECK (propagation_pending IN (0, 1)),
        validity TEXT NOT NULL,
        reason TEXT NOT NULL,
        revoked_at INTEGER NOT NULL CHECK (revoked_at >= 0),
        PRIMARY KEY (target_id, owner_id, correction_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_corr_rev_owner
    ON ge_correction_auth_revocations (owner_id, target_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_correction_affected (
        correction_id TEXT NOT NULL,
        node_id TEXT NOT NULL,
        node_kind TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        direct INTEGER NOT NULL CHECK (direct IN (0, 1)),
        validity TEXT NOT NULL,
        work_id TEXT,
        subject_key TEXT,
        parent_id TEXT,
        group_id TEXT,
        artifact_id TEXT,
        PRIMARY KEY (correction_id, node_id, node_kind, owner_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ge_corr_aff_owner
    ON ge_correction_affected (owner_id, group_id, parent_id, artifact_id)
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_correction_inflight (
        correction_id TEXT NOT NULL,
        item_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        parent_id TEXT NOT NULL,
        child_id TEXT NOT NULL,
        state TEXT NOT NULL,
        disposition TEXT NOT NULL,
        starts INTEGER NOT NULL CHECK (starts >= 0),
        debits INTEGER NOT NULL CHECK (debits >= 0),
        stop_requested INTEGER NOT NULL CHECK (stop_requested IN (0, 1)),
        retry INTEGER NOT NULL CHECK (retry IN (0, 1)),
        recreate INTEGER NOT NULL CHECK (recreate IN (0, 1)),
        isolated INTEGER NOT NULL CHECK (isolated IN (0, 1)),
        paused INTEGER NOT NULL CHECK (paused IN (0, 1)),
        permit_usable INTEGER NOT NULL CHECK (permit_usable IN (0, 1)),
        validity TEXT NOT NULL,
        exit_reconcile_required INTEGER NOT NULL
            CHECK (exit_reconcile_required IN (0, 1)),
        reasons_json TEXT NOT NULL,
        recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0),
        PRIMARY KEY (correction_id, item_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ge_correction_decisions (
        correction_id TEXT NOT NULL,
        owner_id TEXT NOT NULL,
        actor_id TEXT NOT NULL,
        action TEXT NOT NULL,
        confirmed_new_evidence INTEGER NOT NULL
            CHECK (confirmed_new_evidence IN (0, 1)),
        linked_task_key TEXT,
        recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0),
        PRIMARY KEY (correction_id, owner_id, action)
    )
    """,
)


class CorrectionRowWrite(NamedTuple):
    """Persisted record written to ``ge_corrections``."""

    correction_id: str
    request_digest: str
    actor_id: str
    actor_owner_id: str
    target_key: str
    artifact_id: str
    logical_version: int
    file_version: int
    content_digest: str | None
    kind: str
    scope: str
    status: str
    publisher_confirmed: bool
    publisher_id: str | None
    auth_generation: int
    propagation_status: str
    propagation_pending: bool
    reason: str
    confirmed_at: int
    recorded_at: int
    result_json: str


class RevocationWrite(NamedTuple):
    """Persisted authorization-generation revocation row."""

    target_id: str
    owner_id: str
    scope: str
    auth_generation: int
    correction_id: str
    propagation_pending: bool
    validity: str
    reason: str
    revoked_at: int


class AffectedRowWrite(NamedTuple):
    """Persisted logical dependent row for one correction."""

    correction_id: str
    node: AffectedNode


class InFlightRowWrite(NamedTuple):
    """Persisted in-flight matrix verdict row."""

    correction_id: str
    verdict: InFlightVerdict
    recorded_at: int


class DecisionRowWrite(NamedTuple):
    """Persisted user decision following a correction."""

    correction_id: str
    owner_id: str
    actor_id: str
    action: str
    confirmed_new_evidence: bool
    linked_task_key: str | None
    recorded_at: int


def ensure_corrections_schema(conn: sqlite3.Connection) -> None:
    """Create additive ``ge_correction*`` tables and indexes when missing."""
    for ddl in _SCHEMA_DDL:
        conn.execute(ddl)


def fetch_correction_row(
    conn: sqlite3.Connection, correction_id: str
) -> tuple[str, str, str] | None:
    """Return ``(request_digest, status, result_json)`` if stored."""
    if not table_exists(conn, "ge_corrections"):
        return None
    row = conn.execute(
        "SELECT request_digest, status, result_json FROM ge_corrections "
        "WHERE correction_id = ?",
        (correction_id,),
    ).fetchone()
    if row is None:
        return None
    return str(row[0]), str(row[1]), str(row[2])


def insert_correction_row(
    conn: sqlite3.Connection, row: CorrectionRowWrite
) -> None:
    """Persist one authoritative correction row."""
    conn.execute(
        "INSERT INTO ge_corrections ("
        "correction_id, request_digest, actor_id, actor_owner_id, "
        "target_key, artifact_id, logical_version, file_version, "
        "content_digest, kind, scope, status, publisher_confirmed, "
        "publisher_id, auth_generation, propagation_status, "
        "propagation_pending, reason, confirmed_at, recorded_at, result_json"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
        "?, ?)",
        (
            row.correction_id,
            row.request_digest,
            row.actor_id,
            row.actor_owner_id,
            row.target_key,
            row.artifact_id,
            row.logical_version,
            row.file_version,
            row.content_digest,
            row.kind,
            row.scope,
            row.status,
            int(row.publisher_confirmed),
            row.publisher_id,
            row.auth_generation,
            row.propagation_status,
            int(row.propagation_pending),
            row.reason,
            row.confirmed_at,
            row.recorded_at,
            row.result_json,
        ),
    )


def insert_revocation_row(
    conn: sqlite3.Connection, row: RevocationWrite
) -> None:
    """Persist one authorization-generation revocation entry."""
    conn.execute(
        "INSERT OR REPLACE INTO ge_correction_auth_revocations ("
        "target_id, owner_id, scope, auth_generation, correction_id, "
        "propagation_pending, validity, reason, revoked_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row.target_id,
            row.owner_id,
            row.scope,
            row.auth_generation,
            row.correction_id,
            int(row.propagation_pending),
            row.validity,
            row.reason,
            row.revoked_at,
        ),
    )


def insert_affected_row(
    conn: sqlite3.Connection, row: AffectedRowWrite
) -> None:
    """Persist one affected logical node row."""
    n = row.node
    conn.execute(
        "INSERT OR IGNORE INTO ge_correction_affected ("
        "correction_id, node_id, node_kind, owner_id, direct, validity, "
        "work_id, subject_key, parent_id, group_id, artifact_id"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row.correction_id,
            n.node_id,
            n.node_kind,
            n.owner_id,
            int(n.direct),
            n.validity,
            n.work_id,
            n.subject_key,
            n.parent_id,
            n.group_id,
            n.artifact_id,
        ),
    )


def insert_inflight_row(
    conn: sqlite3.Connection, row: InFlightRowWrite
) -> None:
    """Persist one evaluated in-flight matrix verdict."""
    v = row.verdict
    reasons_json = canonical_json_bytes(list(v.reasons)).decode("utf-8")
    conn.execute(
        "INSERT OR REPLACE INTO ge_correction_inflight ("
        "correction_id, item_id, owner_id, parent_id, child_id, state, "
        "disposition, starts, debits, stop_requested, retry, recreate, "
        "isolated, paused, permit_usable, validity, exit_reconcile_required, "
        "reasons_json, recorded_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            row.correction_id,
            v.item_id,
            v.owner_id,
            v.parent_id,
            v.child_id,
            v.state,
            v.disposition,
            v.starts,
            v.debits,
            int(v.stop_requested),
            int(v.retry),
            int(v.recreate),
            int(v.isolated),
            int(v.paused),
            int(v.permit_usable),
            v.validity,
            int(v.exit_reconcile_required),
            reasons_json,
            row.recorded_at,
        ),
    )


def fetch_decision_row(
    conn: sqlite3.Connection, correction_id: str, owner_id: str, action: str
) -> tuple[bool, str | None] | None:
    """Return ``(confirmed_new_evidence, linked_task_key)`` if persisted."""
    if not table_exists(conn, "ge_correction_decisions"):
        return None
    row = conn.execute(
        "SELECT confirmed_new_evidence, linked_task_key "
        "FROM ge_correction_decisions "
        "WHERE correction_id = ? AND owner_id = ? AND action = ?",
        (correction_id, owner_id, action),
    ).fetchone()
    if row is None:
        return None
    return bool(row[0]), str(row[1]) if row[1] is not None else None


def insert_decision_row(
    conn: sqlite3.Connection, row: DecisionRowWrite
) -> None:
    """Persist one idempotent user decision following a correction."""
    conn.execute(
        "INSERT OR IGNORE INTO ge_correction_decisions ("
        "correction_id, owner_id, actor_id, action, confirmed_new_evidence, "
        "linked_task_key, recorded_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            row.correction_id,
            row.owner_id,
            row.actor_id,
            row.action,
            int(row.confirmed_new_evidence),
            row.linked_task_key,
            row.recorded_at,
        ),
    )


def next_correction_auth_generation(
    conn: sqlite3.Connection, owner_id: str, target_ids: tuple[str, ...]
) -> int:
    """Compute a strictly monotonically bumped authorization generation."""
    best = 1
    if target_ids and table_exists(conn, "ge_correction_auth_revocations"):
        placeholders = ", ".join("?" for _ in target_ids)
        row = conn.execute(
            "SELECT MAX(auth_generation) FROM ge_correction_auth_revocations "
            f"WHERE target_id IN ({placeholders}) AND owner_id IN (?, '*')",
            (*target_ids, owner_id),
        ).fetchone()
        if row is not None and row[0] is not None:
            best = max(best, int(row[0]))
    return best + 1


def _revocation_code(
    row: tuple[object, ...],
) -> tuple[str, str, str]:
    pending = bool(row[0])
    validity = str(row[1])
    correction_id = str(row[2])
    return (
        "unverified" if pending else validity,
        (
            "upstream_correction_propagation_pending"
            if pending
            else "upstream_correction_revoked"
        ),
        correction_id,
    )


def find_revocation_for_artifact(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    artifact_id: str,
    logical_version: int,
    file_version: int,
) -> tuple[str, str, str] | None:
    """Return ``(validity, reason, correction_id)`` if exact key revoked."""
    if not table_exists(conn, "ge_correction_auth_revocations"):
        return None
    exact_key = f"{artifact_id}:{logical_version}:{file_version}"
    row = conn.execute(
        "SELECT propagation_pending, validity, correction_id "
        "FROM ge_correction_auth_revocations "
        "WHERE target_id = ? AND owner_id IN (?, '*') "
        "ORDER BY propagation_pending DESC, auth_generation DESC LIMIT 1",
        (exact_key, owner_id),
    ).fetchone()
    return _revocation_code(row) if row is not None else None


def _expand_reuse_ancestors(
    conn: sqlite3.Connection, owner_id: str, seed_ids: tuple[str, ...]
) -> tuple[str, ...]:
    if not seed_ids or not table_exists(conn, "ge_reuse_deliveries"):
        return seed_ids
    seen_ids = set(seed_ids)
    seen_pairs: set[tuple[str, str]] = {(sid, owner_id) for sid in seed_ids}
    queue: deque[tuple[str, str]] = deque((sid, owner_id) for sid in seed_ids)
    while queue:
        current, cur_owner = queue.popleft()
        rows = conn.execute(
            "SELECT source_group_id, source_parent_id, source_owner_id "
            "FROM ge_reuse_deliveries "
            "WHERE new_logical_id = ? OR (parent_id = ? AND owner_id = ?)",
            (current, current, cur_owner),
        ).fetchall()
        for src_grp, src_parent, src_owner in rows:
            s_owner = str(src_owner)
            for item in (str(src_grp), str(src_parent)):
                if not item:
                    continue
                seen_ids.add(item)
                pair = (item, s_owner)
                if pair not in seen_pairs:
                    seen_pairs.add(pair)
                    queue.append(pair)
    return tuple(sorted(seen_ids))


def _check_revocations_for_targets(
    conn: sqlite3.Connection,
    owner_id: str,
    targets: tuple[str, ...],
) -> str | None:
    if not targets or not table_exists(conn, "ge_correction_auth_revocations"):
        return None
    placeholders = ", ".join("?" for _ in targets)
    row = conn.execute(
        "SELECT propagation_pending FROM ge_correction_auth_revocations "
        f"WHERE target_id IN ({placeholders}) AND owner_id IN (?, '*') "
        "ORDER BY propagation_pending DESC, auth_generation DESC LIMIT 1",
        (*targets, owner_id),
    ).fetchone()
    if row is None:
        return None
    return (
        "upstream_correction_propagation_pending"
        if bool(row[0])
        else "upstream_correction_invalidated"
    )


def _check_affected_for_targets(
    conn: sqlite3.Connection,
    owner_id: str,
    targets: tuple[str, ...],
) -> str | None:
    if not targets or not table_exists(conn, "ge_correction_affected"):
        return None
    placeholders = ", ".join("?" for _ in targets)
    row = conn.execute(
        "SELECT 1 FROM ge_correction_affected "
        "WHERE owner_id IN (?, '*') AND ("
        f"group_id IN ({placeholders}) "
        f"OR parent_id IN ({placeholders}) "
        f"OR artifact_id IN ({placeholders})) LIMIT 1",
        (owner_id, *targets, *targets, *targets),
    ).fetchone()
    return "upstream_correction_invalidated" if row is not None else None


def has_pending_correction_propagation(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    target_ids: tuple[str, ...] = (),
) -> bool:
    """Return True if a matching or owner-scoped propagation is pending."""
    if not table_exists(conn, "ge_correction_auth_revocations"):
        return False
    if target_ids:
        placeholders = ", ".join("?" for _ in target_ids)
        row = conn.execute(
            "SELECT 1 FROM ge_correction_auth_revocations "
            f"WHERE target_id IN ({placeholders}) AND owner_id IN (?, '*') "
            "AND propagation_pending = 1 LIMIT 1",
            (*target_ids, owner_id),
        ).fetchone()
        return row is not None
    row = conn.execute(
        "SELECT 1 FROM ge_correction_auth_revocations "
        "WHERE owner_id IN (?, '*') AND propagation_pending = 1 LIMIT 1",
        (owner_id,),
    ).fetchone()
    return row is not None


def _active_pin_exact_keys(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> tuple[str, ...]:
    if not table_exists(conn, "ge_reference_pins"):
        return ()
    rows = conn.execute(
        "SELECT artifact_id, logical_version, file_version "
        "FROM ge_reference_pins "
        "WHERE owner_id = ? AND parent_id = ? AND state = 'active'",
        (owner_id, parent_id),
    ).fetchall()
    return tuple(f"{r[0]}:{int(r[1])}:{int(r[2])}" for r in rows)


def find_correction_block_for_group(
    conn: sqlite3.Connection,
    *,
    owner_id: str,
    group_id: str,
    parent_id: str | None = None,
    target_ids: tuple[str, ...] = (),
) -> str | None:
    """Return correction block code for a logical group or its ancestors.

    Raw content digests are intentionally ignored so unrelated artifacts
    sharing physical storage bytes are never blocked by scientific fixes.
    """
    seeds: list[str] = [group_id, *target_ids]
    if parent_id:
        seeds.append(parent_id)
        seeds.extend(_active_pin_exact_keys(conn, owner_id, parent_id))
    expanded = _expand_reuse_ancestors(
        conn, owner_id, tuple(dict.fromkeys(seeds))
    )
    rev = _check_revocations_for_targets(conn, owner_id, expanded)
    if rev is not None:
        return rev
    return _check_affected_for_targets(conn, owner_id, expanded)


def check_parent_upstream_corrections(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> str | None:
    """Check active pins, reuse ancestors, and revocations for a parent."""
    seeds: list[str] = [parent_id]
    seeds.extend(_active_pin_exact_keys(conn, owner_id, parent_id))
    expanded = _expand_reuse_ancestors(
        conn, owner_id, tuple(dict.fromkeys(seeds))
    )
    rev = _check_revocations_for_targets(conn, owner_id, expanded)
    if rev is not None:
        return rev
    return _check_affected_for_targets(conn, owner_id, expanded)


def check_dispatch_upstream_correction(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> str | None:
    """Return pause reason if upstream correction affects this dispatch."""
    block = check_parent_upstream_corrections(conn, owner_id, parent_id)
    if block is not None:
        return "upstream_correction_paused"
    if table_exists(conn, "ge_correction_inflight"):
        row = conn.execute(
            "SELECT 1 FROM ge_correction_inflight "
            "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
            "AND paused = 1 LIMIT 1",
            (owner_id, parent_id, child_id),
        ).fetchone()
        if row is not None:
            return "upstream_correction_paused"
    return None
