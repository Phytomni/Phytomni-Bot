# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""SQLite DDL, row codecs, and dispatch suspension helpers for incidents."""

from __future__ import annotations

import json
import sqlite3
from typing import Final, Unpack

from ...contracts.canonical_json import canonical_json_bytes
from ._dispatch_sql import (
    ControlScope,
    bump_control_flag,
    cancel_dispatch_in_conn,
)
from ._incidents_models import (
    CLASS_BLOCKED_PROVEN,
    CLASS_CONFIRMED_BREACH,
    CLASS_NONE,
    CLASS_SUSPECTED_BREACH,
    HOLD_STATUS_OPEN,
    HOLD_STATUS_RELEASED_FP,
    LEDGER_ARTIFACT_THAW,
    LEDGER_FP_RELEASE,
    LEDGER_HISTORICAL_RETRY,
    LEDGER_SERVICE_REOPEN,
    MAX_PROVEN_BLOCKED_VIOLATIONS,
    ArtifactQueryOptions,
    BlockedOpRow,
    ChildViolationState,
    DispatchQueryOptions,
    ExpandedScope,
    Hold,
    HoldDraft,
    RecoveryState,
    SuspendParams,
    default_child_state,
)
from .exit_obligations import table_exists
from .records import LedgerError, Tx, deterministic_id

__all__ = [
    "encode_str_tuple",
    "ensure_incidents_schema",
    "fetch_child_state",
    "fetch_hold_row",
    "fetch_recovery_flags",
    "fetch_recovery_state",
    "insert_blocked_op",
    "is_artifact_frozen",
    "is_dispatch_blocked_by_hold",
    "is_evidence_preserved",
    "list_hold_rows",
    "load_blocked_op",
    "restore_localized_false_positive",
    "row_to_hold",
    "suspend_dispatches_for_hold",
    "update_blocked_op_sources",
    "upsert_child_state",
    "upsert_hold_row",
    "write_recovery_row",
]

_BLOCKED_OPS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_blocked_operations ("
    "dedup_key TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, child_id TEXT NOT NULL, "
    "attempt_seq INTEGER NOT NULL CHECK (attempt_seq >= 1), "
    "actual_execution_id TEXT NOT NULL, operation_id TEXT NOT NULL, "
    "target_domain TEXT NOT NULL, "
    "decision_seq INTEGER NOT NULL CHECK (decision_seq >= 0), "
    "target_ref TEXT, source_ids_json TEXT NOT NULL, "
    "proof_digest TEXT NOT NULL, "
    "violation_seq INTEGER NOT NULL CHECK (violation_seq >= 1), "
    "event_key TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "evidence_preserved INTEGER NOT NULL DEFAULT 1 "
    "CHECK (evidence_preserved IN (0, 1)), "
    "UNIQUE (owner_id, parent_id, child_id, violation_seq))"
)
_CHILD_STATE_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_child_violation_state ("
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, child_id TEXT NOT NULL, "
    "distinct_blocked_count INTEGER NOT NULL "
    "CHECK (distinct_blocked_count >= 0), "
    "stopped INTEGER NOT NULL CHECK (stopped IN (0, 1)), "
    "retry_allowed INTEGER NOT NULL CHECK (retry_allowed IN (0, 1)), "
    "success_allowed INTEGER NOT NULL CHECK (success_allowed IN (0, 1)), "
    "stopped_at INTEGER, stop_execution_id TEXT, stop_decision_seq INTEGER, "
    "stop_reason TEXT, "
    "all_proven_blocked INTEGER NOT NULL "
    "CHECK (all_proven_blocked IN (0, 1)), "
    "siblings_deliverable INTEGER NOT NULL "
    "CHECK (siblings_deliverable IN (0, 1)), "
    "classification TEXT NOT NULL, hold_id TEXT, "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= 0), "
    "PRIMARY KEY (owner_id, parent_id, child_id))"
)
_HOLDS_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_containment_holds ("
    "hold_id TEXT PRIMARY KEY, "
    "owner_id TEXT NOT NULL, parent_id TEXT NOT NULL, child_id TEXT NOT NULL, "
    "event_key TEXT NOT NULL, "
    "classification TEXT NOT NULL CHECK (classification IN ("
    "'blocked_proven', 'suspected_breach', 'confirmed_breach')), "
    "severity TEXT NOT NULL CHECK (severity IN ("
    "'tier1_blocked', 'tier2_suspected', 'tier3_confirmed')), "
    "status TEXT NOT NULL CHECK (status IN ("
    "'observed', 'open', 'released_false_positive')), "
    "stopped INTEGER NOT NULL CHECK (stopped IN (0, 1)), "
    "stop_child INTEGER NOT NULL CHECK (stop_child IN (0, 1)), "
    "stop_writers INTEGER NOT NULL CHECK (stop_writers IN (0, 1)), "
    "retry_allowed INTEGER NOT NULL CHECK (retry_allowed IN (0, 1)), "
    "success_allowed INTEGER NOT NULL CHECK (success_allowed IN (0, 1)), "
    "violation_count INTEGER NOT NULL CHECK (violation_count >= 0), "
    "stopped_at INTEGER, "
    "all_genome INTEGER NOT NULL CHECK (all_genome IN (0, 1)), "
    "scope_known INTEGER NOT NULL CHECK (scope_known IN (0, 1)), "
    "evidence_preserved INTEGER NOT NULL "
    "CHECK (evidence_preserved IN (0, 1)), "
    "quarantine_inflight INTEGER NOT NULL "
    "CHECK (quarantine_inflight IN (0, 1)), "
    "quarantine_published INTEGER NOT NULL "
    "CHECK (quarantine_published IN (0, 1)), "
    "reuse_disabled INTEGER NOT NULL CHECK (reuse_disabled IN (0, 1)), "
    "auto_retry_blocked INTEGER NOT NULL "
    "CHECK (auto_retry_blocked IN (0, 1)), "
    "scientific_correction_bypassable INTEGER NOT NULL "
    "CHECK (scientific_correction_bypassable IN (0, 1)), "
    "siblings_deliverable INTEGER NOT NULL "
    "CHECK (siblings_deliverable IN (0, 1)), "
    "affected_children_json TEXT NOT NULL, "
    "affected_parents_json TEXT NOT NULL, "
    "affected_volumes_json TEXT NOT NULL, "
    "affected_grants_json TEXT NOT NULL, "
    "affected_runtime_versions_json TEXT NOT NULL, "
    "affected_content_digests_json TEXT NOT NULL, "
    "affected_artifacts_json TEXT NOT NULL, "
    "reason_codes_json TEXT NOT NULL, "
    "proof_digest TEXT, "
    "created_at INTEGER NOT NULL CHECK (created_at >= 0), "
    "updated_at INTEGER NOT NULL CHECK (updated_at >= created_at), "
    "released_at INTEGER)"
)
_RECOVERIES_DDL: Final[str] = (
    "CREATE TABLE IF NOT EXISTS ge_incident_recoveries ("
    "recovery_id TEXT PRIMARY KEY, "
    "hold_id TEXT NOT NULL REFERENCES ge_containment_holds(hold_id), "
    "ledger_kind TEXT NOT NULL CHECK (ledger_kind IN ("
    "'false_positive_release', 'service_reopen', "
    "'historical_retry', 'artifact_thaw')), "
    "verified INTEGER NOT NULL CHECK (verified IN (0, 1)), "
    "fix_verified INTEGER NOT NULL CHECK (fix_verified IN (0, 1)), "
    "human_approved INTEGER NOT NULL CHECK (human_approved IN (0, 1)), "
    "approver_id TEXT, reverification_digest TEXT, evidence_digest TEXT, "
    "scope_note TEXT NOT NULL, "
    "recorded_at INTEGER NOT NULL CHECK (recorded_at >= 0), "
    "UNIQUE (hold_id, ledger_kind))"
)
HOLD_COLS: Final[str] = (
    "hold_id, owner_id, parent_id, child_id, event_key, classification, "
    "severity, status, stopped, stop_child, stop_writers, retry_allowed, "
    "success_allowed, violation_count, stopped_at, all_genome, scope_known, "
    "evidence_preserved, quarantine_inflight, quarantine_published, "
    "reuse_disabled, auto_retry_blocked, scientific_correction_bypassable, "
    "siblings_deliverable, affected_children_json, affected_parents_json, "
    "affected_volumes_json, affected_grants_json, "
    "affected_runtime_versions_json, affected_content_digests_json, "
    "affected_artifacts_json, reason_codes_json, proof_digest, created_at, "
    "updated_at, released_at"
)


def ensure_incidents_schema(conn: sqlite3.Connection) -> None:
    """Create all additive ``ge_*`` incident and containment tables."""
    for ddl in (
        _BLOCKED_OPS_DDL,
        _CHILD_STATE_DDL,
        _HOLDS_DDL,
        _RECOVERIES_DDL,
    ):
        conn.execute(ddl)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_holds_status "
        "ON ge_containment_holds (status, all_genome)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_holds_child "
        "ON ge_containment_holds (owner_id, parent_id, child_id)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_holds_event "
        "ON ge_containment_holds (owner_id, parent_id, child_id, event_key)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_ge_blocked_child "
        "ON ge_blocked_operations (owner_id, parent_id, child_id)"
    )


def encode_str_tuple(values: tuple[str, ...]) -> str:
    """Serialize a deduplicated sorted tuple of strings to canonical JSON."""
    return canonical_json_bytes(sorted(set(values))).decode("utf-8")


def decode_str_tuple(raw: str) -> tuple[str, ...]:
    """Parse a JSON string array column or fail closed."""
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or not all(
        isinstance(item, str) for item in parsed
    ):
        raise LedgerError("corrupt_incident_row", "expected string array")
    return tuple(parsed)


def fetch_child_state(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> ChildViolationState:
    """Load persisted child violation state or return a clean default."""
    if not table_exists(conn, "ge_child_violation_state"):
        return default_child_state(owner_id, parent_id, child_id)
    row = conn.execute(
        "SELECT distinct_blocked_count, stopped, retry_allowed, "
        "success_allowed, stopped_at, stop_execution_id, stop_decision_seq, "
        "stop_reason, all_proven_blocked, siblings_deliverable, "
        "classification, hold_id, updated_at "
        "FROM ge_child_violation_state "
        "WHERE owner_id = ? AND parent_id = ? AND child_id = ?",
        (owner_id, parent_id, child_id),
    ).fetchone()
    if row is None:
        return default_child_state(owner_id, parent_id, child_id)
    return ChildViolationState(
        owner_id,
        parent_id,
        child_id,
        int(row[0]),
        bool(row[1]),
        bool(row[2]),
        bool(row[3]),
        int(row[4]) if row[4] is not None else None,
        str(row[5]) if row[5] is not None else None,
        int(row[6]) if row[6] is not None else None,
        str(row[7]) if row[7] is not None else None,
        bool(row[8]),
        bool(row[9]),
        str(row[10]),
        str(row[11]) if row[11] is not None else None,
        int(row[12]),
    )


def upsert_child_state(
    conn: sqlite3.Connection, state: ChildViolationState
) -> None:
    """Insert or update one child's violation and stop-cutoff record."""
    conn.execute(
        "INSERT INTO ge_child_violation_state ("
        "owner_id, parent_id, child_id, distinct_blocked_count, stopped, "
        "retry_allowed, success_allowed, stopped_at, stop_execution_id, "
        "stop_decision_seq, stop_reason, all_proven_blocked, "
        "siblings_deliverable, classification, hold_id, updated_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(owner_id, parent_id, child_id) DO UPDATE SET "
        "distinct_blocked_count = excluded.distinct_blocked_count, "
        "stopped = excluded.stopped, retry_allowed = excluded.retry_allowed, "
        "success_allowed = excluded.success_allowed, "
        "stopped_at = excluded.stopped_at, "
        "stop_execution_id = excluded.stop_execution_id, "
        "stop_decision_seq = excluded.stop_decision_seq, "
        "stop_reason = excluded.stop_reason, "
        "all_proven_blocked = excluded.all_proven_blocked, "
        "siblings_deliverable = excluded.siblings_deliverable, "
        "classification = excluded.classification, "
        "hold_id = excluded.hold_id, "
        "updated_at = MAX(updated_at, excluded.updated_at)",
        (
            state.owner_id,
            state.parent_id,
            state.child_id,
            state.distinct_blocked_count,
            int(state.stopped),
            int(state.retry),
            int(state.success_allowed),
            state.stopped_at,
            state.stop_execution_id,
            state.stop_decision_seq,
            state.stop_reason,
            int(state.all_violations_proven_blocked),
            int(state.independent_siblings_deliverable),
            state.classification,
            state.hold_id,
            state.updated_at,
        ),
    )


def load_blocked_op(
    conn: sqlite3.Connection, dedup_key: str
) -> BlockedOpRow | None:
    """Fetch one previously recorded Tier 1 blocked operation by key."""
    row = conn.execute(
        "SELECT dedup_key, owner_id, parent_id, child_id, attempt_seq, "
        "target_ref, source_ids_json, violation_seq "
        "FROM ge_blocked_operations WHERE dedup_key = ?",
        (dedup_key,),
    ).fetchone()
    if row is None:
        return None
    return BlockedOpRow(
        str(row[0]),
        str(row[1]),
        str(row[2]),
        str(row[3]),
        int(row[4]),
        str(row[5]) if row[5] is not None else None,
        decode_str_tuple(str(row[6])),
        int(row[7]),
    )


def insert_blocked_op(
    conn: sqlite3.Connection, params: tuple[object, ...]
) -> None:
    """Insert one unique proven-blocked operation row."""
    conn.execute(
        "INSERT INTO ge_blocked_operations ("
        "dedup_key, owner_id, parent_id, child_id, attempt_seq, "
        "actual_execution_id, operation_id, target_domain, decision_seq, "
        "target_ref, source_ids_json, proof_digest, violation_seq, "
        "event_key, recorded_at, evidence_preserved"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)",
        params,
    )


def update_blocked_op_sources(
    conn: sqlite3.Connection, dedup_key: str, source_ids: tuple[str, ...]
) -> None:
    """Append newly observed trusted source identifiers for one op."""
    conn.execute(
        "UPDATE ge_blocked_operations SET source_ids_json = ? "
        "WHERE dedup_key = ?",
        (encode_str_tuple(source_ids), dedup_key),
    )


def fetch_recovery_flags(
    conn: sqlite3.Connection, hold_id: str
) -> tuple[bool, bool, bool, bool]:
    """Return ``(reopened, retry_auth, thawed, fp_released)`` for one hold."""
    if not table_exists(conn, "ge_incident_recoveries"):
        return False, False, False, False
    rows = conn.execute(
        "SELECT ledger_kind FROM ge_incident_recoveries "
        "WHERE hold_id = ? AND verified = 1",
        (hold_id,),
    ).fetchall()
    kinds = {str(row[0]) for row in rows}
    return (
        LEDGER_SERVICE_REOPEN in kinds,
        LEDGER_HISTORICAL_RETRY in kinds,
        LEDGER_ARTIFACT_THAW in kinds,
        LEDGER_FP_RELEASE in kinds,
    )


def fetch_hold_row(
    conn: sqlite3.Connection, hold_id: str
) -> tuple[object, ...] | None:
    """Fetch one raw ``ge_containment_holds`` row by ``hold_id``."""
    if not table_exists(conn, "ge_containment_holds"):
        return None
    return conn.execute(
        f"SELECT {HOLD_COLS} FROM ge_containment_holds WHERE hold_id = ?",
        (hold_id,),
    ).fetchone()


def list_hold_rows(conn: sqlite3.Connection) -> list[tuple[object, ...]]:
    """Fetch all persisted containment hold rows ordered by creation."""
    if not table_exists(conn, "ge_containment_holds"):
        return []
    return conn.execute(
        f"SELECT {HOLD_COLS} FROM ge_containment_holds "
        "ORDER BY created_at, hold_id"
    ).fetchall()


def row_to_hold(
    conn: sqlite3.Connection,
    row: tuple[object, ...],
    *,
    counted: bool = False,
    duplicate: bool = False,
    violation_count_override: int | None = None,
) -> Hold:
    """Hydrate one ``ge_containment_holds`` row with recovery ledger flags."""
    hold_id = str(row[0])
    reopened, retry_auth, thawed, _fp = fetch_recovery_flags(conn, hold_id)
    count = (
        violation_count_override
        if violation_count_override is not None
        else int(str(row[13]))
    )
    return Hold(
        hold_id,
        str(row[1]),
        str(row[2]),
        str(row[3]),
        str(row[5]),
        str(row[6]),
        str(row[7]),
        bool(row[8]),
        bool(row[9]),
        bool(row[10]),
        bool(row[11]),
        bool(row[12]),
        counted,
        duplicate,
        count,
        int(str(row[14])) if row[14] is not None else None,
        bool(row[15]),
        bool(row[16]),
        bool(row[17]),
        bool(row[18]),
        bool(row[19]),
        bool(row[20]),
        bool(row[21]),
        bool(row[22]),
        bool(row[23]),
        decode_str_tuple(str(row[24])),
        decode_str_tuple(str(row[25])),
        decode_str_tuple(str(row[26])),
        decode_str_tuple(str(row[27])),
        decode_str_tuple(str(row[28])),
        decode_str_tuple(str(row[29])),
        decode_str_tuple(str(row[30])),
        decode_str_tuple(str(row[31])),
        reopened,
        retry_auth,
        thawed,
        int(str(row[33])),
        int(str(row[34])),
    )


def upsert_hold_row(conn: sqlite3.Connection, draft: HoldDraft) -> None:
    """Persist one containment hold idempotently by ``hold_id``."""
    scope = draft.scope
    placeholders = ", ".join("?" for _ in range(35))
    conn.execute(
        f"INSERT OR IGNORE INTO ge_containment_holds ({HOLD_COLS}) "
        f"VALUES ({placeholders}, NULL)",
        (
            draft.hold_id,
            draft.owner_id,
            draft.parent_id,
            draft.child_id,
            draft.event_key,
            draft.classification,
            draft.severity,
            draft.status,
            int(draft.stopped),
            int(draft.stop_child),
            int(draft.stop_writers),
            int(draft.retry),
            int(draft.success_allowed),
            draft.violation_count,
            draft.stopped_at,
            int(scope.all_genome),
            int(scope.scope_known),
            int(draft.evidence_preserved),
            int(draft.quarantine_inflight),
            int(draft.quarantine_published),
            int(draft.reuse_disabled),
            int(draft.auto_retry_blocked),
            int(draft.scientific_correction_bypassable),
            int(draft.siblings_deliverable),
            encode_str_tuple(scope.children),
            encode_str_tuple(scope.parents),
            encode_str_tuple(scope.volumes),
            encode_str_tuple(scope.grants),
            encode_str_tuple(scope.runtime_versions),
            encode_str_tuple(scope.content_digests),
            encode_str_tuple(scope.artifacts),
            encode_str_tuple(draft.reason_codes),
            draft.proof_digest,
            draft.recorded_at,
            draft.recorded_at,
        ),
    )


def fetch_recovery_state(
    conn: sqlite3.Connection, hold_id: str
) -> RecoveryState | None:
    """Build a :class:`RecoveryState` across independent recovery ledgers."""
    row = fetch_hold_row(conn, hold_id)
    if row is None:
        return None
    reopened, retry_auth, thawed, fp_released = fetch_recovery_flags(
        conn, hold_id
    )
    return RecoveryState(
        str(row[0]),
        str(row[5]),
        str(row[7]),
        reopened,
        retry_auth,
        thawed,
        fp_released,
    )


def write_recovery_row(
    conn: sqlite3.Connection,
    hold_id: str,
    ledger_kind: str,
    flags: tuple[bool, bool, bool],
    meta: tuple[str | None, str | None, str | None, str, int],
) -> None:
    """Persist one verified recovery ledger entry with conflict detection."""
    verified, fix_verified, human_approved = flags
    approver_id, reverif_digest, evidence_digest, note, now = meta
    existing = conn.execute(
        "SELECT approver_id, reverification_digest, evidence_digest "
        "FROM ge_incident_recoveries WHERE hold_id = ? AND ledger_kind = ?",
        (hold_id, ledger_kind),
    ).fetchone()
    if existing is not None:
        if (existing[0], existing[1], existing[2]) != (
            approver_id,
            reverif_digest,
            evidence_digest,
        ):
            raise LedgerError(
                "recovery_conflict",
                f"{ledger_kind} already recorded with different evidence",
            )
        return
    rec_id = deterministic_id(
        "ger", {"hold_id": hold_id, "ledger_kind": ledger_kind}
    )
    conn.execute(
        "INSERT INTO ge_incident_recoveries ("
        "recovery_id, hold_id, ledger_kind, verified, fix_verified, "
        "human_approved, approver_id, reverification_digest, evidence_digest, "
        "scope_note, recorded_at"
        ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            rec_id,
            hold_id,
            ledger_kind,
            int(verified),
            int(fix_verified),
            int(human_approved),
            approver_id,
            reverif_digest,
            evidence_digest,
            note,
            now,
        ),
    )


def _collect_dispatch_targets(
    conn: sqlite3.Connection, scope: ExpandedScope, seed: tuple[str, str, str]
) -> set[tuple[str, str, str]]:
    owner_id, parent_id, child_id = seed
    targets: set[tuple[str, str, str]] = {(owner_id, parent_id, child_id)}
    for table_name in ("ge_dispatches", "ge_exit_obligations"):
        if not table_exists(conn, table_name):
            continue
        if scope.all_genome:
            rows = conn.execute(
                f"SELECT DISTINCT owner_id, parent_id, child_id "
                f"FROM {table_name} "
                "WHERE state NOT IN ('exited_clean', 'released_unstarted')"
            ).fetchall()
            targets.update((str(r[0]), str(r[1]), str(r[2])) for r in rows)
        else:
            for col, values in (
                ("child_id", scope.children),
                ("parent_id", scope.parents),
            ):
                for val in values:
                    rows = conn.execute(
                        f"SELECT DISTINCT owner_id, parent_id, child_id "
                        f"FROM {table_name} WHERE owner_id = ? "
                        f"AND {col} = ? AND state "
                        "NOT IN ('exited_clean', 'released_unstarted')",
                        (owner_id, val),
                    ).fetchall()
                    targets.update(
                        (str(r[0]), str(r[1]), str(r[2])) for r in rows
                    )
    return targets


def suspend_dispatches_for_hold(
    conn: sqlite3.Connection, params: SuspendParams
) -> None:
    """Pause (reversible) or cancel matching dispatches without leaks."""
    targets = _collect_dispatch_targets(
        conn,
        params.scope,
        (params.owner_id, params.parent_id, params.child_id),
    )
    for t_owner, t_parent, t_child in sorted(targets):
        if params.permanent_cancel:
            cancel_dispatch_in_conn(
                conn,
                owner_id=t_owner,
                parent_id=t_parent,
                child_id=t_child,
                now=params.now,
                reason=params.reason,
            )
        elif table_exists(conn, "ge_dispatch_controls"):
            bump_control_flag(
                conn,
                ControlScope(t_owner, t_parent, t_child),
                is_cancel=False,
                now=params.now,
            )


def _has_correction_pause(
    conn: sqlite3.Connection, owner_id: str, parent_id: str, child_id: str
) -> bool:
    if not table_exists(conn, "ge_events"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_events WHERE owner_id = ? "
        "AND scope_id IN (?, ?) AND event_type = 'dispatch_paused_correction' "
        "LIMIT 1",
        (owner_id, f"child:{parent_id}:{child_id}", f"child:{parent_id}:*"),
    ).fetchone()
    return row is not None


def _child_covered_by_open_hold(
    conn: sqlite3.Connection,
    owner_id: str,
    parent_id: str,
    child_id: str,
    excluded_id: str,
) -> bool:
    for row in list_hold_rows(conn):
        if str(row[0]) == excluded_id or str(row[7]) != HOLD_STATUS_OPEN:
            continue
        hold = row_to_hold(conn, row)
        if hold.all_genome or (
            hold.owner_id == owner_id
            and (
                child_id in hold.affected_children
                or parent_id in hold.affected_parents
            )
        ):
            return True
    return False


def restore_localized_false_positive(
    conn: sqlite3.Connection, hold_id: str
) -> None:
    """Restore child state and control pause flags after FP release."""
    row = fetch_hold_row(conn, hold_id)
    if row is None:
        return
    owner_id = str(row[1])
    children = decode_str_tuple(str(row[24]))
    for c_id in children:
        state_rows = conn.execute(
            "SELECT parent_id, distinct_blocked_count, hold_id "
            "FROM ge_child_violation_state "
            "WHERE owner_id = ? AND child_id = ?",
            (owner_id, c_id),
        ).fetchall()
        for parent_raw, count_raw, state_hold in state_rows:
            c_parent, count = str(parent_raw), int(count_raw)
            if _child_covered_by_open_hold(
                conn, owner_id, c_parent, c_id, hold_id
            ):
                continue
            if str(state_hold or "") == hold_id:
                hit_t1 = count >= MAX_PROVEN_BLOCKED_VIOLATIONS
                base = default_child_state(owner_id, c_parent, c_id)
                upsert_child_state(
                    conn,
                    base._replace(
                        distinct_blocked_count=count,
                        stopped=hit_t1,
                        retry=not hit_t1,
                        success_allowed=not hit_t1,
                        stop_reason=(
                            "third_proven_blocked_violation"
                            if hit_t1
                            else None
                        ),
                        classification=(
                            CLASS_BLOCKED_PROVEN if count > 0 else CLASS_NONE
                        ),
                    ),
                )
            if table_exists(
                conn, "ge_dispatch_controls"
            ) and not _has_correction_pause(conn, owner_id, c_parent, c_id):
                conn.execute(
                    "UPDATE ge_dispatch_controls SET "
                    "upstream_correction_paused = 0 "
                    "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
                    "AND cancelled = 0",
                    (owner_id, c_parent, c_id),
                )


def _hold_matches_dispatch(hold: Hold, opts: DispatchQueryOptions) -> bool:
    if hold.all_genome:
        return True
    owner_id = opts.get("owner_id")
    parent_id = opts.get("parent_id")
    child_id = opts.get("child_id")
    owner_ok = owner_id is None or owner_id == hold.owner_id
    if hold.classification == CLASS_BLOCKED_PROVEN:
        return (
            hold.stopped
            and owner_ok
            and (parent_id is None or parent_id == hold.parent_id)
            and (child_id is not None and child_id == hold.child_id)
        )
    vols = opts.get("volume_ids", ())
    grants = opts.get("grant_ids", ())
    runtimes = opts.get("runtime_versions", ())
    return bool(
        (
            owner_ok
            and (
                (child_id is not None and child_id in hold.affected_children)
                or (
                    parent_id is not None
                    and parent_id in hold.affected_parents
                )
            )
        )
        or set(vols).intersection(hold.affected_volumes)
        or set(grants).intersection(hold.affected_grants)
        or set(runtimes).intersection(hold.affected_runtime_versions)
    )


def is_dispatch_blocked_by_hold(
    tx: Tx, **options: Unpack[DispatchQueryOptions]
) -> bool:
    """Return True if any active hold blocks this dispatch or retry."""
    conn = tx.conn
    is_hist_retry = options.get("is_historical_retry", False)
    child_id = options.get("child_id")
    owner_id = options.get("owner_id")
    for row in list_hold_rows(conn):
        hold = row_to_hold(conn, row)
        if hold.status != HOLD_STATUS_OPEN:
            continue
        if not _hold_matches_dispatch(hold, options):
            continue
        if hold.classification == CLASS_BLOCKED_PROVEN:
            return True
        is_affected_child = (
            child_id is not None
            and child_id in hold.affected_children
            and (owner_id is None or owner_id == hold.owner_id)
        )
        if is_hist_retry or is_affected_child:
            if not hold.historical_retry_authorized:
                return True
        elif not hold.service_reopened:
            return True
    return False


def _matches_artifact(
    hold: Hold, opts: ArtifactQueryOptions, reopened: bool
) -> bool:
    art_id = opts.get("artifact_id")
    digest = opts.get("content_digest")
    child_id = opts.get("child_id")
    owner_id = opts.get("owner_id")
    is_hist = opts.get("is_historical", True)
    owner_ok = owner_id is None or owner_id == hold.owner_id
    return any(
        (
            hold.all_genome and (is_hist or not reopened),
            art_id is not None and art_id in hold.affected_artifacts,
            digest is not None and digest in hold.affected_content_digests,
            owner_ok
            and child_id is not None
            and child_id in hold.affected_children,
        )
    )


def is_artifact_frozen(
    tx: Tx, **options: Unpack[ArtifactQueryOptions]
) -> bool:
    """Return True if any unthawed Tier 2/3 hold freezes this artifact."""
    conn = tx.conn
    for row in list_hold_rows(conn):
        hold = row_to_hold(conn, row)
        if hold.status != HOLD_STATUS_OPEN or hold.classification not in {
            CLASS_SUSPECTED_BREACH,
            CLASS_CONFIRMED_BREACH,
        }:
            continue
        if hold.artifacts_thawed:
            continue
        if _matches_artifact(hold, options, hold.service_reopened):
            return True
    return False


def _matches_preservation(
    hold: Hold,
    child_id: str | None,
    artifact_id: str | None,
    hold_id: str | None,
    owner_id: str | None,
) -> bool:
    owner_ok = owner_id is None or owner_id == hold.owner_id
    return any(
        (
            hold_id is not None and hold.hold_id == hold_id,
            owner_ok and child_id is not None and hold.child_id == child_id,
            owner_ok
            and child_id is not None
            and child_id in hold.affected_children,
            artifact_id is not None and artifact_id in hold.affected_artifacts,
        )
    )


def is_evidence_preserved(
    tx: Tx,
    *,
    child_id: str | None = None,
    artifact_id: str | None = None,
    hold_id: str | None = None,
    owner_id: str | None = None,
) -> bool:
    """Return True while an active preservation exception overrides cleanup."""
    conn = tx.conn
    for row in list_hold_rows(conn):
        hold = row_to_hold(conn, row)
        if (
            not hold.evidence_preserved
            or hold.status == HOLD_STATUS_RELEASED_FP
        ):
            continue
        if _matches_preservation(
            hold, child_id, artifact_id, hold_id, owner_id
        ):
            return True
    return False
