# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""All-lock verification probes for exact-version retention cleanup."""

from __future__ import annotations

import sqlite3
from typing import Final, NamedTuple

from ._capacity_sql import count_parent_copy_writers
from ._corrections_sql import has_pending_correction_propagation
from ._incidents_models import (
    CLASS_CONFIRMED_BREACH,
    CLASS_SUSPECTED_BREACH,
    HOLD_STATUS_OPEN,
    HOLD_STATUS_RELEASED_FP,
)
from ._incidents_sql import (
    is_artifact_frozen,
    list_hold_rows,
    row_to_hold,
)
from ._late_delivery_models import UNRESOLVED_GRANT_STATUSES
from ._references_sql import (
    count_active_pins_for_artifact,
    count_active_pins_for_physical,
    fetch_artifact_row,
    list_artifacts_for_physical,
)
from ._retention_models import FileVersion
from ._retention_sql import fetch_preservation_release_ids
from .exit_obligations import table_exists
from .records import Tx

__all__ = [
    "collect_blocking_reasons",
    "has_active_continuation_hold",
    "late_delivery_window_cutoff",
]

_TERMINAL_STATES: Final[tuple[str, str]] = (
    "exited_clean",
    "released_unstarted",
)


def _has_unresolved_rows(
    conn: sqlite3.Connection,
    table_name: str,
    version: FileVersion,
    *,
    require_unlocked: bool,
) -> bool:
    if not table_exists(conn, table_name):
        return False
    state_clause = (
        "(workspace_unlocked = 0 OR state NOT IN (?, ?))"
        if require_unlocked
        else "state NOT IN (?, ?)"
    )
    if version.dispatch_key is not None:
        row = conn.execute(
            f"SELECT 1 FROM {table_name} WHERE dispatch_key = ? "
            f"AND {state_clause} LIMIT 1",
            (version.dispatch_key, *_TERMINAL_STATES),
        ).fetchone()
        if row is not None:
            return True
    if version.parent_id is not None and version.child_id is not None:
        row = conn.execute(
            f"SELECT 1 FROM {table_name} WHERE owner_id = ? "
            f"AND parent_id = ? AND child_id = ? AND {state_clause} LIMIT 1",
            (
                version.owner_id,
                version.parent_id,
                version.child_id,
                *_TERMINAL_STATES,
            ),
        ).fetchone()
        if row is not None:
            return True
    elif version.parent_id is not None:
        row = conn.execute(
            f"SELECT 1 FROM {table_name} WHERE owner_id = ? "
            f"AND parent_id = ? AND {state_clause} LIMIT 1",
            (version.owner_id, version.parent_id, *_TERMINAL_STATES),
        ).fetchone()
        if row is not None:
            return True
    return False


def _has_active_copy_slot(
    conn: sqlite3.Connection, owner_id: str, parent_id: str
) -> bool:
    if not table_exists(conn, "ge_capacity_copy_slots"):
        return False
    row = conn.execute(
        "SELECT 1 FROM ge_capacity_copy_slots "
        "WHERE owner_id = ? AND parent_id = ? AND state = 'active' LIMIT 1",
        (owner_id, parent_id),
    ).fetchone()
    return row is not None


def _collect_writer_blockers(
    conn: sqlite3.Connection,
    version: FileVersion,
    *,
    unknown_writer: bool,
) -> list[str]:
    reasons: list[str] = []
    if unknown_writer:
        reasons.append("unknown_writer")
    if _has_unresolved_rows(
        conn, "ge_exit_obligations", version, require_unlocked=True
    ):
        reasons.append("unresolved_exit_obligation")
    if _has_unresolved_rows(
        conn, "ge_dispatches", version, require_unlocked=False
    ):
        reasons.append("unresolved_dispatch_writer")
    if version.parent_id is not None and (
        count_parent_copy_writers(conn, version.owner_id, version.parent_id)
        > 0
        or _has_active_copy_slot(conn, version.owner_id, version.parent_id)
    ):
        reasons.append("active_copy_writer")
    return reasons


def _collect_physical_ids(
    conn: sqlite3.Connection, version: FileVersion
) -> tuple[str, ...]:
    ids: list[str] = []
    if version.physical_object_id is not None:
        ids.append(version.physical_object_id)
    if (
        version.artifact_id is not None
        and version.logical_version is not None
        and version.file_version is not None
    ):
        art = fetch_artifact_row(
            conn,
            version.artifact_id,
            version.logical_version,
            version.file_version,
        )
        if art is not None and art.physical_object_id not in ids:
            ids.append(art.physical_object_id)
    return tuple(ids)


class _VersionMatchKeys(NamedTuple):
    artifact_ids: frozenset[str]
    digests: frozenset[str]
    physical_ids: tuple[str, ...]


def _hold_matches_version(
    hold_owner: str,
    hold_data: tuple[
        bool,
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
        tuple[str, ...],
    ],
    version: FileVersion,
    keys: _VersionMatchKeys,
) -> bool:
    all_genome, children, parents, volumes, hold_digs, hold_arts = hold_data
    if all_genome:
        return True
    owner_ok = hold_owner == version.owner_id
    return any(
        (
            owner_ok
            and version.child_id is not None
            and version.child_id in children,
            owner_ok
            and version.parent_id is not None
            and version.parent_id in parents,
            bool(keys.artifact_ids.intersection(hold_arts)),
            bool(keys.digests.intersection(hold_digs)),
            any(
                pid in volumes or pid in hold_arts for pid in keys.physical_ids
            ),
        )
    )


def _collect_hold_blockers(
    tx: Tx,
    version: FileVersion,
    keys: _VersionMatchKeys,
    *,
    preserved: bool,
) -> list[str]:
    reasons: list[str] = []
    if preserved:
        reasons.append("evidence_preservation_hold")
    if not table_exists(tx.conn, "ge_containment_holds"):
        return reasons
    approved_ids = fetch_preservation_release_ids(tx.conn)
    for raw_row in list_hold_rows(tx.conn):
        hold = row_to_hold(tx.conn, raw_row)
        if hold.status == HOLD_STATUS_RELEASED_FP:
            continue
        hold_data = (
            hold.all_genome,
            hold.affected_children,
            hold.affected_parents,
            hold.affected_volumes,
            hold.affected_content_digests,
            hold.affected_artifacts,
        )
        if not _hold_matches_version(hold.owner_id, hold_data, version, keys):
            continue
        if (
            hold.evidence_preserved
            and (hold.hold_id, hold.owner_id) not in approved_ids
        ):
            reasons.append("evidence_preservation_hold")
        if (
            hold.status == HOLD_STATUS_OPEN
            and hold.classification
            in {CLASS_SUSPECTED_BREACH, CLASS_CONFIRMED_BREACH}
            and not hold.artifacts_thawed
        ):
            reasons.append("artifact_frozen_by_hold")
    for art_id in sorted(keys.artifact_ids):
        for dig in sorted(keys.digests):
            if is_artifact_frozen(
                tx,
                artifact_id=art_id,
                content_digest=dig,
                child_id=version.child_id,
                owner_id=version.owner_id,
                is_historical=True,
            ):
                reasons.append("artifact_frozen_by_hold")
                return reasons
    return reasons


def _collect_reference_blockers(
    conn: sqlite3.Connection,
    version: FileVersion,
    physical_ids: tuple[str, ...],
) -> tuple[list[str], set[str], set[str]]:
    reasons: list[str] = []
    artifact_ids: set[str] = (
        {version.artifact_id} if version.artifact_id is not None else set()
    )
    digests: set[str] = {version.content_digest}
    self_key = (
        (version.artifact_id, version.logical_version, version.file_version)
        if version.artifact_id is not None
        and version.logical_version is not None
        and version.file_version is not None
        else None
    )
    if self_key is not None:
        if (
            count_active_pins_for_artifact(
                conn, self_key[0], self_key[1], self_key[2]
            )
            > 0
        ):
            reasons.append("active_reference_pins")
        own_art = fetch_artifact_row(
            conn, self_key[0], self_key[1], self_key[2]
        )
        if own_art is not None:
            digests.add(own_art.content_digest)
            if own_art.contaminated:
                reasons.append("artifact_contaminated_evidence_hold")
    for phys_id in physical_ids:
        if count_active_pins_for_physical(conn, phys_id) > 0:
            reasons.append("active_reference_pins")
        for art in list_artifacts_for_physical(conn, phys_id):
            artifact_ids.add(art.artifact_id)
            digests.add(art.content_digest)
            art_key = (art.artifact_id, art.logical_version, art.file_version)
            if (
                art_key != self_key
                and art.available
                and art.deleted_at is None
            ):
                reasons.append("shared_physical_active_artifact")
            if art.contaminated:
                reasons.append("artifact_contaminated_evidence_hold")
    return reasons, artifact_ids, digests


def late_delivery_window_cutoff(
    conn: sqlite3.Connection, version: FileVersion, now: int
) -> int | None:
    """Return active late-delivery cutoff if the protection window is open."""
    if (
        version.parent_id is None
        or version.data_class != "late_delivery_material"
        or not table_exists(conn, "ge_late_delivery_budgets")
    ):
        return None
    row = conn.execute(
        "SELECT MAX(cutoff_utc) FROM ge_late_delivery_budgets "
        "WHERE owner_id = ? AND parent_id = ? AND cutoff_utc > ?",
        (version.owner_id, version.parent_id, now),
    ).fetchone()
    return int(str(row[0])) if row is not None and row[0] is not None else None


def _collect_late_delivery_blockers(
    conn: sqlite3.Connection, version: FileVersion, now: int
) -> list[str]:
    if version.parent_id is None:
        return []
    reasons: list[str] = []
    if table_exists(conn, "ge_late_delivery_grants"):
        statuses = tuple(sorted(UNRESOLVED_GRANT_STATUSES))
        placeholders = ", ".join("?" for _ in statuses)
        if version.child_id is not None:
            row = conn.execute(
                "SELECT 1 FROM ge_late_delivery_grants "
                "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
                f"AND status IN ({placeholders}) LIMIT 1",
                (
                    version.owner_id,
                    version.parent_id,
                    version.child_id,
                    *statuses,
                ),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT 1 FROM ge_late_delivery_grants "
                "WHERE owner_id = ? AND parent_id = ? "
                f"AND status IN ({placeholders}) LIMIT 1",
                (version.owner_id, version.parent_id, *statuses),
            ).fetchone()
        if row is not None:
            reasons.append("late_delivery_in_flight")
    if late_delivery_window_cutoff(conn, version, now) is not None:
        reasons.append("late_delivery_window_open")
    return reasons


def has_active_continuation_hold(
    conn: sqlite3.Connection,
    version: FileVersion,
    physical_ids: tuple[str, ...],
    now: int,
) -> bool:
    """Return True while an unexpired 7-day continuation hold exists."""
    if not table_exists(conn, "ge_continuation_materials") or not table_exists(
        conn, "ge_pending_continuations"
    ):
        return False
    if (
        version.artifact_id is not None
        and version.logical_version is not None
        and version.file_version is not None
    ):
        row = conn.execute(
            "SELECT 1 FROM ge_continuation_materials m "
            "JOIN ge_pending_continuations p ON p.pending_id = m.pending_id "
            "WHERE p.status = 'pending' AND m.released_at IS NULL "
            "AND m.protection_expires_at > ? AND m.artifact_id = ? "
            "AND m.logical_version = ? AND m.file_version = ? LIMIT 1",
            (
                now,
                version.artifact_id,
                version.logical_version,
                version.file_version,
            ),
        ).fetchone()
        if row is not None:
            return True
    for phys_id in physical_ids:
        row = conn.execute(
            "SELECT 1 FROM ge_continuation_materials m "
            "JOIN ge_pending_continuations p ON p.pending_id = m.pending_id "
            "WHERE p.status = 'pending' AND m.released_at IS NULL "
            "AND m.protection_expires_at > ? AND m.physical_object_id = ? "
            "LIMIT 1",
            (now, phys_id),
        ).fetchone()
        if row is not None:
            return True
    return False


def _collect_correction_blockers(
    conn: sqlite3.Connection,
    version: FileVersion,
    artifact_ids: frozenset[str],
) -> list[str]:
    reasons: list[str] = []
    targets: list[str] = sorted(artifact_ids)
    if (
        version.artifact_id is not None
        and version.logical_version is not None
        and version.file_version is not None
    ):
        targets.append(
            f"{version.artifact_id}:{version.logical_version}:"
            f"{version.file_version}"
        )
    if version.parent_id is not None:
        targets.append(version.parent_id)
    if targets and has_pending_correction_propagation(
        conn,
        owner_id=version.owner_id,
        target_ids=tuple(dict.fromkeys(targets)),
    ):
        reasons.append("correction_propagation_pending")
    if version.parent_id is not None and table_exists(
        conn, "ge_correction_inflight"
    ):
        if version.child_id is not None:
            row = conn.execute(
                "SELECT 1 FROM ge_correction_inflight "
                "WHERE owner_id = ? AND parent_id = ? AND child_id = ? "
                "AND (exit_reconcile_required = 1 "
                "OR state IN ('sent_unconfirmed', 'raced')) LIMIT 1",
                (version.owner_id, version.parent_id, version.child_id),
            ).fetchone()
        else:
            row = conn.execute(
                "SELECT 1 FROM ge_correction_inflight "
                "WHERE owner_id = ? AND parent_id = ? "
                "AND (exit_reconcile_required = 1 "
                "OR state IN ('sent_unconfirmed', 'raced')) LIMIT 1",
                (version.owner_id, version.parent_id),
            ).fetchone()
        if row is not None:
            reasons.append("correction_inflight_unresolved")
    return reasons


def collect_blocking_reasons(
    tx: Tx,
    version: FileVersion,
    now: int,
    *,
    unknown_writer: bool = False,
    preserved: bool = False,
) -> tuple[tuple[str, ...], bool]:
    """Check all upstream locks and return ``(reasons, has_continuation)``."""
    conn = tx.conn
    physical_ids = _collect_physical_ids(conn, version)
    reasons: list[str] = []
    reasons.extend(
        _collect_writer_blockers(conn, version, unknown_writer=unknown_writer)
    )
    ref_reasons, artifact_ids, digests = _collect_reference_blockers(
        conn, version, physical_ids
    )
    reasons.extend(ref_reasons)
    reasons.extend(
        _collect_hold_blockers(
            tx,
            version,
            _VersionMatchKeys(
                frozenset(artifact_ids), frozenset(digests), physical_ids
            ),
            preserved=preserved,
        )
    )
    reasons.extend(_collect_late_delivery_blockers(conn, version, now))
    cont_active = has_active_continuation_hold(
        conn, version, physical_ids, now
    )
    if cont_active:
        reasons.append("continuation_material_protected")
    reasons.extend(
        _collect_correction_blockers(conn, version, frozenset(artifact_ids))
    )
    return tuple(sorted(set(reasons))), cont_active
