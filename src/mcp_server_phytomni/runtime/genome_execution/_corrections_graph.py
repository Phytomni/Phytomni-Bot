# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Canonical codecs and logical scientific dependency traversal."""

from __future__ import annotations

import json
import sqlite3
from collections import deque
from typing import NamedTuple

from ...contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
)
from ._corrections_models import (
    PROPAGATION_COMPLETE,
    SCOPE_PRIVATE,
    SCOPE_PUBLIC,
    Affected,
    AffectedNode,
    Correction,
    InFlightVerdict,
    target_key,
)
from ._incidents_models import Hold
from ._work_reports_models import (
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_UNVERIFIED,
    WorkDependencyRecord,
    WorkKey,
)
from ._work_reports_queries import (
    fetch_work_meta,
    list_dependent_rows,
    list_downstream_dependent_rows,
    list_validity_map,
)
from .exit_obligations import table_exists

__all__ = [
    "GraphResult",
    "InertMeta",
    "affected_from_json",
    "affected_to_json",
    "discover_affected",
    "inert_affected",
    "request_digest",
]


class InertMeta(NamedTuple):
    """Optional flags attached to an inert correction outcome."""

    rejected: bool = False
    hold: Hold | None = None
    verdicts: tuple[InFlightVerdict, ...] = ()


class GraphResult(NamedTuple):
    """Logical dependents discovered without following raw content bytes."""

    nodes: tuple[AffectedNode, ...]
    direct_ids: tuple[str, ...]
    indirect_ids: tuple[str, ...]
    unverified_ids: tuple[str, ...]
    preserved_valid_ids: tuple[str, ...]
    work_targets: tuple[tuple[str, str, str, str], ...]
    reuse_targets: tuple[tuple[str, str, str], ...]
    pinned_parents: tuple[tuple[str, str], ...]
    has_published_dep: bool


def request_digest(corr: Correction) -> str:
    """Compute canonical SHA-256 digest of a correction request."""
    return canonical_sha256(
        {
            "actor_id": corr.actor_id,
            "actor_owner_id": corr.actor_owner_id,
            "affected_artifact_ids": list(corr.affected_artifact_ids),
            "confirmed_at": corr.confirmed_at,
            "correction_id": corr.correction_id,
            "dependency_chain_known": corr.dependency_chain_known,
            "exact_version_verified": corr.exact_version_verified,
            "historical_comparison_only": corr.historical_comparison_only,
            "inflight": [item._asdict() for item in corr.inflight],
            "is_authorized": corr.is_authorized,
            "kind": corr.kind,
            "linked_group_ids": list(corr.linked_group_ids),
            "propagation_complete": corr.propagation_complete,
            "publisher_confirmed": corr.publisher_confirmed,
            "publisher_id": corr.publisher_id,
            "reason": corr.reason,
            "scope": corr.scope,
            "target": {
                "artifact_id": corr.target.artifact_id,
                "conclusion_key": corr.target.conclusion_key,
                "content_digest": corr.target.content_digest,
                "file_version": corr.target.file_version,
                "group_id": corr.target.group_id,
                "logical_version": corr.target.logical_version,
                "owner_id": corr.target.owner_id,
                "scope_kind": corr.target.scope_kind,
                "work_id": corr.target.work_id,
            },
            "unknown_dependents": list(corr.unknown_dependents),
            "work_ids": list(corr.work_ids),
        }
    )


def affected_to_json(aff: Affected) -> str:
    """Serialize an :class:`Affected` outcome for idempotent replay."""
    payload = {
        "affected_ids": sorted(aff.affected_ids),
        "applied": aff.applied,
        "auth_generation": aff.auth_generation,
        "automatic_recomputes": aff.automatic_recomputes,
        "automatic_retries": aff.automatic_retries,
        "changed_public": aff.changed_public,
        "correction_id": aff.correction_id,
        "current_goal_met": aff.current_goal_met,
        "deadline_extended": aff.deadline_extended,
        "direct_ids": list(aff.direct_ids),
        "duplicate": aff.duplicate,
        "historical_service": aff.historical_service,
        "historical_text_mutated": aff.historical_text_mutated,
        "indirect_ids": list(aff.indirect_ids),
        "inflight_verdicts": [v._asdict() for v in aff.inflight_verdicts],
        "invalidated_reuse_ids": list(aff.invalidated_reuse_ids),
        "linked_task_created": aff.linked_task_created,
        "nodes": [n._asdict() for n in aff.nodes],
        "paused_parents": list(aff.paused_parents),
        "preserved_valid_ids": list(aff.preserved_valid_ids),
        "propagation_pending": aff.propagation_pending,
        "propagation_status": aff.propagation_status,
        "reasons": list(aff.reasons),
        "rejected": aff.rejected,
        "reusable": aff.reusable,
        "revoked_target_ids": list(aff.revoked_target_ids),
        "status": aff.status,
        "unverified_ids": list(aff.unverified_ids),
        "updated_work_items": aff.updated_work_items,
    }
    return canonical_json_bytes(payload).decode("utf-8")


def affected_from_json(raw: str, *, duplicate: bool) -> Affected:
    """Rehydrate a stored :class:`Affected` snapshot on idempotent replay."""
    data = json.loads(raw)
    nodes = tuple(AffectedNode(**item) for item in data["nodes"])
    verdicts = tuple(
        InFlightVerdict(**{**item, "reasons": tuple(item["reasons"])})
        for item in data["inflight_verdicts"]
    )
    return Affected(
        correction_id=str(data["correction_id"]),
        status=str(data["status"]),
        applied=False if duplicate else bool(data["applied"]),
        duplicate=duplicate,
        rejected=bool(data["rejected"]),
        changed_public=bool(data["changed_public"]),
        auth_generation=int(data["auth_generation"]),
        propagation_status=str(data["propagation_status"]),
        propagation_pending=bool(data["propagation_pending"]),
        direct_ids=tuple(data["direct_ids"]),
        indirect_ids=tuple(data["indirect_ids"]),
        affected_ids=frozenset(data["affected_ids"]),
        unverified_ids=tuple(data["unverified_ids"]),
        preserved_valid_ids=tuple(data["preserved_valid_ids"]),
        nodes=nodes,
        inflight_verdicts=verdicts,
        revoked_target_ids=tuple(data["revoked_target_ids"]),
        invalidated_reuse_ids=tuple(data["invalidated_reuse_ids"]),
        updated_work_items=int(data["updated_work_items"]),
        paused_parents=tuple(data["paused_parents"]),
        automatic_retries=int(data["automatic_retries"]),
        automatic_recomputes=int(data["automatic_recomputes"]),
        deadline_extended=bool(data["deadline_extended"]),
        linked_task_created=bool(data["linked_task_created"]),
        historical_service=data["historical_service"],
        current_goal_met=bool(data["current_goal_met"]),
        reusable=bool(data["reusable"]),
        historical_text_mutated=bool(data["historical_text_mutated"]),
        containment_hold=None,
        reasons=tuple(data["reasons"]),
    )


def inert_affected(
    corr: Correction,
    status: str,
    reasons: tuple[str, ...],
    meta: InertMeta | None = None,
) -> Affected:
    """Build an outcome for ignored, rejected, or delegated corrections."""
    opt = meta or InertMeta()
    is_sec = opt.hold is not None
    return Affected(
        correction_id=corr.correction_id,
        status=status,
        applied=False,
        duplicate=False,
        rejected=opt.rejected,
        changed_public=False,
        auth_generation=0,
        propagation_status=PROPAGATION_COMPLETE,
        propagation_pending=False,
        direct_ids=(),
        indirect_ids=(),
        affected_ids=(
            frozenset({corr.target.artifact_id}) if is_sec else frozenset()
        ),
        unverified_ids=(),
        preserved_valid_ids=(),
        nodes=(),
        inflight_verdicts=opt.verdicts,
        revoked_target_ids=(),
        invalidated_reuse_ids=(),
        updated_work_items=0,
        paused_parents=(),
        automatic_retries=0,
        automatic_recomputes=0,
        deadline_extended=False,
        linked_task_created=False,
        historical_service=None,
        current_goal_met=not is_sec,
        reusable=not is_sec,
        historical_text_mutated=False,
        containment_hold=opt.hold,
        reasons=reasons,
    )


def _current_work_head_rows(
    conn: sqlite3.Connection, rows: tuple[WorkDependencyRecord, ...]
) -> list[WorkDependencyRecord]:
    if not table_exists(conn, "ge_work_report_heads"):
        return list(rows)
    out: list[WorkDependencyRecord] = []
    for dep in rows:
        head = conn.execute(
            "SELECT current_revision_number FROM ge_work_report_heads "
            "WHERE owner_id = ? AND work_id = ?",
            (dep.owner_id, dep.work_id),
        ).fetchone()
        if head is None or int(head[0]) == dep.revision_number:
            out.append(dep)
    return out


def _fetch_downstream_work_deps(
    conn: sqlite3.Connection,
    owner_id: str,
    work_id: str,
    subject_key: str,
) -> list[WorkDependencyRecord]:
    parsed = list_downstream_dependent_rows(
        conn, owner_id, work_id, subject_key
    )
    return _current_work_head_rows(conn, parsed)


def _preserved_subjects(
    conn: sqlite3.Connection,
    touched_works: set[tuple[str, str]],
    visited: dict[tuple[str, str, str], tuple[bool, str]],
) -> list[str]:
    preserved: list[str] = []
    if not table_exists(conn, "ge_research_works"):
        return preserved
    for w_owner, w_id in sorted(touched_works):
        meta = fetch_work_meta(conn, w_id, owner_id=w_owner)
        if meta is None or meta[0] != w_owner:
            continue
        vmap = list_validity_map(conn, WorkKey(w_owner, meta[1], w_id))
        for subj_key, (val, _sr, _cr) in sorted(vmap.items()):
            if (w_owner, w_id, subj_key) not in visited and val == "valid":
                preserved.append(subj_key)
    return preserved


def _seed_work_queue(
    conn: sqlite3.Connection,
    corr: Correction,
    owner_scope: str | None,
    default_val: str,
) -> tuple[
    dict[tuple[str, str, str], tuple[bool, str]],
    deque[tuple[str, str, str]],
    set[tuple[str, str]],
]:
    direct_rows = _current_work_head_rows(
        conn,
        list_dependent_rows(
            conn,
            corr.target.artifact_id,
            corr.target.logical_version,
            corr.target.file_version,
            owner_id=owner_scope,
        ),
    )
    visited: dict[tuple[str, str, str], tuple[bool, str]] = {}
    queue: deque[tuple[str, str, str]] = deque()
    touched: set[tuple[str, str]] = set()
    for dep in direct_rows:
        key = (dep.owner_id, dep.work_id, dep.subject_key)
        if key not in visited:
            visited[key] = (True, default_val)
            queue.append(key)
            touched.add((dep.owner_id, dep.work_id))
    if corr.target.work_id and corr.target.conclusion_key:
        seed_owner = corr.target.owner_id or corr.actor_owner_id
        key = (seed_owner, corr.target.work_id, corr.target.conclusion_key)
        if key not in visited:
            visited[key] = (True, default_val)
            queue.append(key)
            touched.add((seed_owner, corr.target.work_id))
    return visited, queue, touched


def _traverse_work_graph(
    conn: sqlite3.Connection,
    corr: Correction,
    owner_scope: str | None,
    default_val: str,
) -> tuple[list[tuple[str, str, str, bool, str]], list[str], bool]:
    visited, queue, touched = _seed_work_queue(
        conn, corr, owner_scope, default_val
    )
    while queue:
        w_owner, w_id, subj = queue.popleft()
        for child in _fetch_downstream_work_deps(conn, w_owner, w_id, subj):
            ckey = (child.owner_id, child.work_id, child.subject_key)
            if ckey not in visited:
                visited[ckey] = (False, default_val)
                queue.append(ckey)
                touched.add((child.owner_id, child.work_id))
    preserved = _preserved_subjects(conn, touched, visited)
    entries = [
        (w_owner, w_id, subj, flag, val)
        for (w_owner, w_id, subj), (flag, val) in sorted(visited.items())
    ]
    return entries, preserved, bool(touched)


def _is_confirmed_public(corr: Correction) -> bool:
    return corr.scope == SCOPE_PUBLIC and corr.publisher_confirmed


def _seed_reuse_queue(
    corr: Correction,
) -> tuple[dict[str, tuple[str, str, bool]], deque[str]]:
    default_owner = (
        "*"
        if _is_confirmed_public(corr)
        else (corr.target.owner_id or corr.actor_owner_id)
    )
    seeds: list[str] = list(corr.linked_group_ids)
    if corr.target.group_id:
        seeds.append(corr.target.group_id)
    visited: dict[str, tuple[str, str, bool]] = {}
    queue: deque[str] = deque()
    for gid in seeds:
        if gid not in visited:
            visited[gid] = (default_owner, "group", True)
            queue.append(gid)
    return visited, queue


def _traverse_reuse_graph(
    conn: sqlite3.Connection,
    corr: Correction,
    owner_scope: str | None,
) -> list[tuple[str, str, str, bool]]:
    visited, queue = _seed_reuse_queue(corr)
    if table_exists(conn, "ge_reuse_deliveries"):
        while queue:
            src_grp = queue.popleft()
            rows = conn.execute(
                "SELECT new_logical_id, owner_id FROM ge_reuse_deliveries "
                "WHERE source_group_id = ?",
                (src_grp,),
            ).fetchall()
            for new_id, d_owner in rows:
                nid, own = str(new_id), str(d_owner)
                if owner_scope is not None and own != owner_scope:
                    continue
                if nid not in visited:
                    visited[nid] = (own, "logical_delivery", False)
                    queue.append(nid)
    return [
        (own, gid, kind, is_direct)
        for gid, (own, kind, is_direct) in sorted(visited.items())
    ]


def _find_pinned_parents(
    conn: sqlite3.Connection,
    corr: Correction,
    owner_scope: str | None,
) -> tuple[tuple[str, str], ...]:
    if not table_exists(conn, "ge_reference_pins"):
        return ()
    params: list[object] = [
        corr.target.artifact_id,
        corr.target.logical_version,
        corr.target.file_version,
    ]
    clause = ""
    if owner_scope is not None:
        clause = " AND owner_id = ?"
        params.append(owner_scope)
    rows = conn.execute(
        "SELECT DISTINCT owner_id, parent_id FROM ge_reference_pins "
        "WHERE artifact_id = ? AND logical_version = ? AND file_version = ? "
        "AND state = 'active'" + clause + " ORDER BY owner_id, parent_id",
        tuple(params),
    ).fetchall()
    return tuple((str(r[0]), str(r[1])) for r in rows)


def _append_work_and_reuse_nodes(
    work_entries: list[tuple[str, str, str, bool, str]],
    reuse_entries: list[tuple[str, str, str, bool]],
    default_val: str,
    nodes: list[AffectedNode],
) -> tuple[list[str], list[str], list[tuple[str, str, str, str]]]:
    direct_ids: list[str] = []
    indirect_ids: list[str] = []
    work_targets: list[tuple[str, str, str, str]] = []
    for w_owner, w_id, subj, is_direct, val in work_entries:
        nodes.append(
            AffectedNode(
                subj,
                "work_conclusion",
                w_owner,
                is_direct,
                val,
                work_id=w_id,
                subject_key=subj,
            )
        )
        work_targets.append((w_owner, w_id, subj, val))
        (direct_ids if is_direct else indirect_ids).append(subj)
    for g_owner, gid, g_kind, is_direct in reuse_entries:
        nodes.append(
            AffectedNode(
                gid, g_kind, g_owner, is_direct, default_val, group_id=gid
            )
        )
        (direct_ids if is_direct else indirect_ids).append(gid)
    return direct_ids, indirect_ids, work_targets


def _append_extra_and_unknown(
    corr: Correction,
    src_owner: str,
    default_val: str,
    nodes: list[AffectedNode],
) -> tuple[list[str], list[str]]:
    indirect_ids: list[str] = []
    unverified_ids: list[str] = []
    for extra_art in corr.affected_artifact_ids:
        if extra_art != corr.target.artifact_id:
            nodes.append(
                AffectedNode(
                    extra_art,
                    "artifact",
                    src_owner,
                    False,
                    default_val,
                    artifact_id=extra_art,
                )
            )
            indirect_ids.append(extra_art)
    for unk in corr.unknown_dependents:
        nodes.append(
            AffectedNode(unk, "unknown", src_owner, False, VALIDITY_UNVERIFIED)
        )
        unverified_ids.append(unk)
    return indirect_ids, unverified_ids


def discover_affected(
    conn: sqlite3.Connection, corr: Correction
) -> GraphResult:
    """Traverse direct and indirect logical dependents without byte links."""
    owner_scope = corr.actor_owner_id if corr.scope == SCOPE_PRIVATE else None
    src_owner = (
        "*"
        if _is_confirmed_public(corr)
        else (corr.target.owner_id or corr.actor_owner_id)
    )
    default_val = (
        VALIDITY_UNVERIFIED
        if not corr.propagation_complete or not corr.dependency_chain_known
        else VALIDITY_STALE_EVIDENCE
    )
    work_entries, preserved, has_work_head = _traverse_work_graph(
        conn, corr, owner_scope, default_val
    )
    reuse_entries = _traverse_reuse_graph(conn, corr, owner_scope)
    nodes: list[AffectedNode] = [
        AffectedNode(
            corr.target.artifact_id,
            "source",
            src_owner,
            True,
            default_val,
            artifact_id=target_key(corr.target),
        )
    ]
    w_direct, w_indirect, work_targets = _append_work_and_reuse_nodes(
        work_entries, reuse_entries, default_val, nodes
    )
    extra_indirect, unverified_ids = _append_extra_and_unknown(
        corr, src_owner, default_val, nodes
    )
    return GraphResult(
        nodes=tuple(nodes),
        direct_ids=tuple(dict.fromkeys([corr.target.artifact_id, *w_direct])),
        indirect_ids=tuple(dict.fromkeys([*w_indirect, *extra_indirect])),
        unverified_ids=tuple(dict.fromkeys(unverified_ids)),
        preserved_valid_ids=tuple(dict.fromkeys(preserved)),
        work_targets=tuple(work_targets),
        reuse_targets=tuple(
            (own, gid, kind) for own, gid, kind, _d in reuse_entries
        ),
        pinned_parents=_find_pinned_parents(conn, corr, owner_scope),
        has_published_dep=has_work_head,
    )
