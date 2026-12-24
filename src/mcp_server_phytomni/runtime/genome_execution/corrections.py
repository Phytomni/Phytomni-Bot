# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Incremental invalidation and in-flight upstream correction engine.

Implements D66/D67/R1/R7/A10/A16/A17/F5 inside the caller's SQLite ``Tx``:
verifies actor and exact version first, revokes old authorization generations
before traversing logical scientific dependencies (never same-bytes links),
arbitrates the R1 in-flight matrix, preserves historical text and valid work,
routes physical contamination to Task 12, and never auto-retries or recomputes.
"""

from __future__ import annotations

import sqlite3
from typing import NamedTuple

from ...contracts.genome_execution import CONTRACT_GENERATION
from ._corrections_graph import (
    GraphResult,
    InertMeta,
    affected_from_json,
    affected_to_json,
    discover_affected,
    inert_affected,
    request_digest,
)
from ._corrections_matrix import evaluate_inflight_correction
from ._corrections_models import (
    CORRECTION_KIND_CONFIRMED,
    CORRECTION_KIND_CONTAMINATION,
    CORRECTION_KIND_METHOD_DIFF,
    CORRECTION_KIND_NEW_VERSION,
    CORRECTION_KIND_NORMAL_EXPIRY,
    CORRECTION_KIND_SECURITY,
    CORRECTIONS_SCHEMA_VERSION,
    CORRECTIONS_TABLE_NAMES,
    INFLIGHT_ACCEPTED_AFTER,
    INFLIGHT_COMPLETED_UNPUBLISHED,
    INFLIGHT_LOCAL_RESERVED,
    INFLIGHT_PUBLISHED,
    INFLIGHT_QUEUED_BEFORE,
    INFLIGHT_RACED,
    INFLIGHT_RUNNING,
    INFLIGHT_SENT_UNCONFIRMED,
    NON_ERROR_CORRECTION_KINDS,
    PROPAGATION_COMPLETE,
    PROPAGATION_PENDING,
    PROPAGATION_UNVERIFIED,
    SCOPE_PRIVATE,
    SCOPE_PUBLIC,
    SECURITY_CORRECTION_KINDS,
    Affected,
    AffectedNode,
    ArtifactTarget,
    Correction,
    CorrectionDecisionOutcome,
    CorrectionError,
    HistoricalComparisonAccess,
    HistoricalComparisonRequest,
    InFlightItem,
    InFlightVerdict,
    UserCorrectionDecision,
    target_key,
    validate_correction,
    validate_decision,
    validate_historical_request,
)
from ._corrections_sql import (
    AffectedRowWrite,
    CorrectionRowWrite,
    DecisionRowWrite,
    InFlightRowWrite,
    RevocationWrite,
    ensure_corrections_schema,
    fetch_correction_row,
    fetch_decision_row,
    has_pending_correction_propagation,
    insert_affected_row,
    insert_correction_row,
    insert_decision_row,
    insert_inflight_row,
    insert_revocation_row,
    next_correction_auth_generation,
)
from ._incidents_models import BlastRadiusGraph
from ._incidents_sql import is_artifact_frozen
from ._ledger_sql import read_write_mode
from ._references_sql import fetch_artifact_row
from ._work_reports_models import (
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_UNVERIFIED,
    ValidityChange,
    WorkKey,
)
from ._work_reports_queries import fetch_work_meta
from .dispatch import pause_for_upstream_correction
from .exit_obligations import table_exists
from .incidents import ContainmentOptions, contain
from .ledger import get_aggregate_version, record
from .platform import Proof
from .records import (
    WRITE_MODE_ACTIVE,
    Event,
    LedgerWriteBlockedError,
    Tx,
)
from .reuse import mark_version_invalidated
from .work_reports import mark_conclusions_validity

__all__ = [
    "correct",
    "authorize_historical_comparison",
    "evaluate_inflight_correction",
    "is_correction_propagation_pending",
    "record_user_correction_decision",
    "Affected",
    "Correction",
    "ArtifactTarget",
    "InFlightItem",
    "InFlightVerdict",
    "AffectedNode",
    "CorrectionError",
    "HistoricalComparisonRequest",
    "HistoricalComparisonAccess",
    "UserCorrectionDecision",
    "CorrectionDecisionOutcome",
    "CORRECTIONS_SCHEMA_VERSION",
    "CORRECTIONS_TABLE_NAMES",
    "CORRECTION_KIND_CONFIRMED",
    "CORRECTION_KIND_METHOD_DIFF",
    "CORRECTION_KIND_NORMAL_EXPIRY",
    "CORRECTION_KIND_NEW_VERSION",
    "CORRECTION_KIND_CONTAMINATION",
    "CORRECTION_KIND_SECURITY",
    "NON_ERROR_CORRECTION_KINDS",
    "SECURITY_CORRECTION_KINDS",
    "SCOPE_PRIVATE",
    "SCOPE_PUBLIC",
    "INFLIGHT_LOCAL_RESERVED",
    "INFLIGHT_SENT_UNCONFIRMED",
    "INFLIGHT_QUEUED_BEFORE",
    "INFLIGHT_ACCEPTED_AFTER",
    "INFLIGHT_RACED",
    "INFLIGHT_RUNNING",
    "INFLIGHT_COMPLETED_UNPUBLISHED",
    "INFLIGHT_PUBLISHED",
    "PROPAGATION_COMPLETE",
    "PROPAGATION_PENDING",
    "PROPAGATION_UNVERIFIED",
]


class _ApplyCtx(NamedTuple):
    exact_id: str
    rev_owner: str
    auth_gen: int
    prop_pending: bool
    prop_status: str
    base_validity: str


def _build_physical_blast_radius(
    conn: sqlite3.Connection, corr: Correction
) -> BlastRadiusGraph:
    if corr.blast_radius is not None:
        if not corr.dependency_chain_known and corr.blast_radius.scope_known:
            return corr.blast_radius._replace(scope_known=False)
        return corr.blast_radius
    digest = corr.target.content_digest
    artifacts: set[str] = {
        corr.target.artifact_id,
        *corr.affected_artifact_ids,
    }
    digest_map: dict[str, frozenset[str]] = {}
    digests: set[str] = set()
    if digest is not None:
        digests.add(digest)
        if table_exists(conn, "ge_artifact_versions"):
            rows = conn.execute(
                "SELECT artifact_id FROM ge_artifact_versions "
                "WHERE content_digest = ?",
                (digest,),
            ).fetchall()
            artifacts.update(str(r[0]) for r in rows)
        digest_map[digest] = frozenset(artifacts)
    children: set[str] = set()
    parents: set[str] = set()
    child_to_parent: dict[str, str] = {}
    has_cross_owner = False
    for item in corr.inflight:
        if item.owner_id != corr.actor_owner_id:
            has_cross_owner = True
            continue
        children.add(item.child_id)
        parents.add(item.parent_id)
        child_to_parent[item.child_id] = item.parent_id
    scope_known = (
        digest is not None
        and corr.dependency_chain_known
        and not has_cross_owner
    )
    return BlastRadiusGraph(
        scope_known=scope_known,
        children=frozenset(children),
        parents=frozenset(parents),
        content_digests=frozenset(digests),
        inflight_artifacts=frozenset(artifacts),
        published_artifacts=frozenset(artifacts),
        content_digest_to_artifacts=digest_map,
        child_to_parent=child_to_parent,
    )


def _persist_inflight_rows(
    tx: Tx, corr: Correction, *, is_security: bool
) -> tuple[tuple[InFlightVerdict, ...], set[str], bool]:
    conn = tx.require_writable()
    verdicts: list[InFlightVerdict] = []
    paused_parents: set[str] = set()
    has_pub_inflight = False
    for item in corr.inflight:
        verdict = evaluate_inflight_correction(
            item, confirmed_at=corr.confirmed_at, is_security=is_security
        )
        verdicts.append(verdict)
        if item.state == INFLIGHT_PUBLISHED:
            has_pub_inflight = True
        insert_inflight_row(
            conn,
            InFlightRowWrite(corr.correction_id, verdict, tx.now),
        )
        if verdict.paused and table_exists(conn, "ge_dispatch_controls"):
            pause_for_upstream_correction(
                tx,
                verdict.owner_id,
                verdict.parent_id,
                child_id=verdict.child_id,
                reason=corr.reason,
            )
            paused_parents.add(verdict.parent_id)
    return tuple(verdicts), paused_parents, has_pub_inflight


def _require_correction_write_mode(conn: sqlite3.Connection) -> None:
    if read_write_mode(conn) != WRITE_MODE_ACTIVE:
        raise LedgerWriteBlockedError(
            "ledger_write_drained",
            "ledger is drained; correction writes are blocked",
        )


def _route_security_to_containment(
    tx: Tx, corr: Correction, req_digest: str
) -> Affected:
    has_evt = corr.physical_incident_event is not None
    has_proof = corr.physical_incident_proof is not None
    if has_evt != has_proof:
        raise CorrectionError(
            "incomplete_incident_evidence",
            "physical_incident_event and physical_incident_proof "
            "must be provided together",
        )
    blast = _build_physical_blast_radius(tx.conn, corr)
    if (
        corr.physical_incident_event is not None
        and corr.physical_incident_proof is not None
    ):
        event = corr.physical_incident_event
        proof = corr.physical_incident_proof
    else:
        payload: dict[str, object] = {
            "affected_artifacts": sorted(blast.published_artifacts),
            "affected_content_digests": sorted(blast.content_digests),
            "signal_kind": corr.kind,
        }
        event = Event.create(
            Event(
                owner_id=corr.actor_owner_id,
                scope_id=f"containment:{corr.correction_id}",
                event_key=f"corr_sec:{corr.correction_id}",
                event_type=corr.kind,
                payload=payload,
                recorded_at=corr.confirmed_at or tx.now,
                generation=1,
                contract_generation=CONTRACT_GENERATION,
            )
        )
        proof = Proof(
            ok=False,
            prebind=None,
            barrier=None,
            observed_at=corr.confirmed_at or tx.now,
            rejection_reasons=("physical_incident_routed_from_correction",),
        )
    hold = contain(tx, event, proof, options=ContainmentOptions(blast))
    verdicts, _paused, _pub = _persist_inflight_rows(
        tx, corr, is_security=True
    )
    result = inert_affected(
        corr,
        "delegated_containment",
        ("routed_to_containment", f"hold:{hold.hold_id}"),
        InertMeta(hold=hold, verdicts=verdicts),
    )
    exact_id = target_key(corr.target)
    insert_correction_row(
        tx.conn,
        CorrectionRowWrite(
            corr.correction_id,
            req_digest,
            corr.actor_id,
            corr.actor_owner_id,
            exact_id,
            corr.target.artifact_id,
            corr.target.logical_version,
            corr.target.file_version,
            corr.target.content_digest,
            corr.kind,
            corr.scope,
            result.status,
            corr.publisher_confirmed,
            corr.publisher_id,
            1,
            result.propagation_status,
            result.propagation_pending,
            corr.reason,
            corr.confirmed_at,
            tx.now,
            affected_to_json(result),
        ),
    )
    return result


def _check_private_scope(
    corr: Correction, art: object, target_owner: str
) -> str | None:
    if corr.actor_owner_id != target_owner:
        return "cross_owner_correction_forbidden"
    if (
        art is not None
        and corr.target.owner_id is not None
        and corr.target.owner_id != target_owner
    ):
        return "target_owner_mismatch"
    if any(item.owner_id != corr.actor_owner_id for item in corr.inflight):
        return "cross_owner_inflight_forbidden"
    return None


def _check_authorization_and_version(
    conn: sqlite3.Connection, corr: Correction
) -> tuple[str, ...] | None:
    if not corr.is_authorized:
        return ("unauthorized_correction",)
    art = (
        fetch_artifact_row(
            conn,
            corr.target.artifact_id,
            corr.target.logical_version,
            corr.target.file_version,
        )
        if table_exists(conn, "ge_artifact_versions")
        else None
    )
    target_owner = (
        art.owner_id
        if art is not None
        else (corr.target.owner_id or corr.actor_owner_id)
    )
    err: str | None = None
    if corr.scope == SCOPE_PRIVATE:
        err = _check_private_scope(corr, art, target_owner)
    elif not corr.publisher_confirmed or not corr.publisher_id:
        err = "publisher_confirmation_required"
    if err is None and not corr.exact_version_verified:
        err = "exact_version_required"
    if (
        err is None
        and art is not None
        and corr.target.content_digest is not None
        and art.content_digest != corr.target.content_digest
    ):
        err = "target_version_digest_mismatch"
    return (err,) if err is not None else None


def _invalidate_reuse_and_pins(
    tx: Tx, corr: Correction, ctx: _ApplyCtx, graph: GraphResult
) -> tuple[list[str], list[str], set[str]]:
    conn = tx.require_writable()
    revoked_ids = [ctx.exact_id]
    invalidated_reuse: list[str] = []
    reason = (
        "upstream_correction_propagation_pending"
        if ctx.prop_pending
        else "upstream_correction"
    )
    for g_owner, gid, g_kind in graph.reuse_targets:
        insert_revocation_row(
            conn,
            RevocationWrite(
                gid,
                g_owner,
                corr.scope,
                ctx.auth_gen,
                corr.correction_id,
                ctx.prop_pending,
                ctx.base_validity,
                corr.reason,
                corr.confirmed_at or tx.now,
            ),
        )
        revoked_ids.append(gid)
        mark_version_invalidated(
            tx,
            target_id=gid,
            owner_id=g_owner,
            scope_kind="propagation_pending" if ctx.prop_pending else g_kind,
            reason=reason,
            correction_id=corr.correction_id,
        )
        invalidated_reuse.append(gid)
    paused_parents: set[str] = set()
    for p_owner, p_id in graph.pinned_parents:
        insert_revocation_row(
            conn,
            RevocationWrite(
                p_id,
                p_owner,
                corr.scope,
                ctx.auth_gen,
                corr.correction_id,
                ctx.prop_pending,
                ctx.base_validity,
                corr.reason,
                corr.confirmed_at or tx.now,
            ),
        )
        pause_for_upstream_correction(tx, p_owner, p_id, reason=corr.reason)
        paused_parents.add(p_id)
    return revoked_ids, invalidated_reuse, paused_parents


def _apply_work_validity(
    tx: Tx,
    corr: Correction,
    work_targets: tuple[tuple[str, str, str, str], ...],
) -> int:
    if not work_targets or not table_exists(tx.conn, "ge_research_works"):
        return 0
    grouped: dict[tuple[str, str, str], list[str]] = {}
    for w_owner, w_id, subj, val in work_targets:
        grouped.setdefault((w_owner, w_id, val), []).append(subj)
    total = 0
    for (w_owner, w_id, val), subjects in sorted(grouped.items()):
        meta = fetch_work_meta(tx.conn, w_id, owner_id=w_owner)
        if meta is None or meta[0] != w_owner:
            continue
        total += mark_conclusions_validity(
            tx,
            WorkKey(w_owner, meta[1], w_id),
            tuple(subjects),
            ValidityChange(
                validity=val,
                correction_ref=corr.correction_id,
                reason=corr.reason,
                bump_dep_generation=True,
            ),
        )
    return total


def _emit_correction_event(tx: Tx, corr: Correction, auth_gen: int) -> None:
    if not table_exists(tx.conn, "ge_events"):
        return
    scope_id = f"correction:{corr.actor_owner_id}:{corr.target.artifact_id}"
    expected = get_aggregate_version(tx.conn, corr.actor_owner_id, scope_id)
    evt = Event.create(
        Event(
            owner_id=corr.actor_owner_id,
            scope_id=scope_id,
            event_key=f"corr:{corr.correction_id}",
            event_type="upstream_correction_applied",
            payload={
                "auth_generation": auth_gen,
                "correction_id": corr.correction_id,
                "scope": corr.scope,
                "target_key": target_key(corr.target),
            },
            recorded_at=corr.confirmed_at or tx.now,
            generation=auth_gen,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    receipt = record(tx, evt, expected=expected)
    if receipt.version_conflict:
        record(tx, evt, expected=receipt.version)


def _prepare_apply_ctx(
    conn: sqlite3.Connection, corr: Correction
) -> _ApplyCtx:
    exact_id = target_key(corr.target)
    rev_owner = (
        "*"
        if corr.scope == SCOPE_PUBLIC and corr.publisher_confirmed
        else (corr.target.owner_id or corr.actor_owner_id)
    )
    prop_pending = not corr.propagation_complete
    if prop_pending:
        prop_status = PROPAGATION_PENDING
    elif not corr.dependency_chain_known or corr.unknown_dependents:
        prop_status = PROPAGATION_UNVERIFIED
    else:
        prop_status = PROPAGATION_COMPLETE
    base_validity = (
        VALIDITY_UNVERIFIED
        if prop_pending or not corr.dependency_chain_known
        else VALIDITY_STALE_EVIDENCE
    )
    auth_gen = next_correction_auth_generation(conn, rev_owner, (exact_id,))
    return _ApplyCtx(
        exact_id, rev_owner, auth_gen, prop_pending, prop_status, base_validity
    )


def _build_affected_record(
    corr: Correction,
    ctx: _ApplyCtx,
    graph: GraphResult,
    extras: tuple[
        list[str], list[str], set[str], tuple[InFlightVerdict, ...], int, bool
    ],
) -> Affected:
    revoked_ids, invalidated_reuse, paused, verdicts, updated, has_pub = extras
    hist_svc = (
        "success"
        if (has_pub or graph.has_published_dep or invalidated_reuse)
        else None
    )
    return Affected(
        correction_id=corr.correction_id,
        status="applied",
        applied=True,
        duplicate=False,
        rejected=False,
        changed_public=(
            corr.scope == SCOPE_PUBLIC and corr.publisher_confirmed
        ),
        auth_generation=ctx.auth_gen,
        propagation_status=ctx.prop_status,
        propagation_pending=ctx.prop_pending,
        direct_ids=graph.direct_ids,
        indirect_ids=graph.indirect_ids,
        affected_ids=frozenset((*graph.direct_ids, *graph.indirect_ids)),
        unverified_ids=graph.unverified_ids,
        preserved_valid_ids=graph.preserved_valid_ids,
        nodes=graph.nodes,
        inflight_verdicts=verdicts,
        revoked_target_ids=tuple(dict.fromkeys(revoked_ids)),
        invalidated_reuse_ids=tuple(dict.fromkeys(invalidated_reuse)),
        updated_work_items=updated,
        paused_parents=tuple(sorted(paused)),
        automatic_retries=0,
        automatic_recomputes=0,
        deadline_extended=False,
        linked_task_created=False,
        historical_service=hist_svc,
        current_goal_met=False,
        reusable=False,
        historical_text_mutated=False,
        containment_hold=None,
        reasons=(corr.reason,),
    )


def _persist_and_build_affected(
    tx: Tx,
    corr: Correction,
    req_digest: str,
    ctx: _ApplyCtx,
) -> Affected:
    conn = tx.require_writable()
    insert_revocation_row(
        conn,
        RevocationWrite(
            ctx.exact_id,
            ctx.rev_owner,
            corr.scope,
            ctx.auth_gen,
            corr.correction_id,
            ctx.prop_pending,
            ctx.base_validity,
            corr.reason,
            corr.confirmed_at or tx.now,
        ),
    )
    graph = discover_affected(conn, corr)
    revoked_ids, invalidated_reuse, paused = _invalidate_reuse_and_pins(
        tx, corr, ctx, graph
    )
    verdicts, inf_paused, has_pub_inflight = _persist_inflight_rows(
        tx, corr, is_security=False
    )
    paused.update(inf_paused)
    for node in graph.nodes:
        insert_affected_row(conn, AffectedRowWrite(corr.correction_id, node))
    updated_items = _apply_work_validity(tx, corr, graph.work_targets)
    _emit_correction_event(tx, corr, ctx.auth_gen)
    result = _build_affected_record(
        corr,
        ctx,
        graph,
        (
            revoked_ids,
            invalidated_reuse,
            paused,
            verdicts,
            updated_items,
            has_pub_inflight,
        ),
    )
    insert_correction_row(
        conn,
        CorrectionRowWrite(
            corr.correction_id,
            req_digest,
            corr.actor_id,
            corr.actor_owner_id,
            ctx.exact_id,
            corr.target.artifact_id,
            corr.target.logical_version,
            corr.target.file_version,
            corr.target.content_digest,
            corr.kind,
            corr.scope,
            result.status,
            corr.publisher_confirmed,
            corr.publisher_id,
            ctx.auth_gen,
            ctx.prop_status,
            ctx.prop_pending,
            corr.reason,
            corr.confirmed_at,
            tx.now,
            affected_to_json(result),
        ),
    )
    return result


def correct(tx: Tx, correction: Correction) -> Affected:
    """Apply an authorized, exact-version upstream correction inside ``tx``."""
    conn = tx.require_writable()
    _require_correction_write_mode(conn)
    ensure_corrections_schema(conn)
    corr = validate_correction(correction)
    req_digest = request_digest(corr)
    existing = fetch_correction_row(conn, corr.correction_id)
    if existing is not None:
        if existing[0] != req_digest:
            raise CorrectionError("correction_id_conflict", corr.correction_id)
        return affected_from_json(existing[2], duplicate=True)
    if corr.kind in NON_ERROR_CORRECTION_KINDS:
        return inert_affected(
            corr, "ignored_not_error", (f"non_error_kind:{corr.kind}",)
        )
    if corr.kind in SECURITY_CORRECTION_KINDS:
        return _route_security_to_containment(tx, corr, req_digest)
    reject_reasons = _check_authorization_and_version(conn, corr)
    if reject_reasons is not None:
        return inert_affected(
            corr, "rejected", reject_reasons, InertMeta(rejected=True)
        )
    ctx = _prepare_apply_ctx(conn, corr)
    return _persist_and_build_affected(tx, corr, req_digest, ctx)


def is_correction_propagation_pending(
    tx: Tx, owner_id: str, *, target_ids: tuple[str, ...] = ()
) -> bool:
    """Return True if an active correction propagation has not finished."""
    return has_pending_correction_propagation(
        tx.conn, owner_id=owner_id, target_ids=target_ids
    )


def authorize_historical_comparison(
    tx: Tx, request: HistoricalComparisonRequest
) -> HistoricalComparisonAccess:
    """Authorize explicit read-only comparison without restoring auto-reuse."""
    req = validate_historical_request(request)
    reasons: list[str] = []
    if not req.authorized:
        reasons.append("unauthorized_historical_comparison")
    if not req.explicit_version_confirmed:
        reasons.append("explicit_version_required")
    art = (
        fetch_artifact_row(
            tx.conn,
            req.target.artifact_id,
            req.target.logical_version,
            req.target.file_version,
        )
        if table_exists(tx.conn, "ge_artifact_versions")
        else None
    )
    target_owner = (
        art.owner_id
        if art is not None
        else (req.target.owner_id or req.owner_id)
    )
    if req.target.scope_kind == SCOPE_PRIVATE and req.owner_id != target_owner:
        reasons.append("cross_owner_historical_forbidden")
    if (
        art is not None
        and req.target.content_digest is not None
        and req.target.content_digest != art.content_digest
    ):
        reasons.append("target_version_digest_mismatch")
    effective_digest = req.target.content_digest or (
        art.content_digest if art is not None else None
    )
    if table_exists(tx.conn, "ge_containment_holds") and is_artifact_frozen(
        tx,
        artifact_id=req.target.artifact_id,
        content_digest=effective_digest,
        owner_id=target_owner,
        is_historical=True,
    ):
        reasons.append("artifact_frozen_by_hold")
    if reasons:
        return HistoricalComparisonAccess(
            allowed=False,
            historical_scope=None,
            auto_reuse_restored=False,
            reusable=False,
            target_version=None,
            rejection_reasons=tuple(reasons),
        )
    return HistoricalComparisonAccess(
        allowed=True,
        historical_scope=req.comparison_scope,
        auto_reuse_restored=False,
        reusable=False,
        target_version=target_key(req.target),
        rejection_reasons=(),
    )


def record_user_correction_decision(
    tx: Tx, decision: UserCorrectionDecision
) -> CorrectionDecisionOutcome:
    """Record explicit user choice; never auto-retry, recompute, or extend."""
    conn = tx.require_writable()
    _require_correction_write_mode(conn)
    ensure_corrections_schema(conn)
    clean = validate_decision(decision)
    if clean.extend_deadline:
        return CorrectionDecisionOutcome(
            recorded=False,
            action=clean.action,
            linked_task_created=False,
            linked_task_key=None,
            automatic_retries=0,
            automatic_recomputes=0,
            deadline_extended=False,
            auto_reuse_restored=False,
            rejection_reasons=("deadline_extension_forbidden",),
        )
    if clean.action == "create_linked_task" and (
        not clean.confirmed_new_evidence
        or clean.linked_task_key is None
        or clean.new_evidence_target is None
    ):
        return CorrectionDecisionOutcome(
            recorded=False,
            action=clean.action,
            linked_task_created=False,
            linked_task_key=None,
            automatic_retries=0,
            automatic_recomputes=0,
            deadline_extended=False,
            auto_reuse_restored=False,
            rejection_reasons=("new_evidence_confirmation_required",),
        )
    existing = fetch_decision_row(
        conn, clean.correction_id, clean.owner_id, clean.action
    )
    if existing is not None:
        return CorrectionDecisionOutcome(
            recorded=True,
            action=clean.action,
            linked_task_created=(
                clean.action == "create_linked_task" and existing[0]
            ),
            linked_task_key=existing[1],
            automatic_retries=0,
            automatic_recomputes=0,
            deadline_extended=False,
            auto_reuse_restored=False,
            rejection_reasons=(),
        )
    linked = (
        clean.action == "create_linked_task" and clean.confirmed_new_evidence
    )
    insert_decision_row(
        conn,
        DecisionRowWrite(
            clean.correction_id,
            clean.owner_id,
            clean.actor_id,
            clean.action,
            clean.confirmed_new_evidence,
            clean.linked_task_key if linked else None,
            tx.now,
        ),
    )
    return CorrectionDecisionOutcome(
        recorded=True,
        action=clean.action,
        linked_task_created=linked,
        linked_task_key=clean.linked_task_key if linked else None,
        automatic_retries=0,
        automatic_recomputes=0,
        deadline_extended=False,
        auto_reuse_restored=False,
        rejection_reasons=(),
    )
