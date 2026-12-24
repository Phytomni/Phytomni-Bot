# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Delivered-version reuse, replay-first checks, and publish-time re-verify.

Implements D12, D13, D14, D37, D50, D56, D57, R6, and A10: replay checks
precede force-recompute; independent SHA-256 fingerprints ignore physical
deduplication IDs; only single authorized new-environment delivered versions
match; ambiguity never guesses silently; and publish re-verifies live state.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import NamedTuple, TypedDict, Unpack

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import CONTRACT_GENERATION
from ._groups_models import Group
from ._ledger_sql import read_write_mode
from ._publication_models import (
    CANCEL_STATE_NONE,
    RunKey,
    Verdict,
)
from ._reuse_checks import (
    CandidateCheckContext,
    PublishGuardRequest,
    build_reused_target_group,
    check_candidate_eligibility,
    check_input_pins,
    check_publish_time_guards,
    check_target_environment,
    check_version_invalidation,
    make_candidate_summary,
    parent_manifest_digest,
)
from ._reuse_models import (
    DEFAULT_REUSE_RULE_VERSION,
    REUSE_SCHEMA_VERSION,
    REUSE_TABLE_NAMES,
    REUSE_TERMINAL_ELIGIBLE_STATUSES,
    REUSE_VALID_INVALIDATION_SCOPES,
    REUSE_VISIBILITY_PRIVATE,
    REUSE_VISIBILITY_PUBLIC,
    AuthChecker,
    InvalidationChecker,
    Match,
    ReuseCandidateSummary,
    ReuseFingerprintInput,
    ReuseQuerySpec,
    VersionProvenance,
    build_reuse_fingerprint,
    fingerprint_from_query,
    resolve_required_deliverables,
)
from ._reuse_sql import (
    InvalidationWrite,
    ReuseDecisionRow,
    ReuseDeliveryRow,
    ensure_reuse_schema,
    fetch_reuse_decision,
    fetch_reuse_delivery,
    insert_reuse_delivery,
    list_reuse_deliveries_for_source,
    mark_version_invalidation_row,
    upsert_reuse_decision,
)
from .admission_record import Parent, detect_force_recompute
from .exit_obligations import table_exists
from .ledger import get_aggregate_version, record
from .publication import settle
from .records import (
    WRITE_MODE_ACTIVE,
    Event,
    LedgerError,
    LedgerValidationError,
    Tx,
    deterministic_id,
    require_non_empty_text,
)
from .references import Pins
from .result_revision import seal

__all__ = [
    "ReuseOptions",
    "PublishReuseOptions",
    "InvalidationOptions",
    "reuse",
    "publish_reuse",
    "mark_version_invalidated",
    "is_version_invalidated",
    "ensure_reuse_schema",
    "fetch_reuse_delivery",
    "list_reuse_deliveries_for_source",
    "build_reuse_fingerprint",
    "Match",
    "ReuseQuerySpec",
    "ReuseFingerprintInput",
    "ReuseCandidateSummary",
    "VersionProvenance",
    "AuthChecker",
    "InvalidationChecker",
    "REUSE_SCHEMA_VERSION",
    "REUSE_TABLE_NAMES",
    "REUSE_VISIBILITY_PRIVATE",
    "REUSE_VISIBILITY_PUBLIC",
    "REUSE_TERMINAL_ELIGIBLE_STATUSES",
    "REUSE_VALID_INVALIDATION_SCOPES",
    "DEFAULT_REUSE_RULE_VERSION",
]


class ReuseOptions(TypedDict, total=False):
    """Optional arguments controlling replay, force, and live checks."""

    tx: Tx | None
    spec: ReuseQuerySpec | None
    provenance: Mapping[str, VersionProvenance] | None
    interactive: bool
    is_replayed_request: bool | None
    intent_text: str | None
    explicit_force_recompute: bool
    invalidation_checker: InvalidationChecker | None
    auth_checker: AuthChecker | None


class PublishReuseOptions(TypedDict, total=False):
    """Optional publish-time re-verification arguments."""

    spec: ReuseQuerySpec
    provenance: Mapping[str, VersionProvenance] | None
    target_child_id: str | None
    invalidation_checker: InvalidationChecker | None
    auth_checker: AuthChecker | None
    pins: Pins | None


class InvalidationOptions(TypedDict, total=False):
    """Optional fields attached to a correction invalidation marker."""

    scope_kind: str
    reason: str
    correction_id: str | None


class _ReuseAuditEvent(NamedTuple):
    owner_id: str
    parent_id: str
    event_key: str
    event_type: str
    payload: Mapping[str, object]


class _ReuseResultSpec(NamedTuple):
    hit: bool = False
    replayed: bool = False
    conflict: bool = False
    force_recompute: bool = False
    should_compute: bool = False
    needs_choice: bool = False
    reuse_fingerprint: str | None = None
    source_group: Group | None = None
    new_logical_id: str | None = None
    candidates: tuple[ReuseCandidateSummary, ...] = ()
    reasons: tuple[str, ...] = ()


def _make_match(spec: _ReuseResultSpec) -> Match:
    src = spec.source_group
    return Match(
        hit=spec.hit,
        replayed=spec.replayed,
        conflict=spec.conflict,
        force_recompute=spec.force_recompute,
        should_compute=spec.should_compute,
        needs_choice=spec.needs_choice,
        reuse_fingerprint=spec.reuse_fingerprint,
        source_group_id=src.id if src is not None else None,
        source_group=src,
        source_category=src.category if src is not None else None,
        source_owner_id=src.owner_id if src is not None else None,
        new_logical_id=spec.new_logical_id,
        candidates=spec.candidates,
        fabricated_execution=False,
        compute_starts=0,
        source_gap_preserved=True,
        reasons=tuple(dict.fromkeys(spec.reasons)),
    )


def _can_write(tx: Tx | None) -> bool:
    return (
        tx is not None
        and not tx.readonly
        and read_write_mode(tx.conn) == WRITE_MODE_ACTIVE
    )


def _persist_decision(tx: Tx | None, parent: Parent, match: Match) -> None:
    if tx is None or not _can_write(tx):
        return
    ensure_reuse_schema(tx.conn)
    upsert_reuse_decision(
        tx.conn,
        ReuseDecisionRow(
            owner_id=parent.owner_id,
            parent_id=parent.id,
            request_key=parent.request_key,
            reuse_fingerprint=match.reuse_fingerprint,
            hit=match.hit,
            force_recompute=match.force_recompute,
            needs_choice=match.needs_choice,
            should_compute=match.should_compute,
            source_group_id=match.source_group_id,
            source_category=match.source_category,
            source_owner_id=match.source_owner_id,
            new_logical_id=match.new_logical_id,
            reasons=match.reasons,
            recorded_at=tx.now,
        ),
    )


def _match_from_persisted_replay(
    row: ReuseDecisionRow, versions: tuple[Group, ...]
) -> Match:
    src = next(
        (grp for grp in versions if grp.id == row.source_group_id), None
    )
    return Match(
        hit=row.hit,
        replayed=True,
        conflict=False,
        force_recompute=row.force_recompute,
        should_compute=False,
        needs_choice=row.needs_choice,
        reuse_fingerprint=row.reuse_fingerprint,
        source_group_id=row.source_group_id,
        source_group=src,
        source_category=row.source_category,
        source_owner_id=row.source_owner_id,
        new_logical_id=row.new_logical_id,
        candidates=(),
        fabricated_execution=False,
        compute_starts=0,
        source_gap_preserved=True,
        reasons=tuple(dict.fromkeys(("replayed_request", *row.reasons))),
    )


def _resolve_replay_match(
    parent: Parent,
    versions: tuple[Group, ...],
    *,
    tx: Tx | None,
    options: ReuseOptions,
) -> Match:
    if tx is not None:
        prior = fetch_reuse_decision(tx.conn, parent.owner_id, parent.id)
        if prior is not None:
            return _match_from_persisted_replay(prior, versions)
    intent_text = options.get("intent_text")
    effective_force = detect_force_recompute(
        intent_text if intent_text is not None else parent.intent_summary,
        explicit_flag=parent.force_recompute
        or options.get("explicit_force_recompute", False),
    )
    return _make_match(
        _ReuseResultSpec(
            replayed=True,
            force_recompute=effective_force,
            should_compute=False,
            reasons=("replayed_request",),
        )
    )


def _mint_logical_id(parent: Parent, group: Group, target_fp: str) -> str:
    return deterministic_id(
        "greu",
        {
            "owner_id": parent.owner_id,
            "parent_id": parent.id,
            "reuse_fingerprint": target_fp,
            "source_group_digest": group.group_digest,
            "source_group_id": group.id,
        },
    )


def _collect_eligible(
    ctx: CandidateCheckContext,
    versions: tuple[Group, ...],
    provenance: Mapping[str, VersionProvenance] | None,
) -> tuple[list[tuple[Group, VersionProvenance]], list[str]]:
    eligible: list[tuple[Group, VersionProvenance]] = []
    seen_identities: set[tuple[str, str]] = set()
    miss_reasons: list[str] = []
    for grp in versions:
        prov = provenance.get(grp.id) if provenance is not None else None
        ok, reasons = check_candidate_eligibility(ctx, grp, prov)
        if not ok or prov is None:
            miss_reasons.extend(reasons)
            continue
        identity = (grp.id, grp.group_digest)
        if identity in seen_identities:
            continue
        seen_identities.add(identity)
        eligible.append((grp, prov))
    return eligible, miss_reasons


def _select_from_eligible(
    parent: Parent,
    target_fp: str,
    eligible: list[tuple[Group, VersionProvenance]],
    miss_reasons: list[str],
    interactive: bool,
) -> Match:
    if not eligible:
        reasons = tuple(dict.fromkeys(miss_reasons)) or (
            "no_eligible_version",
        )
        return _make_match(
            _ReuseResultSpec(
                should_compute=True,
                reuse_fingerprint=target_fp,
                reasons=reasons,
            )
        )
    if len(eligible) == 1:
        chosen, _prov = eligible[0]
        return _make_match(
            _ReuseResultSpec(
                hit=True,
                should_compute=False,
                reuse_fingerprint=target_fp,
                source_group=chosen,
                new_logical_id=_mint_logical_id(parent, chosen, target_fp),
                reasons=("reuse_hit",),
            )
        )
    if interactive:
        summaries = tuple(
            make_candidate_summary(grp, prov)
            for grp, prov in sorted(eligible, key=lambda item: item[0].id)
        )
        return _make_match(
            _ReuseResultSpec(
                should_compute=False,
                needs_choice=True,
                reuse_fingerprint=target_fp,
                candidates=summaries,
                reasons=("ambiguous_reuse_candidates",),
            )
        )
    return _make_match(
        _ReuseResultSpec(
            should_compute=True,
            reuse_fingerprint=target_fp,
            reasons=("ambiguous_reuse_non_interactive_miss",),
        )
    )


def _evaluate_fresh_reuse(
    parent: Parent,
    pins: Pins,
    versions: tuple[Group, ...],
    options: ReuseOptions,
) -> Match:
    spec = options.get("spec")
    target_fp, fp_errs = fingerprint_from_query(parent, pins, spec)
    if fp_errs or target_fp is None or spec is None:
        return _make_match(
            _ReuseResultSpec(
                should_compute=True,
                reasons=fp_errs or ("incomplete_reuse_evidence",),
            )
        )
    env_errs = check_target_environment(spec)
    if env_errs:
        return _make_match(
            _ReuseResultSpec(
                should_compute=True,
                reuse_fingerprint=target_fp,
                reasons=env_errs,
            )
        )
    required, req_err = resolve_required_deliverables(parent, spec)
    if req_err is not None or required is None:
        return _make_match(
            _ReuseResultSpec(
                should_compute=True,
                reuse_fingerprint=target_fp,
                reasons=(req_err or "missing_required_deliverables",),
            )
        )
    ctx = CandidateCheckContext(
        parent=parent,
        target_fp=target_fp,
        spec=spec,
        required_deliverables=required,
        tx=options.get("tx"),
        invalidation_checker=options.get("invalidation_checker"),
        auth_checker=options.get("auth_checker"),
    )
    eligible, miss_reasons = _collect_eligible(
        ctx, versions, options.get("provenance")
    )
    return _select_from_eligible(
        parent,
        target_fp,
        eligible,
        miss_reasons,
        options.get("interactive", False),
    )


def reuse(
    parent: Parent,
    pins: Pins,
    versions: tuple[Group, ...],
    **options: Unpack[ReuseOptions],
) -> Match:
    """Evaluate replay-first, force-recompute, and single-group reuse.

    Args:
        parent: Accepted owner-scoped parent record.
        pins: Bound input references for ``parent``.
        versions: Candidate delivered groups evaluated strictly one by one.
        **options: Optional ``ReuseOptions`` controlling transaction checks,
            equivalence specs, provenance, interactivity, and callbacks.

    Returns:
        Immutable ``Match`` describing hit, miss, replay, or choice state.
    """
    if not parent.accepted or parent.conflict:
        return _make_match(
            _ReuseResultSpec(
                conflict=parent.conflict,
                reasons=parent.rejection_reasons or ("parent_not_accepted",),
            )
        )
    tx = options.get("tx")
    if parent.replayed or bool(options.get("is_replayed_request")):
        return _resolve_replay_match(parent, versions, tx=tx, options=options)
    intent_text = options.get("intent_text")
    effective_force = detect_force_recompute(
        intent_text if intent_text is not None else parent.intent_summary,
        explicit_flag=parent.force_recompute
        or options.get("explicit_force_recompute", False),
    )
    pin_errs = check_input_pins(parent, pins)
    if pin_errs:
        return _make_match(_ReuseResultSpec(reasons=pin_errs))
    if effective_force:
        result = _make_match(
            _ReuseResultSpec(
                force_recompute=True,
                should_compute=True,
                reasons=("force_recompute",),
            )
        )
    else:
        result = _evaluate_fresh_reuse(parent, pins, versions, options)
    _persist_decision(tx, parent, result)
    return result


def _rejected_verdict(run: RunKey, reasons: tuple[str, ...]) -> Verdict:
    return Verdict(
        owner_id=run.owner_id,
        parent_id=run.parent_id,
        run_id=run.run_id,
        business_attempt=run.business_attempt,
        manifest_digest=run.manifest_digest,
        terminal_status=None,
        cancel_state=CANCEL_STATE_NONE,
        cancel_conflict=False,
        prepared=False,
        visible=False,
        new_visible=False,
        published=False,
        downloadable=False,
        auth_generation=0,
        version=0,
        revision_id=None,
        revision_number=None,
        mapping_digest=None,
        formal_group_ids=(),
        supplemental_group_ids=(),
        visible_group_ids=(),
        prepared_group_ids=(),
        missing_required=run.required_items,
        partial_deliverable=False,
        pure_reuse=True,
        replayed=False,
        late_callback_ignored=False,
        late_delivery_eligible=False,
        pending_late_delivery_stopped=False,
        pending_exit_count=0,
        cleanup_tracked_separately=False,
        parent_deadline_utc=run.parent_deadline_utc,
        settled_at=None,
        rejection_reasons=tuple(dict.fromkeys(reasons)),
    )


def _emit_reuse_event(tx: Tx, spec: _ReuseAuditEvent) -> None:
    if tx.readonly or not table_exists(tx.conn, "ge_events"):
        return
    scope_id = f"reuse:{spec.owner_id}:{spec.parent_id}"
    evt = Event.create(
        Event(
            spec.owner_id,
            scope_id,
            spec.event_key,
            spec.event_type,
            dict(spec.payload),
            tx.now,
            1,
            contract_generation=CONTRACT_GENERATION,
        )
    )
    expected = get_aggregate_version(tx.conn, spec.owner_id, scope_id)
    for _attempt in range(2):
        receipt = record(tx, evt, expected=expected)
        if not receipt.version_conflict:
            if receipt.applied or receipt.duplicate:
                return
            raise LedgerError(
                receipt.reason or "reuse_audit_failed", spec.event_type
            )
        expected = receipt.version
    raise LedgerError("reuse_audit_conflict", spec.event_type)


def _validate_publish_preconditions(
    parent: Parent, run: RunKey, match: Match
) -> tuple[str, ...]:
    if (
        not match.hit
        or match.source_group is None
        or match.new_logical_id is None
        or match.reuse_fingerprint is None
    ):
        return match.reasons or ("reuse_match_not_publishable",)
    if parent.owner_id != run.owner_id or parent.id != run.parent_id:
        return ("reuse_parent_run_mismatch",)
    if not parent.accepted or parent.conflict:
        return parent.rejection_reasons or ("parent_not_accepted",)
    if not parent.manifest_locked or not parent.required_deliverables:
        return ("manifest_not_locked",)
    if run.manifest_digest != parent_manifest_digest(parent):
        return ("manifest_digest_mismatch",)
    return ()


def _commit_reuse_publish(
    tx: Tx,
    parent: Parent,
    run: RunKey,
    match: Match,
    target_child_id: str | None,
) -> Verdict:
    assert match.source_group is not None
    assert match.new_logical_id is not None
    assert match.reuse_fingerprint is not None
    child_id = target_child_id or f"reuse-{parent.id}"
    derived = build_reused_target_group(
        parent, match.source_group, match.new_logical_id, child_id
    )
    conn = tx.require_writable()
    conn.execute("SAVEPOINT sp_reuse_publish")
    try:
        rev = seal(tx, parent, (derived,))
        settle_run = run._replace(
            pure_reuse=True,
            revision_id=rev.id,
            required_items=run.required_items or parent.required_deliverables,
        )
        verdict = settle(tx, settle_run, (derived,))
        if verdict.visible:
            insert_reuse_delivery(
                conn,
                ReuseDeliveryRow(
                    new_logical_id=match.new_logical_id,
                    owner_id=parent.owner_id,
                    parent_id=parent.id,
                    source_owner_id=match.source_group.owner_id,
                    source_parent_id=match.source_group.parent_id,
                    source_group_id=match.source_group.id,
                    source_group_digest=match.source_group.group_digest,
                    source_category=match.source_group.category,
                    reuse_fingerprint=match.reuse_fingerprint,
                    revision_id=rev.id,
                    published_at=tx.now,
                ),
            )
            conn.execute("RELEASE sp_reuse_publish")
        else:
            conn.execute("ROLLBACK TO sp_reuse_publish")
            conn.execute("RELEASE sp_reuse_publish")
        return verdict
    except Exception:
        conn.execute("ROLLBACK TO sp_reuse_publish")
        conn.execute("RELEASE sp_reuse_publish")
        raise


def publish_reuse(
    tx: Tx,
    parent: Parent,
    run: RunKey,
    match: Match,
    **options: Unpack[PublishReuseOptions],
) -> Verdict:
    """Re-verify a reuse match inside ``tx`` and publish via ``settle``."""
    tx.require_writable()
    ensure_reuse_schema(tx.conn)
    pre_errs = _validate_publish_preconditions(parent, run, match)
    if pre_errs:
        return _rejected_verdict(run, pre_errs)
    spec = options.get("spec")
    if spec is None:
        return _rejected_verdict(run, ("incomplete_reuse_evidence",))
    assert match.source_group is not None
    assert match.new_logical_id is not None
    assert match.reuse_fingerprint is not None
    guard_errs = check_publish_time_guards(
        tx,
        PublishGuardRequest(
            parent=parent,
            run=run,
            source_group=match.source_group,
            target_fp=match.reuse_fingerprint,
            spec=spec,
            provenance=options.get("provenance"),
            invalidation_checker=options.get("invalidation_checker"),
            auth_checker=options.get("auth_checker"),
            pins=options.get("pins"),
        ),
    )
    if guard_errs:
        reasons_digest = canonical_sha256({"reasons": list(guard_errs)})[:16]
        _emit_reuse_event(
            tx,
            _ReuseAuditEvent(
                owner_id=parent.owner_id,
                parent_id=parent.id,
                event_key=f"reuse_rej:{match.new_logical_id}:{reasons_digest}",
                event_type="reuse_publish_rejected",
                payload={
                    "new_logical_id": match.new_logical_id,
                    "reasons": list(guard_errs),
                    "source_group_id": match.source_group.id,
                },
            ),
        )
        return _rejected_verdict(run, guard_errs)
    return _commit_reuse_publish(
        tx, parent, run, match, options.get("target_child_id")
    )


def mark_version_invalidated(
    tx: Tx,
    *,
    target_id: str,
    owner_id: str,
    **options: Unpack[InvalidationOptions],
) -> None:
    """Record an owner-scoped logical invalidation marker for corrections."""
    conn = tx.require_writable()
    ensure_reuse_schema(conn)
    scope_kind = options.get("scope_kind", "group")
    reason = options.get("reason", "upstream_correction")
    correction_id = options.get("correction_id")
    clean_target = require_non_empty_text(target_id, "target_id")
    clean_owner = require_non_empty_text(owner_id, "owner_id")
    clean_reason = require_non_empty_text(reason, "reason", max_len=256)
    if scope_kind not in REUSE_VALID_INVALIDATION_SCOPES:
        raise LedgerValidationError("invalid_invalidation_scope", scope_kind)
    clean_corr = (
        require_non_empty_text(correction_id, "correction_id")
        if correction_id is not None
        else None
    )
    mark_version_invalidation_row(
        conn,
        InvalidationWrite(
            target_id=clean_target,
            owner_id=clean_owner,
            scope_kind=scope_kind,
            reason=clean_reason,
            correction_id=clean_corr,
            invalidated_at=tx.now,
        ),
    )


def is_version_invalidated(
    tx: Tx,
    group: Group,
    *,
    extra_target_ids: tuple[str, ...] = (),
) -> str | None:
    """Return invalidation reason for ``group``, ignoring raw content bytes."""
    return check_version_invalidation(
        tx, group, extra_target_ids=extra_target_ids
    )
