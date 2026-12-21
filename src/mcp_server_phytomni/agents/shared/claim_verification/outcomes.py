# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Aggregation, §6.1 verification metrics, and delivery fulfillment (C3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Final, TypedDict, Unpack

from ....contracts.claim_evidence import ClaimEvidenceRow, ClaimInventoryItem
from ._outcomes_round import (
    MISSED_TASK_STATES,
    AlignedRound,
    CitationTally,
    align_round,
    collect_citations,
    compute_pairing,
    compute_ratio,
)
from .types import (
    CheckResult,
    CitationMetrics,
    ClaimStatusBreakdown,
    ContentSupportMetrics,
    CoverageMetrics,
    Delivery,
    DeliveryAssessment,
    FulfillmentStatus,
    InternalDeliveryState,
    Inventory,
    SourceScopeSupport,
    Summary,
    SummaryCounts,
    SummaryMetrics,
    SupplementPairingMetrics,
    VerificationPlan,
    VerificationRun,
)

_ALLOWED_SUMMARIZE_KWARGS: Final[frozenset[str]] = frozenset(
    {
        "parent_inventory",
        "parent_checks",
        "parent_answer_sha256",
        "answer_sha256",
    }
)


class SummarizeKwargs(TypedDict, total=False):
    """Optional parent-round inputs for §6.1 supplement pairing deltas."""

    parent_inventory: Inventory | None
    parent_checks: CheckResult | None
    parent_answer_sha256: str | None
    answer_sha256: str | None


@dataclass(slots=True)
class _ScopeCounts:
    completed: int = 0
    not_requested: int = 0
    out_of_scope: int = 0


@dataclass(slots=True)
class _SupportCounts:
    content_supported: int = 0
    traceable_supported: int = 0
    undisputed_supported: int = 0
    conflict: int = 0
    condition_diff: int = 0


@dataclass(slots=True)
class _StatusCounts:
    related_only: int = 0
    contradicted_only: int = 0
    unsupported: int = 0
    indeterminate: int = 0
    no_checkable: int = 0
    missed: int = 0
    failed: int = 0


@dataclass(slots=True)
class _ScopeSets:
    orig_sup: set[str] = field(default_factory=set)
    other_sup: set[str] = field(default_factory=set)
    supp_sup: set[str] = field(default_factory=set)


@dataclass(slots=True)
class _SupportTally:
    scope: _ScopeCounts = field(default_factory=_ScopeCounts)
    support: _SupportCounts = field(default_factory=_SupportCounts)
    statuses: _StatusCounts = field(default_factory=_StatusCounts)
    sets: _ScopeSets = field(default_factory=_ScopeSets)


def _is_traceable_row(row: ClaimEvidenceRow) -> bool:
    return bool(
        row.relation == "supports"
        and row.version
        and row.version_source
        and row.locator
        and row.locator != "unlocated"
    )


def _record_support_scopes(
    claim_id: str,
    rows: Sequence[ClaimEvidenceRow],
    selected_ids: frozenset[str],
    scope_sets: _ScopeSets,
) -> None:
    for row in rows:
        if row.relation != "supports":
            continue
        for assoc in row.associations:
            oid = assoc.occurrence_id
            if assoc.source_scope == "original_citation":
                if oid in selected_ids:
                    scope_sets.orig_sup.add(claim_id)
            elif oid is None or oid in selected_ids:
                if assoc.source_scope == "same_round_other":
                    scope_sets.other_sup.add(claim_id)
                elif assoc.source_scope == "supplement":
                    scope_sets.supp_sup.add(claim_id)


def _tally_support(
    claim: ClaimInventoryItem,
    rows: Sequence[ClaimEvidenceRow],
    aligned: AlignedRound,
    unverified_claims: frozenset[str],
    tally: _SupportTally,
) -> None:
    rels = {row.relation for row in rows}
    has_sup, has_con = "supports" in rels, "contradicts" in rels
    if claim.has_conflict:
        tally.support.conflict += 1
    elif has_sup and has_con:
        tally.support.condition_diff += 1
    if not has_sup:
        return
    missed, failed = aligned.task_flags.get(claim.claim_id, (False, False))
    has_gap = (
        claim.check_status != "complete"
        or claim.incomplete_reason is not None
        or claim.claim_id in unverified_claims
        or missed
        or failed
    )
    tally.support.content_supported += 1
    if any(_is_traceable_row(row) for row in rows):
        tally.support.traceable_supported += 1
    if not claim.has_conflict and not has_gap:
        tally.support.undisputed_supported += 1
    selected_ids = frozenset(
        occ.occurrence_id for occ in aligned.selected[claim.claim_id]
    )
    _record_support_scopes(claim.claim_id, rows, selected_ids, tally.sets)


def _tally_statuses(
    claim: ClaimInventoryItem,
    rows: Sequence[ClaimEvidenceRow],
    task_flags: tuple[bool, bool],
    statuses: _StatusCounts,
) -> None:
    rels = {row.relation for row in rows}
    has_sup, has_con = "supports" in rels, "contradicts" in rels
    has_rel, has_uns = "related_only" in rels, "unsupported" in rels
    if has_rel and not (has_sup or has_con or has_uns):
        statuses.related_only += 1
    if has_con and not has_sup:
        statuses.contradicted_only += 1
    if has_uns:
        statuses.unsupported += 1
    if claim.check_status in ("incomplete", "running") or (
        claim.check_status == "complete" and not rows
    ):
        statuses.indeterminate += 1
    missed, failed = task_flags
    if missed or (
        claim.check_status == "incomplete"
        and claim.incomplete_reason in MISSED_TASK_STATES
    ):
        statuses.missed += 1
    if failed or (
        claim.check_status == "incomplete"
        and claim.incomplete_reason not in MISSED_TASK_STATES
    ):
        statuses.failed += 1


def _tally_claim(
    claim: ClaimInventoryItem,
    aligned: AlignedRound,
    unverified_claims: frozenset[str],
    tally: _SupportTally,
) -> None:
    if not claim.in_target_scope:
        tally.scope.out_of_scope += 1
        return
    status_counter = {
        "complete": "completed",
        "not_requested": "not_requested",
    }.get(claim.check_status)
    if status_counter is not None:
        setattr(
            tally.scope,
            status_counter,
            getattr(tally.scope, status_counter) + 1,
        )
    elif claim.check_status == "no_checkable_material":
        tally.statuses.no_checkable += 1
    rows = aligned.rows_by_claim.get(claim.claim_id, ())
    _tally_support(claim, rows, aligned, unverified_claims, tally)
    _tally_statuses(
        claim,
        rows,
        aligned.task_flags.get(claim.claim_id, (False, False)),
        tally.statuses,
    )


def _summary_notes(
    inventory: Inventory,
    checks: CheckResult,
    target_claims: int,
    inaccessible_cits: int,
) -> tuple[str, ...]:
    notes: list[str] = []
    if inventory.inventory_status == "not_collected":
        notes.append("inventory_not_collected")
    elif inventory.inventory_status != "complete":
        notes.append("partial_inventory_ratios_withheld")
    elif target_claims == 0:
        notes.append("zero_target_claims_ratio_not_applicable")
    if checks.verification_status == "complete" and inaccessible_cits > 0:
        notes.append("original_citation_unverified_d32")
    return tuple(notes)


def _build_metrics(
    aligned: AlignedRound,
    cit_tally: CitationTally,
    sup_tally: _SupportTally,
    pairing: SupplementPairingMetrics | None,
) -> SummaryMetrics:
    target_claims = len(aligned.selected)
    inv_complete = aligned.inventory.inventory_status == "complete"
    cov_ratio, cov_status = compute_ratio(
        sup_tally.scope.completed,
        target_claims,
        inventory_complete=inv_complete,
    )
    cit_ratio, cit_status = compute_ratio(
        cit_tally.supported,
        cit_tally.denominator,
        inventory_complete=inv_complete,
    )
    sets = sup_tally.sets
    return SummaryMetrics(
        coverage=CoverageMetrics(
            target_claims=target_claims,
            completed_target_claims=sup_tally.scope.completed,
            coverage_ratio=cov_ratio,
            coverage_status=cov_status,
            uncited_claims_count=cit_tally.uncited_claims,
            not_requested_claims=sup_tally.scope.not_requested,
            out_of_scope_claims=sup_tally.scope.out_of_scope,
        ),
        citations=CitationMetrics(
            original_citation_denominator=cit_tally.denominator,
            original_citation_supported=cit_tally.supported,
            original_citation_ratio=cit_ratio,
            original_citation_status=cit_status,
            inaccessible_original_citations=cit_tally.inaccessible,
            contradicted_original_citations=cit_tally.contradicted,
            unverified_original_citations=cit_tally.unverified,
        ),
        support=ContentSupportMetrics(
            content_supported=sup_tally.support.content_supported,
            traceable_supported=sup_tally.support.traceable_supported,
            undisputed_supported=sup_tally.support.undisputed_supported,
            conflict_claims=sup_tally.support.conflict,
            condition_difference_claims=sup_tally.support.condition_diff,
        ),
        statuses=ClaimStatusBreakdown(
            related_only_claims=sup_tally.statuses.related_only,
            contradicted_only_claims=sup_tally.statuses.contradicted_only,
            unsupported_claims=sup_tally.statuses.unsupported,
            indeterminate_claims=sup_tally.statuses.indeterminate,
            no_checkable_material_claims=sup_tally.statuses.no_checkable,
            missed_claims=sup_tally.statuses.missed,
            failed_claims=sup_tally.statuses.failed,
        ),
        sources=SourceScopeSupport(
            original_citation_supported_claims=tuple(sorted(sets.orig_sup)),
            same_round_other_supported_claims=tuple(sorted(sets.other_sup)),
            supplement_supported_claims=tuple(sorted(sets.supp_sup)),
            same_round_other_new_claims=tuple(
                sorted(sets.other_sup - sets.orig_sup)
            ),
            supplement_new_claims=tuple(
                sorted(sets.supp_sup - sets.orig_sup - sets.other_sup)
            ),
        ),
        pairing=pairing,
    )


def summarize(
    inventory: Inventory,
    checks: CheckResult,
    **kwargs: Unpack[SummarizeKwargs],
) -> Summary:
    """Aggregate claim-verification counts, §6.1 metrics, and pairing delta.

    Accepts optional keyword arguments ``parent_inventory``, ``parent_checks``,
    ``parent_answer_sha256``, and ``answer_sha256``.
    """
    extra = set(kwargs) - _ALLOWED_SUMMARIZE_KWARGS
    if extra:
        raise TypeError(
            f"unexpected keyword argument(s): {', '.join(sorted(extra))}"
        )
    parent_inventory = kwargs.get("parent_inventory")
    parent_checks = kwargs.get("parent_checks")
    if (parent_inventory is None) != (parent_checks is None):
        raise ValueError(
            "parent_inventory and parent_checks must both be provided "
            "or both omitted"
        )
    aligned = align_round(inventory, checks)
    cit_tally = collect_citations(aligned)
    unverified_ids = frozenset(cit_tally.unverified_claim_ids)
    sup_tally = _SupportTally()
    for claim in aligned.claims:
        _tally_claim(claim, aligned, unverified_ids, sup_tally)
    pairing = (
        compute_pairing(
            aligned,
            unverified_ids,
            (parent_inventory, parent_checks),
            (
                kwargs.get("parent_answer_sha256"),
                kwargs.get("answer_sha256"),
            ),
        )
        if parent_inventory is not None and parent_checks is not None
        else None
    )
    inc_reason: str | None = None
    if inventory.inventory_status == "incomplete":
        inc_reason = (
            inventory.incomplete_reason
            or checks.incomplete_reason
            or "incomplete_inventory"
        )
    elif checks.verification_status == "incomplete":
        inc_reason = checks.incomplete_reason or "verification_incomplete"
    target_claims = len(aligned.selected)
    return Summary(
        inventory_status=inventory.inventory_status,
        verification_status=checks.verification_status,
        counts=SummaryCounts(
            claim_count=len(aligned.claims),
            row_count=len(checks.evidence_rows),
            in_scope_count=target_claims,
            completed_count=sup_tally.scope.completed,
            conflict_count=sup_tally.support.conflict,
            no_checkable_material_count=sup_tally.statuses.no_checkable,
            inaccessible_citation_count=cit_tally.inaccessible,
        ),
        incomplete_reason=inc_reason,
        notes=_summary_notes(
            inventory, checks, target_claims, cit_tally.inaccessible
        ),
        metrics=_build_metrics(aligned, cit_tally, sup_tally, pairing),
    )


def _preferred_delivery_state(run: VerificationRun) -> InternalDeliveryState:
    if run.delivery is not None and run.delivery.delivery_state == "reference":
        return "reference"
    return "inline"


def _delivery(
    run: VerificationRun,
    state: InternalDeliveryState,
    status: FulfillmentStatus,
    gap: str | None,
    flags: tuple[bool, bool, bool, int],
) -> Delivery:
    required, approved, use_reason, unverified = flags
    return Delivery(
        delivery_state=state,
        can_deliver_answer=(status != "incomplete"),
        degraded=(status == "degraded"),
        unavailable_reason=gap if use_reason else None,
        verification_id=run.verification_id,
        content_sha256=(
            run.answer.answer_sha256 if run.answer is not None else None
        ),
        assessment=DeliveryAssessment(
            status=status,
            verification_gap=gap,
            human_approved=approved,
            unverified_original_citation_count=unverified,
            required_verification=required,
        ),
    )


def _find_claim_gap(
    claim: ClaimInventoryItem, aligned: AlignedRound
) -> str | None:
    if claim.check_status != "complete":
        return claim.incomplete_reason or f"claim_{claim.check_status}"
    missed, failed = aligned.task_flags.get(claim.claim_id, (False, False))
    if failed:
        return "task_failed"
    if missed:
        return "task_unexecuted"
    for occ in aligned.selected[claim.claim_id]:
        for cit in occ.original_citations:
            if cit.accessibility in ("transient_failure", "unattempted"):
                return (
                    cit.inaccessible_reason or f"citation_{cit.accessibility}"
                )
    return None


def _find_verification_gap(
    aligned: AlignedRound, checks: CheckResult
) -> str | None:
    if checks.verification_status == "running":
        return "verification_running"
    in_scope = [c for c in aligned.claims if c.in_target_scope]
    if any(c.check_status == "no_checkable_material" for c in in_scope):
        return checks.incomplete_reason or "no_checkable_material"
    if checks.verification_status == "incomplete":
        return checks.incomplete_reason or "verification_incomplete"
    for claim in in_scope:
        gap = _find_claim_gap(claim, aligned)
        if gap is not None:
            return gap
    return None


def _assess_checked_delivery(
    run: VerificationRun,
    inventory: Inventory,
    checks: CheckResult,
    required: bool,
    human_approved: bool,
) -> Delivery:
    aligned = align_round(inventory, checks)
    unverified = collect_citations(aligned).unverified
    state = _preferred_delivery_state(run)
    if checks.verification_status == "not_requested":
        st: FulfillmentStatus = "incomplete" if required else "complete"
        gap: str | None = "verification_not_requested" if required else None
        out_state: InternalDeliveryState = "unavailable" if required else state
        return _delivery(
            run,
            out_state,
            st,
            gap,
            (required, human_approved, required, unverified),
        )
    gap = _find_verification_gap(aligned, checks)
    if gap is not None:
        st = "incomplete" if required else "degraded"
        return _delivery(
            run,
            state,
            st,
            gap,
            (required, human_approved, required, unverified),
        )
    v_gap = "original_citation_unverified" if unverified > 0 else None
    return _delivery(
        run,
        state,
        "complete",
        v_gap,
        (required, human_approved, False, unverified),
    )


def assess_delivery(
    plan: VerificationPlan,
    run: VerificationRun,
    retrievable: bool,
    *,
    human_approved: bool = False,
) -> Delivery:
    """Evaluate delivery fulfillment independently of evidence polarity."""
    if (
        plan.lock.request_signature != run.plan.lock.request_signature
        or plan.lock.verification_required
        != run.plan.lock.verification_required
    ):
        raise ValueError("plan does not match locked run.plan commitment")
    req = plan.verification_required
    if not retrievable:
        return _delivery(
            run,
            "unavailable",
            "incomplete",
            "result_not_retrievable",
            (req, human_approved, True, 0),
        )
    if run.answer is None:
        return _delivery(
            run,
            "unavailable",
            "incomplete",
            "answer_missing",
            (req, human_approved, True, 0),
        )
    inventory = run.inventory
    if inventory is None or inventory.inventory_status != "complete":
        gap = (
            "inventory_not_collected"
            if inventory is None
            or inventory.inventory_status == "not_collected"
            else (inventory.incomplete_reason or "incomplete_inventory")
        )
        return _delivery(
            run,
            "unavailable",
            "incomplete",
            gap,
            (req, human_approved, True, 0),
        )
    if run.checks is None:
        st: FulfillmentStatus = "incomplete" if req else "degraded"
        return _delivery(
            run,
            "unavailable",
            st,
            "verification_missing",
            (req, human_approved, True, 0),
        )
    return _assess_checked_delivery(
        run, inventory, run.checks, req, human_approved
    )
