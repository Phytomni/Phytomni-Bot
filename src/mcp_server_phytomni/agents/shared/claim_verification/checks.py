# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Check original citations and screen all authorized literature (C3)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, TypedDict, Unpack

from ....contracts.claim_evidence import (
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    EvidenceRelation,
    OriginalCitationCheck,
    SourceScope,
    VersionSource,
)
from ._check_types import (
    CheckAccounting,
    CheckBatchRecord,
    CheckExecutionOptions,
    CheckTaskDetail,
    CheckTaskRecord,
    PassageContext,
    VerificationTaskInput,
    VerificationTaskMeta,
)
from ._checks_exec import (
    BatchAnomalyLog,
    CitationPlan,
    EvidenceVerifier,
    RunContext,
    RunDeps,
    TaskOutcome,
    collect_other_passages,
    execute_all_batches,
    load_handle,
)
from ._checks_support import (
    ValidatedVerdictData,
    default_verify_batch,
    order_claims_by_priority,
    screen_passages_for_claim,
)
from .materials import MaterialAccess
from .types import (
    CheckResult,
    Corpus,
    InternalVerificationStatus,
    Inventory,
    MaterialRecord,
    VerificationPlan,
)


class CheckClaimsKwargs(TypedDict, total=False):
    """Optional keyword collaborators and controls for ``check_claims``."""

    access: MaterialAccess | None
    verifier: EvidenceVerifier | None
    options: CheckExecutionOptions | None


_ALLOWED_CHECK_KWARGS = frozenset({"access", "verifier", "options"})


@dataclass(frozen=True, slots=True)
class _CitationTarget:
    claim: ClaimInventoryItem
    occ: ClaimOccurrence
    cit: OriginalCitationCheck
    record: MaterialRecord


@dataclass(slots=True)
class _RowAccumulator:
    claim_id: str
    text: str
    target: tuple[str, str | None, str]
    version_meta: tuple[VersionSource | None, int | None]
    relation: EvidenceRelation
    display: tuple[str | None, str | None] = (None, None)
    flags_and_assocs: tuple[bool, set[tuple[str | None, SourceScope]]] = field(
        default_factory=lambda: (False, set())
    )


@dataclass(slots=True)
class _ClaimAssembly:
    claim: ClaimInventoryItem
    selected_occs: tuple[ClaimOccurrence, ...]
    has_other_search: bool
    passage_meta: Mapping[tuple[str, str | None, str], PassageContext]
    rows: dict[tuple[str, str, str | None, str], _RowAccumulator] = field(
        default_factory=dict
    )
    failures: list[str] = field(default_factory=list)
    extra: tuple[
        list[OriginalCitationCheck],
        dict[tuple[str, str, str], OriginalCitationCheck],
        set[str],
    ] = field(default_factory=lambda: ([], {}, set()))


def _selected_occurrences_for(
    claim: ClaimInventoryItem, selected_set: frozenset[str]
) -> tuple[ClaimOccurrence, ...]:
    if not selected_set:
        return claim.occurrences
    matched = tuple(
        occ for occ in claim.occurrences if occ.occurrence_id in selected_set
    )
    if not matched:
        raise ValueError(
            f"in_scope claim {claim.claim_id} has no selected occurrences"
        )
    return matched


def _match_citation_record(
    citation: OriginalCitationCheck, corpus: Corpus
) -> tuple[MaterialRecord | None, str | None]:
    by_doc = [
        rec for rec in corpus.records if rec.entry.doc_id == citation.doc_id
    ]
    if not by_doc:
        return None, "citation_not_in_corpus"
    if citation.version is not None:
        exact = [
            rec for rec in by_doc if rec.entry.version == citation.version
        ]
        return (
            (exact[0], None) if len(exact) == 1 else (None, "version_mismatch")
        )
    for mapping in corpus.citation_mappings:
        if (
            mapping.citation_ref == citation.citation_ref
            and mapping.doc_id == citation.doc_id
            and mapping.ambiguous
        ):
            return None, "ambiguous_citation_version"
    if len(by_doc) > 1:
        return None, "ambiguous_citation_version"
    return by_doc[0], None


def _schedule_citation(
    claim: ClaimInventoryItem,
    occ: ClaimOccurrence,
    cit: OriginalCitationCheck,
    ctx: RunContext,
) -> None:
    record, err = _match_citation_record(cit, ctx.corpus)
    if record is None:
        ctx.schedule.citation_plans.append(
            CitationPlan(
                claim.claim_id,
                occ.occurrence_id,
                cit,
                None,
                "transient_failure",
                (err, 1, ()),
            )
        )
        return
    passages: list[PassageContext] = []
    inacc: list[str] = []
    trans: list[str] = []
    attempts = 0
    for handle in record.channel_handles:
        loaded = load_handle(record, handle, ctx)
        attempts = max(attempts, loaded.attempts)
        if loaded.state == "accessible":
            passages.extend(loaded.passages)
        elif loaded.state == "inaccessible" and loaded.reason:
            inacc.append(loaded.reason)
        elif loaded.state == "transient_failure" and loaded.reason:
            trans.append(loaded.reason)
    if trans:
        ctx.schedule.citation_plans.append(
            CitationPlan(
                claim.claim_id,
                occ.occurrence_id,
                cit,
                record,
                "transient_failure",
                (trans[0], attempts, ()),
            )
        )
        return
    if not passages:
        reason = inacc[0] if inacc else "no_handles"
        ctx.schedule.citation_plans.append(
            CitationPlan(
                claim.claim_id,
                occ.occurrence_id,
                cit,
                record,
                "inaccessible",
                (reason, max(attempts, 1), ()),
            )
        )
        return
    _enqueue_citation_windows(
        _CitationTarget(claim, occ, cit, record),
        passages,
        max(attempts, 1),
        ctx,
    )


def _enqueue_citation_windows(
    target: _CitationTarget,
    passages: Sequence[PassageContext],
    attempts: int,
    ctx: RunContext,
) -> None:
    win = ctx.options.passages_per_task
    task_ids: list[str] = []
    for start in range(0, len(passages), win):
        tid = f"task-{len(ctx.schedule.tasks) + 1:05d}"
        task_ids.append(tid)
        ctx.schedule.tasks.append(
            VerificationTaskInput(
                task_id=tid,
                claim_id=target.claim.claim_id,
                claim_text=target.claim.text,
                task_kind="original_citation",
                source_scope="original_citation",
                passages=tuple(passages[slice(start, start + win)]),
                meta=VerificationTaskMeta(
                    qualifiers=target.claim.qualifiers,
                    occurrence_id=target.occ.occurrence_id,
                    occurrence_quote=target.occ.quote,
                    occurrence_context=target.occ.context,
                    citation_ref=target.cit.citation_ref,
                    doc_id=target.record.entry.doc_id,
                    version=target.record.entry.version,
                ),
            )
        )
    ctx.schedule.citation_plans.append(
        CitationPlan(
            target.claim.claim_id,
            target.occ.occurrence_id,
            target.cit,
            target.record,
            "scheduled",
            (None, attempts, tuple(task_ids)),
        )
    )


def _schedule_other_for_claim(
    claim: ClaimInventoryItem,
    selected_occs: tuple[ClaimOccurrence, ...],
    cited_by_occ: Mapping[str, set[tuple[str, str | None]]],
    ctx: RunContext,
) -> bool:
    eligible = [
        passage
        for passage in ctx.other.passages
        if any(
            (passage.doc_id, passage.version)
            not in cited_by_occ[occ.occurrence_id]
            for occ in selected_occs
        )
    ]
    for passage in screen_passages_for_claim(
        claim.text, claim.qualifiers, eligible
    ):
        uncited = tuple(
            occ.occurrence_id
            for occ in selected_occs
            if (passage.doc_id, passage.version)
            not in cited_by_occ[occ.occurrence_id]
        )
        tid = f"task-{len(ctx.schedule.tasks) + 1:05d}"
        ctx.schedule.task_other_occs[tid] = uncited
        ctx.schedule.tasks.append(
            VerificationTaskInput(
                task_id=tid,
                claim_id=claim.claim_id,
                claim_text=claim.text,
                task_kind="screened_passage",
                source_scope="same_round_other",
                passages=(passage,),
                meta=VerificationTaskMeta(
                    qualifiers=claim.qualifiers,
                    occurrence_id=uncited[0] if len(uncited) == 1 else None,
                    occurrence_quote=None,
                    occurrence_context=None,
                    citation_ref=None,
                    doc_id=passage.doc_id,
                    version=passage.version,
                ),
            )
        )
    return bool(eligible)


def _schedule_claim_tasks(
    ordered_claims: Sequence[ClaimInventoryItem],
    selected_set: frozenset[str],
    ctx: RunContext,
) -> tuple[dict[str, tuple[ClaimOccurrence, ...]], set[str]]:
    selected_by_claim: dict[str, tuple[ClaimOccurrence, ...]] = {}
    has_other_search: set[str] = set()
    for claim in ordered_claims:
        selected_occs = _selected_occurrences_for(claim, selected_set)
        selected_by_claim[claim.claim_id] = selected_occs
        cited_by_occ: dict[str, set[tuple[str, str | None]]] = {}
        for occ in selected_occs:
            occ_keys: set[tuple[str, str | None]] = set()
            for cit in occ.original_citations:
                _schedule_citation(claim, occ, cit, ctx)
                rec, _ = _match_citation_record(cit, ctx.corpus)
                occ_keys.add(
                    (rec.entry.doc_id, rec.entry.version)
                    if rec is not None
                    else (cit.doc_id, cit.version)
                )
            cited_by_occ[occ.occurrence_id] = occ_keys
        if _schedule_other_for_claim(claim, selected_occs, cited_by_occ, ctx):
            has_other_search.add(claim.claim_id)
    return selected_by_claim, has_other_search


def _merge_citation_relation(
    relations: Sequence[EvidenceRelation],
) -> Literal["supports", "contradicts", "related_only"] | None:
    rel_set = set(relations)
    if "contradicts" in rel_set:
        return "contradicts"
    if "supports" in rel_set:
        return "supports"
    if "related_only" in rel_set:
        return "related_only"
    return None


def _add_row_candidate(
    state: _ClaimAssembly,
    verdict: ValidatedVerdictData,
    associations: Sequence[tuple[str | None, SourceScope]],
) -> str | None:
    if verdict.relation == "none":
        return None
    rel: EvidenceRelation = verdict.relation
    pkey = (verdict.doc_id, verdict.version, verdict.locator)
    passage = state.passage_meta[pkey]
    vmeta = (passage.version_source, passage.version_byte_length)
    rkey = (state.claim.claim_id, *pkey)
    prev = state.rows.get(rkey)
    if prev is None:
        state.rows[rkey] = _RowAccumulator(
            claim_id=state.claim.claim_id,
            text=state.claim.text,
            target=pkey,
            version_meta=vmeta,
            relation=rel,
            display=(verdict.snippet, verdict.doc_title),
            flags_and_assocs=(verdict.comparable, set(associations)),
        )
        return None
    if prev.relation != rel:
        state.rows.pop(rkey)
        return "conflicting_duplicate_relation"
    if prev.version_meta != vmeta:
        return "conflicting_version_metadata"
    prev_comp, prev_assocs = prev.flags_and_assocs
    prev_assocs.update(associations)
    prev.display = (
        prev.display[0] if prev.display[0] is not None else verdict.snippet,
        prev.display[1] if prev.display[1] is not None else verdict.doc_title,
    )
    prev.flags_and_assocs = (prev_comp or verdict.comparable, prev_assocs)
    return None


def _citation_version_fields(
    cplan: CitationPlan,
) -> tuple[str | None, VersionSource | None, int | None]:
    rec = cplan.record
    if rec is not None:
        return (
            rec.entry.version,
            rec.entry.version_source,
            rec.entry.version_byte_length,
        )
    cit = cplan.citation
    return cit.version, cit.version_source, cit.version_byte_length


def _resolve_citation_plan(
    cplan: CitationPlan,
    outcomes_by_id: Mapping[str, TaskOutcome],
    state: _ClaimAssembly,
    ctx: RunContext,
) -> tuple[OriginalCitationCheck, int]:
    ver, vsrc, vlen = _citation_version_fields(cplan)
    cit = cplan.citation
    if cplan.outcome_state != "scheduled":
        if cplan.outcome_state == "transient_failure":
            state.failures.append(cplan.reason or "transient_failure")
        return (
            OriginalCitationCheck(
                citation_ref=cit.citation_ref,
                doc_id=cit.doc_id,
                version=ver,
                version_source=vsrc,
                version_byte_length=vlen,
                accessibility=cplan.outcome_state,
                inaccessible_reason=cplan.reason or cplan.outcome_state,
                relation=None,
            ),
            0,
        )
    rels: list[EvidenceRelation] = []
    cit_fail: str | None = None
    checked = 0
    for tid in cplan.task_ids:
        outcome = outcomes_by_id[tid]
        if outcome.state != "completed":
            cit_fail = cit_fail or outcome.reason or outcome.state
            continue
        for vdata in outcome.verdicts:
            checked += 1
            if vdata.relation == "none":
                continue
            rels.append(vdata.relation)
            err = _add_row_candidate(
                state, vdata, [(cplan.occurrence_id, "original_citation")]
            )
            if err is not None:
                state.failures.append(err)
                ctx.anomalies.append(err)
    if cit_fail is not None:
        state.failures.append(cit_fail)
        return (
            OriginalCitationCheck(
                citation_ref=cit.citation_ref,
                doc_id=cit.doc_id,
                version=ver,
                version_source=vsrc,
                version_byte_length=vlen,
                accessibility="transient_failure",
                inaccessible_reason=cit_fail,
                relation=None,
            ),
            checked,
        )
    state.extra[2].add(cplan.occurrence_id)
    return (
        OriginalCitationCheck(
            citation_ref=cit.citation_ref,
            doc_id=cit.doc_id,
            version=ver,
            version_source=vsrc,
            version_byte_length=vlen,
            accessibility="accessible",
            inaccessible_reason=None,
            relation=_merge_citation_relation(rels),
        ),
        checked,
    )


def _apply_other_tasks(
    other_tasks: Sequence[VerificationTaskInput],
    outcomes_by_id: Mapping[str, TaskOutcome],
    state: _ClaimAssembly,
    ctx: RunContext,
) -> int:
    if ctx.other.has_error:
        state.failures.append(
            ctx.other.error_reason or "material_access_unavailable"
        )
    checked = 0
    for task in other_tasks:
        outcome = outcomes_by_id[task.task_id]
        if outcome.state != "completed":
            state.failures.append(outcome.reason or outcome.state)
            continue
        uncited = ctx.schedule.task_other_occs.get(task.task_id, ())
        assocs: list[tuple[str | None, SourceScope]] = (
            [(oid, "same_round_other") for oid in uncited]
            if uncited
            else [(None, "same_round_other")]
        )
        for vdata in outcome.verdicts:
            checked += 1
            err = _add_row_candidate(state, vdata, assocs)
            if err is not None:
                state.failures.append(err)
                ctx.anomalies.append(err)
    return checked


def _build_evidence_rows(state: _ClaimAssembly) -> list[ClaimEvidenceRow]:
    return [
        ClaimEvidenceRow(
            claim_id=acc.claim_id,
            text=acc.text,
            doc_id=acc.target[0],
            version=acc.target[1],
            version_source=acc.version_meta[0],
            version_byte_length=acc.version_meta[1],
            locator=acc.target[2],
            relation=acc.relation,
            snippet=acc.display[0],
            doc_title=acc.display[1],
            verification_origin="auto_suggested",
            associations=tuple(
                EvidenceAssociation(occurrence_id=oid, source_scope=scope)
                for oid, scope in sorted(
                    acc.flags_and_assocs[1],
                    key=lambda pair: (pair[0] or "", pair[1]),
                )
            ),
        )
        for acc in state.rows.values()
    ]


def _make_unsupported_row(state: _ClaimAssembly) -> ClaimEvidenceRow:
    accessible_occs = state.extra[2]
    assocs: list[EvidenceAssociation] = []
    for occ in state.selected_occs:
        if occ.occurrence_id in accessible_occs:
            assocs.append(
                EvidenceAssociation(
                    occurrence_id=occ.occurrence_id,
                    source_scope="original_citation",
                )
            )
        if state.has_other_search:
            assocs.append(
                EvidenceAssociation(
                    occurrence_id=occ.occurrence_id,
                    source_scope="same_round_other",
                )
            )
    return ClaimEvidenceRow(
        claim_id=state.claim.claim_id,
        text=state.claim.text,
        doc_id=None,
        version=None,
        version_source=None,
        version_byte_length=None,
        locator=None,
        relation="unsupported",
        snippet=None,
        doc_title=None,
        verification_origin="auto_suggested",
        associations=tuple(assocs),
    )


def _update_claim_occurrences(
    claim: ClaimInventoryItem,
    resolved_cits: Mapping[tuple[str, str, str], OriginalCitationCheck],
) -> tuple[ClaimOccurrence, ...]:
    return tuple(
        occ.model_copy(
            update={
                "original_citations": tuple(
                    resolved_cits.get(
                        (occ.occurrence_id, cit.citation_ref, cit.doc_id), cit
                    )
                    for cit in occ.original_citations
                )
            }
        )
        for occ in claim.occurrences
    )


def _no_checkable_outcome(
    state: _ClaimAssembly,
    new_occs: tuple[ClaimOccurrence, ...],
    corpus: Corpus,
) -> ClaimInventoryItem:
    has_db = any(
        rec.entry.material_type == "database_annotation"
        for rec in corpus.records
    )
    reason = "database_annotation_only" if has_db else "no_checkable_material"
    return state.claim.model_copy(
        update={
            "check_status": "no_checkable_material",
            "has_conflict": False,
            "incomplete_reason": reason,
            "occurrences": new_occs,
        }
    )


def _build_final_claim_rows(
    state: _ClaimAssembly, checked: int
) -> tuple[
    list[ClaimEvidenceRow], Literal["complete", "incomplete"], bool, str | None
]:
    rows = _build_evidence_rows(state)
    has_conflict = any(
        a.relation == "supports" and a.flags_and_assocs[0]
        for a in state.rows.values()
    ) and any(
        a.relation == "contradicts" and a.flags_and_assocs[0]
        for a in state.rows.values()
    )
    status: Literal["complete", "incomplete"] = (
        "incomplete" if state.failures else "complete"
    )
    inc_reason: str | None = state.failures[0] if state.failures else None
    if (
        not state.failures
        and not rows
        and (checked > 0 or state.has_other_search)
    ):
        rows.append(_make_unsupported_row(state))
    return rows, status, has_conflict, inc_reason


def _finalize_claim(
    state: _ClaimAssembly,
    cit_plans: Sequence[CitationPlan],
    other_tasks: Sequence[VerificationTaskInput],
    outcomes_by_id: Mapping[str, TaskOutcome],
    ctx: RunContext,
) -> tuple[
    ClaimInventoryItem, list[ClaimEvidenceRow], list[OriginalCitationCheck]
]:
    checked = _apply_other_tasks(other_tasks, outcomes_by_id, state, ctx)
    for cplan in cit_plans:
        checked_cit, count = _resolve_citation_plan(
            cplan, outcomes_by_id, state, ctx
        )
        checked += count
        state.extra[0].append(checked_cit)
        state.extra[1][
            (
                cplan.occurrence_id,
                cplan.citation.citation_ref,
                cplan.citation.doc_id,
            )
        ] = checked_cit
    new_occs = _update_claim_occurrences(state.claim, state.extra[1])
    if (
        not cit_plans
        and not state.has_other_search
        and not ctx.other.has_error
    ):
        return (
            _no_checkable_outcome(state, new_occs, ctx.corpus),
            [],
            state.extra[0],
        )
    rows, status, has_conflict, inc_reason = _build_final_claim_rows(
        state, checked
    )
    return (
        state.claim.model_copy(
            update={
                "check_status": status,
                "has_conflict": has_conflict,
                "incomplete_reason": inc_reason,
                "occurrences": new_occs,
            }
        ),
        rows,
        state.extra[0],
    )


def _build_task_records(
    ctx: RunContext, outcomes_by_id: Mapping[str, TaskOutcome]
) -> tuple[tuple[CheckTaskRecord, ...], int]:
    records: list[CheckTaskRecord] = []
    for task in ctx.schedule.tasks:
        out = outcomes_by_id[task.task_id]
        loc = task.passages[0].locator if len(task.passages) == 1 else None
        rel: EvidenceRelation | None = None
        if out.state == "completed" and len(out.verdicts) == 1:
            single = out.verdicts[0].relation
            rel = None if single == "none" else single
        records.append(
            CheckTaskRecord(
                task_id=task.task_id,
                batch_id=out.batch_id,
                claim_id=task.claim_id,
                task_kind=task.task_kind,
                state=out.state,
                attempts=out.attempts,
                detail=CheckTaskDetail(
                    target=(task.doc_id, task.version, loc),
                    occurrence_id=task.occurrence_id,
                    source_scope=task.source_scope,
                    citation_ref=task.citation_ref,
                    relation=rel,
                    reason=out.reason,
                    response_counts=(
                        out.duplicate_count,
                        ctx.late_hits.get(task.task_id, 0),
                        out.missing_count,
                    ),
                ),
            )
        )
    inacc = 0
    for cplan in ctx.schedule.citation_plans:
        if cplan.outcome_state != "inaccessible":
            continue
        inacc += 1
        rec = cplan.record
        ver = rec.entry.version if rec is not None else cplan.citation.version
        records.append(
            CheckTaskRecord(
                task_id=f"cit-inacc-{inacc:04d}",
                batch_id="access-check",
                claim_id=cplan.claim_id,
                task_kind="original_citation",
                state="inaccessible",
                attempts=cplan.attempts,
                detail=CheckTaskDetail(
                    target=(cplan.citation.doc_id, ver, None),
                    occurrence_id=cplan.occurrence_id,
                    source_scope="original_citation",
                    citation_ref=cplan.citation.citation_ref,
                    reason=cplan.reason,
                ),
            )
        )
    return tuple(records), inacc


def _overall_status(
    inventory: Inventory,
    in_scope_outcomes: Sequence[ClaimInventoryItem],
    ctx: RunContext,
) -> tuple[InternalVerificationStatus, str | None]:
    if ctx.is_cancelled():
        return "incomplete", "cancelled"
    for item in in_scope_outcomes:
        if item.check_status == "incomplete":
            return "incomplete", item.incomplete_reason
    if any(
        item.check_status == "no_checkable_material"
        for item in in_scope_outcomes
    ):
        return "incomplete", "no_checkable_material"
    if inventory.inventory_status == "incomplete":
        return "incomplete", inventory.incomplete_reason
    return "complete", None


def _passage_meta_for_claim(
    claim_id: str, ctx: RunContext
) -> dict[tuple[str, str | None, str], PassageContext]:
    return {
        (p.doc_id, p.version, p.locator): p
        for task in ctx.schedule.tasks
        if task.claim_id == claim_id
        for p in task.passages
    }


def _group_claim_work(
    ctx: RunContext,
) -> tuple[
    dict[str, list[CitationPlan]],
    dict[str, list[VerificationTaskInput]],
]:
    cit_map: dict[str, list[CitationPlan]] = {}
    for cplan in ctx.schedule.citation_plans:
        cit_map.setdefault(cplan.claim_id, []).append(cplan)
    other_map: dict[str, list[VerificationTaskInput]] = {}
    for task in ctx.schedule.tasks:
        if task.task_kind == "screened_passage":
            other_map.setdefault(task.claim_id, []).append(task)
    return cit_map, other_map


def _assemble_all_claims(
    ordered: Sequence[ClaimInventoryItem],
    selected_by_claim: Mapping[str, tuple[ClaimOccurrence, ...]],
    has_other: set[str],
    outcomes_by_id: Mapping[str, TaskOutcome],
    ctx: RunContext,
) -> tuple[
    dict[str, ClaimInventoryItem],
    list[ClaimEvidenceRow],
    list[OriginalCitationCheck],
]:
    cit_map, other_map = _group_claim_work(ctx)
    updated: dict[str, ClaimInventoryItem] = {}
    all_rows: list[ClaimEvidenceRow] = []
    all_attempts: list[OriginalCitationCheck] = []
    for claim in ordered:
        assembly = _ClaimAssembly(
            claim,
            selected_by_claim[claim.claim_id],
            claim.claim_id in has_other,
            _passage_meta_for_claim(claim.claim_id, ctx),
        )
        u_claim, c_rows, c_attempts = _finalize_claim(
            assembly,
            cit_map.get(claim.claim_id, ()),
            other_map.get(claim.claim_id, ()),
            outcomes_by_id,
            ctx,
        )
        updated[claim.claim_id] = u_claim
        all_rows.extend(c_rows)
        all_attempts.extend(c_attempts)
    return updated, all_rows, all_attempts


def _empty_scope_result(
    inventory: Inventory,
    priority_order: tuple[str, ...],
    screened_count: int,
) -> CheckResult:
    v_status: InternalVerificationStatus = (
        "incomplete"
        if inventory.inventory_status == "incomplete"
        else "complete"
    )
    return CheckResult(
        claim_outcomes=inventory.claims,
        verification_status=v_status,
        incomplete_reason=(
            inventory.incomplete_reason if v_status == "incomplete" else None
        ),
        accounting=CheckAccounting(
            priority_order=priority_order,
            screened_segment_count=screened_count,
        ),
    )


def _build_run_context(
    corpus: Corpus, kwargs: CheckClaimsKwargs
) -> RunContext:
    extra = set(kwargs) - _ALLOWED_CHECK_KWARGS
    if extra:
        raise TypeError(
            f"unexpected keyword argument(s): {', '.join(sorted(extra))}"
        )
    options = kwargs.get("options")
    verifier = kwargs.get("verifier")
    cfg = options if options is not None else CheckExecutionOptions()
    active_verifier = (
        verifier if verifier is not None else default_verify_batch
    )
    return RunContext(
        RunDeps(corpus, kwargs.get("access"), active_verifier, cfg)
    )


def _outcome_totals(
    outcomes_by_id: Mapping[str, TaskOutcome], task_count: int, inacc: int
) -> tuple[int, int, int, int]:
    completed = sum(
        1 for o in outcomes_by_id.values() if o.state == "completed"
    )
    failed = sum(
        1
        for o in outcomes_by_id.values()
        if o.state in ("timed_out", "transient_failure", "invalid_response")
    )
    return (task_count, completed, inacc, failed)


def _build_check_result(
    inventory: Inventory,
    ordered: Sequence[ClaimInventoryItem],
    execution: tuple[
        tuple[CheckBatchRecord, ...],
        dict[str, TaskOutcome],
        BatchAnomalyLog,
    ],
    assembled: tuple[
        dict[str, ClaimInventoryItem],
        list[ClaimEvidenceRow],
        list[OriginalCitationCheck],
    ],
    ctx: RunContext,
) -> CheckResult:
    task_records, inacc = _build_task_records(ctx, execution[1])
    execution[2].anomalies.extend(ctx.anomalies)
    overall_status, overall_reason = _overall_status(
        inventory, [assembled[0][c.claim_id] for c in ordered], ctx
    )
    return CheckResult(
        claim_outcomes=tuple(
            assembled[0].get(c.claim_id, c) for c in inventory.claims
        ),
        evidence_rows=tuple(assembled[1]),
        citation_attempts=tuple(assembled[2]),
        verification_status=overall_status,
        incomplete_reason=overall_reason,
        accounting=CheckAccounting(
            totals=_outcome_totals(
                execution[1], len(ctx.schedule.tasks), inacc
            ),
            response_counts=execution[2].freeze(),
            priority_order=tuple(c.claim_id for c in ordered),
            screened_segment_count=len(ctx.other.passages),
            batches=execution[0],
            task_records=task_records,
            anomalies=tuple(execution[2].anomalies),
        ),
    )


async def check_claims(
    inventory: Inventory,
    corpus: Corpus,
    plan: VerificationPlan,
    **kwargs: Unpack[CheckClaimsKwargs],
) -> CheckResult:
    """Check original citations and screen all authorized literature.

    Accepts optional keyword arguments ``access`` (``MaterialAccess | None``),
    ``verifier`` (``EvidenceVerifier | None``), and ``options``
    (``CheckExecutionOptions | None``). Runs every in-scope claim in D07
    priority order with no claim-count, call-budget, or front-8-segment caps.
    Confirmed access denials follow D32; transient errors, cancellations, and
    invalid verifier outputs fail closed without falling back to ``supports``
    or synthesizing ``unsupported``.
    """
    del plan
    if inventory.inventory_status == "not_collected":
        return CheckResult(verification_status="not_requested")
    ctx = _build_run_context(corpus, kwargs)
    collect_other_passages(ctx)
    ordered = order_claims_by_priority(inventory.in_scope_claims)
    if not ordered:
        return _empty_scope_result(inventory, (), len(ctx.other.passages))
    selected_by_claim, has_other = _schedule_claim_tasks(
        ordered, frozenset(inventory.selected_occurrence_ids), ctx
    )
    execution = await execute_all_batches(ctx)
    assembled = _assemble_all_claims(
        ordered, selected_by_claim, has_other, execution[1], ctx
    )
    return _build_check_result(inventory, ordered, execution, assembled, ctx)
