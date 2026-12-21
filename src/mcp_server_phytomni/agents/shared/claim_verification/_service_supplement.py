# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal authorization, binding, and deduplication helpers (C3)."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ....contracts.claim_evidence import (
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    ParentClaimBinding,
)
from ._check_types import MaterialInaccessibleError
from ._outcomes_round import check_binding_drift
from .inventory import select_occurrence_ids
from .materials import MaterialAccess, classify_doc_identity
from .types import (
    AccessContext,
    ChannelMaterialHandle,
    CheckResult,
    Corpus,
    DuplicateEvidenceRecord,
    VerificationPlan,
    VerificationRun,
)

type SupplementRetriever = Callable[
    [
        VerificationRun,
        Sequence[ClaimInventoryItem],
        VerificationPlan,
        AccessContext | None,
    ],
    Awaitable[Sequence[Mapping[str, Any]]],
]


@dataclass(frozen=True, slots=True)
class BindingCheckResult:
    """Validated and isolated supplement claim bindings."""

    valid_claims: tuple[ClaimInventoryItem, ...]
    all_claims: tuple[ClaimInventoryItem, ...]
    rejected_reasons: tuple[tuple[str, str], ...]
    selected_occurrence_ids: tuple[str, ...]
    has_duplicate_occ_ids: bool


def validate_parent_run(parent_run: VerificationRun) -> None:
    """Validate that ``parent_run`` can serve as an immutable parent."""
    if parent_run.record_kind != "initial":
        raise ValueError("supplement parent_run must have record_kind initial")
    if not parent_run.verification_id:
        raise ValueError("supplement parent_run requires verification_id")
    if (
        parent_run.answer is None
        or parent_run.inventory is None
        or parent_run.checks is None
    ):
        raise ValueError(
            "supplement parent_run requires answer, inventory, and checks"
        )


def check_supplement_authorization(
    parent_run: VerificationRun,
    plan: VerificationPlan,
    caller_access: AccessContext | None,
    *,
    protocol_approved: bool,
) -> tuple[bool, str | None, AccessContext | None]:
    """Check owner/tenant ownership and explicit supplement authorization."""
    parent_scope = (
        parent_run.corpus.access_scope
        if parent_run.corpus is not None
        else None
    )
    if caller_access is None:
        return False, "supplement_not_authorized", None
    if not isinstance(caller_access, AccessContext):
        raise TypeError("access_context must be an AccessContext or None")
    if parent_scope is not None and (
        caller_access.owner_id != parent_scope.owner_id
        or caller_access.tenant_id != parent_scope.tenant_id
    ):
        return False, "supplement_caller_unauthorized", caller_access
    reason: str | None = None
    if not caller_access.supplement_authorized or (
        not protocol_approved
        and plan.supplement_requested
        and not plan.supplement_authorized
    ):
        reason = "supplement_not_authorized"
    elif not protocol_approved and not plan.supplement_requested:
        reason = "supplement_not_requested"
    return (reason is None), reason, caller_access


def _selected_parent_occs(
    claim: ClaimInventoryItem, selected_set: frozenset[str]
) -> tuple[ClaimOccurrence, ...]:
    if not selected_set:
        return claim.occurrences
    return tuple(
        occ for occ in claim.occurrences if occ.occurrence_id in selected_set
    )


def _make_supplement_claim_id(parent_claim_id: str) -> str:
    candidate = f"supp-{parent_claim_id}"
    if len(candidate) <= 128:
        return candidate
    digest = hashlib.sha256(parent_claim_id.encode("utf-8")).hexdigest()[:12]
    keep = 128 - len("supp-") - 1 - len(digest)
    return f"supp-{parent_claim_id[:keep]}-{digest}"


def _clone_bound_claim(
    p_claim: ClaimInventoryItem,
    p_occs: tuple[ClaimOccurrence, ...],
    digest: str,
) -> ClaimInventoryItem:
    supp_occs = tuple(
        occ.model_copy(
            update={"candidate_locators": (), "original_citations": ()}
        )
        for occ in p_occs
    )
    return p_claim.model_copy(
        update={
            "claim_id": _make_supplement_claim_id(p_claim.claim_id),
            "check_status": "not_requested",
            "has_conflict": False,
            "incomplete_reason": None,
            "parent_binding": ParentClaimBinding(
                parent_claim_id=p_claim.claim_id,
                selected_occurrence_ids=tuple(
                    occ.occurrence_id for occ in p_occs
                ),
                answer_sha256=digest,
            ),
            "occurrences": supp_occs,
        }
    )


def build_initial_supplement_claims(
    parent_run: VerificationRun,
    plan: VerificationPlan,
) -> tuple[ClaimInventoryItem, ...]:
    """Clone in-scope parent claims with strict 1-to-1 parent bindings."""
    assert parent_run.inventory is not None
    assert parent_run.answer is not None
    parent_inv = parent_run.inventory
    parent_selected = frozenset(parent_inv.selected_occurrence_ids)
    targets = plan.targets if plan.mode == "selected" else None
    claim_occs = [
        (claim.claim_id, _selected_parent_occs(claim, parent_selected))
        for claim in parent_inv.in_scope_claims
    ]
    plan_selected = select_occurrence_ids(
        claim_occs, parent_run.answer.text, targets
    )
    cloned: list[ClaimInventoryItem] = []
    seen_ids: set[str] = set()
    for p_claim, (_, base_occs) in zip(
        parent_inv.in_scope_claims, claim_occs, strict=True
    ):
        p_occs = tuple(
            occ for occ in base_occs if occ.occurrence_id in plan_selected
        )
        if not p_occs:
            continue
        item = _clone_bound_claim(
            p_claim, p_occs, parent_run.answer.answer_sha256
        )
        if item.claim_id in seen_ids:
            raise ValueError("supplement claim_id collision detected")
        seen_ids.add(item.claim_id)
        cloned.append(item)
    return tuple(cloned)


def _check_one_binding(
    s_claim: ClaimInventoryItem,
    parent_by_id: Mapping[str, ClaimInventoryItem],
    parent_selected: frozenset[str],
    parent_sha: str,
    binding_counts: Counter[str],
) -> str | None:
    binding = s_claim.parent_binding
    if binding is None:
        return "missing_parent_binding"
    if binding.answer_sha256 != parent_sha:
        return "answer_sha256_mismatch"
    if binding_counts[binding.parent_claim_id] > 1:
        return "split_or_merged_parent"
    p_claim = parent_by_id.get(binding.parent_claim_id)
    if p_claim is None or not p_claim.in_target_scope:
        return "unknown_parent_claim"
    p_occs = _selected_parent_occs(p_claim, parent_selected)
    return check_binding_drift(s_claim, p_claim, p_occs, s_claim.occurrences)


@dataclass(slots=True)
class _BindingAccum:
    valid: list[ClaimInventoryItem] = field(default_factory=list)
    all_out: list[ClaimInventoryItem] = field(default_factory=list)
    rejected: list[tuple[str, str]] = field(default_factory=list)
    seen_occs: set[str] = field(default_factory=set)
    selected_occs: list[str] = field(default_factory=list)
    dup_occs: bool = False


def validate_supplement_bindings(
    claims: Sequence[ClaimInventoryItem],
    parent_run: VerificationRun,
) -> BindingCheckResult:
    """Validate 1-to-1 claim bindings and isolate mismatches without drop."""
    assert parent_run.inventory is not None
    assert parent_run.answer is not None
    parent_by_id = {c.claim_id: c for c in parent_run.inventory.claims}
    parent_selected = frozenset(parent_run.inventory.selected_occurrence_ids)
    counts = Counter(
        c.parent_binding.parent_claim_id
        for c in claims
        if c.in_target_scope and c.parent_binding is not None
    )
    acc = _BindingAccum()
    for claim in claims:
        for occ in claim.occurrences:
            acc.dup_occs = acc.dup_occs or (occ.occurrence_id in acc.seen_occs)
            acc.seen_occs.add(occ.occurrence_id)
        if not claim.in_target_scope:
            acc.all_out.append(claim)
            continue
        reason = _check_one_binding(
            claim,
            parent_by_id,
            parent_selected,
            parent_run.answer.answer_sha256,
            counts,
        )
        acc.selected_occs.extend(
            occ.occurrence_id for occ in claim.occurrences
        )
        if reason is not None:
            acc.rejected.append((claim.claim_id, reason))
            acc.all_out.append(
                claim.model_copy(
                    update={
                        "check_status": "incomplete",
                        "incomplete_reason": f"binding_rejected:{reason}",
                    }
                )
            )
        else:
            acc.valid.append(claim)
            acc.all_out.append(claim)
    return BindingCheckResult(
        valid_claims=tuple(acc.valid),
        all_claims=tuple(acc.all_out),
        rejected_reasons=tuple(acc.rejected),
        selected_occurrence_ids=tuple(dict.fromkeys(acc.selected_occs)),
        has_duplicate_occ_ids=acc.dup_occs,
    )


def normalize_supplement_docs(
    raw_docs: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Tag retrieved supplement documents using shared material aliases."""
    normalized: list[dict[str, Any]] = []
    for raw in raw_docs:
        doc = dict(raw)
        _, channel = classify_doc_identity(doc)
        doc.pop("channel", None)
        doc.pop("source_channels", None)
        doc["source_channel"] = (
            "supplement" if channel == "retrieval" else channel
        )
        normalized.append(doc)
    return normalized


@dataclass(frozen=True, slots=True)
class _ParentTaskSets:
    inaccessible_handles: set[str]
    inaccessible_docs: set[tuple[str, str | None]]
    completed_locs: set[tuple[str, str, str]]


@dataclass(frozen=True, slots=True)
class _CheckabilityIndex:
    non_checkable_docs: set[str]
    non_checkable_versions: set[tuple[str, str | None]]
    checkable_versions: set[tuple[str, str | None]]

    def is_non_checkable(self, doc_id: str, version: str | None) -> bool:
        """Return True when ``(doc_id, version)`` is non-checkable."""
        if (doc_id, version) in self.checkable_versions:
            return False
        return (
            doc_id in self.non_checkable_docs
            or (doc_id, version) in self.non_checkable_versions
        )


def _parent_task_sets(parent_run: VerificationRun) -> _ParentTaskSets:
    inaccessible_handles: set[str] = set()
    inaccessible_docs: set[tuple[str, str | None]] = set()
    completed_locs: set[tuple[str, str, str]] = set()
    if parent_run.checks is None:
        return _ParentTaskSets(
            inaccessible_handles, inaccessible_docs, completed_locs
        )
    for rec in parent_run.checks.accounting.task_records:
        if rec.state == "inaccessible":
            if rec.detail.handle_id is not None:
                inaccessible_handles.add(rec.detail.handle_id)
            else:
                inaccessible_docs.add((rec.doc_id, rec.version))
        elif (
            rec.state == "completed"
            and rec.version is not None
            and rec.locator is not None
        ):
            completed_locs.add((rec.doc_id, rec.version, rec.locator))
    return _ParentTaskSets(
        inaccessible_handles, inaccessible_docs, completed_locs
    )


def _corpus_checkability(corpus: Corpus | None) -> _CheckabilityIndex:
    bad_docs: set[str] = set()
    bad_versions: set[tuple[str, str | None]] = set()
    good_versions: set[tuple[str, str | None]] = set()
    if corpus is None:
        return _CheckabilityIndex(bad_docs, bad_versions, good_versions)
    for mrec in corpus.records:
        is_bad = (
            not mrec.is_checkable_literature
            or mrec.entry.material_type == "database_annotation"
        )
        if not mrec.channel_handles:
            if is_bad:
                bad_docs.add(mrec.entry.doc_id)
            continue
        for handle in mrec.channel_handles:
            if is_bad:
                bad_versions.add((handle.doc_id, handle.version))
                if handle.version is None:
                    bad_docs.add(handle.doc_id)
            else:
                good_versions.add((handle.doc_id, handle.version))
    good_doc_ids = {doc_id for doc_id, _ in good_versions}
    for entry in corpus.materials:
        if (
            entry.material_type == "database_annotation"
            and entry.doc_id not in good_doc_ids
        ):
            bad_docs.add(entry.doc_id)
    return _CheckabilityIndex(bad_docs, bad_versions, good_versions)


def _handle_is_accessible(
    handle: ChannelMaterialHandle,
    task_sets: _ParentTaskSets,
    access: MaterialAccess | None,
) -> bool:
    if handle.handle_id in task_sets.inaccessible_handles:
        return False
    if (handle.doc_id, handle.version) not in task_sets.inaccessible_docs:
        return True
    if access is None:
        return False
    try:
        return bool(access.can_access(handle))
    except (
        MaterialInaccessibleError,
        PermissionError,
        TimeoutError,
        OSError,
        RuntimeError,
        LookupError,
    ):
        return False


def _parent_evidence_keys(
    parent_run: VerificationRun,
    access: MaterialAccess | None = None,
) -> tuple[
    set[tuple[str, str, str]],
    set[tuple[str, str, str, str]],
]:
    task_sets = _parent_task_sets(parent_run)
    checkability = _corpus_checkability(parent_run.corpus)
    corpus_keys: set[tuple[str, str, str]] = {
        loc
        for loc in task_sets.completed_locs
        if not checkability.is_non_checkable(loc[0], loc[1])
    }
    row_keys: set[tuple[str, str, str, str]] = set()
    if parent_run.corpus is not None:
        for mrec in parent_run.corpus.records:
            if (
                not mrec.is_checkable_literature
                or mrec.entry.material_type == "database_annotation"
            ):
                continue
            for handle in mrec.channel_handles:
                if (
                    handle.version is None
                    or handle.acquisition_scope == "metadata_only"
                    or not _handle_is_accessible(handle, task_sets, access)
                ):
                    continue
                for loc in handle.locator_ids:
                    corpus_keys.add((handle.doc_id, handle.version, loc))
    if parent_run.checks is not None:
        for row in parent_run.checks.evidence_rows:
            if (
                row.relation == "unsupported"
                or row.doc_id is None
                or row.version is None
                or row.locator is None
            ):
                continue
            row_keys.add((row.claim_id, row.doc_id, row.version, row.locator))
    return corpus_keys, row_keys


def _as_supplement_row(row: ClaimEvidenceRow) -> ClaimEvidenceRow:
    assocs = tuple(
        EvidenceAssociation(
            occurrence_id=assoc.occurrence_id, source_scope="supplement"
        )
        for assoc in row.associations
    )
    return row.model_copy(update={"associations": assocs})


def deduplicate_supplement_rows(
    bound_claims: Sequence[ClaimInventoryItem],
    checks: CheckResult,
    parent_run: VerificationRun,
    access: MaterialAccess | None = None,
) -> tuple[
    tuple[ClaimInventoryItem, ...],
    tuple[ClaimEvidenceRow, ...],
    tuple[DuplicateEvidenceRecord, ...],
]:
    """Re-scope rows to ``supplement`` and exclude versioned parent dups."""
    parent_map = {
        c.claim_id: c.parent_binding.parent_claim_id
        for c in bound_claims
        if c.parent_binding is not None
    }
    corpus_keys, row_keys = _parent_evidence_keys(parent_run, access=access)
    kept: list[ClaimEvidenceRow] = []
    dups: list[DuplicateEvidenceRecord] = []
    rels_by_claim: dict[str, set[str]] = {}
    for row in checks.evidence_rows:
        p_cid = parent_map.get(row.claim_id)
        is_dup = (
            row.relation != "unsupported"
            and row.doc_id is not None
            and row.version is not None
            and row.locator is not None
            and (
                (row.doc_id, row.version, row.locator) in corpus_keys
                or (
                    p_cid is not None
                    and (p_cid, row.doc_id, row.version, row.locator)
                    in row_keys
                )
            )
        )
        if is_dup and row.doc_id and row.version and row.locator:
            dups.append(
                DuplicateEvidenceRecord(
                    claim_id=row.claim_id,
                    parent_claim_id=p_cid or "",
                    doc_id=row.doc_id,
                    version=row.version,
                    locator=row.locator,
                    relation=row.relation,
                )
            )
            continue
        proj = _as_supplement_row(row)
        kept.append(proj)
        rels_by_claim.setdefault(proj.claim_id, set()).add(proj.relation)
    updated_claims = tuple(
        (
            item.model_copy(
                update={
                    "has_conflict": (
                        item.has_conflict
                        and {"supports", "contradicts"}.issubset(
                            rels_by_claim.get(item.claim_id, set())
                        )
                    )
                }
            )
            if item.has_conflict
            else item
        )
        for item in checks.claim_outcomes
    )
    return updated_claims, tuple(kept), tuple(dups)
