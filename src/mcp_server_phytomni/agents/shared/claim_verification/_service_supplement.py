# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal authorization, binding, and deduplication helpers (C3)."""

from __future__ import annotations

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
from ._outcomes_round import check_binding_drift
from .types import (
    AccessContext,
    CheckResult,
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
    if caller_access is not None and not isinstance(
        caller_access, AccessContext
    ):
        raise TypeError("access_context must be an AccessContext or None")
    if (
        parent_scope is not None
        and caller_access is not None
        and (
            caller_access.owner_id != parent_scope.owner_id
            or caller_access.tenant_id != parent_scope.tenant_id
        )
    ):
        return False, "supplement_caller_unauthorized", caller_access
    effective = caller_access if caller_access is not None else parent_scope
    if effective is not None and not effective.supplement_authorized:
        return False, "supplement_not_authorized", effective
    if protocol_approved:
        return True, None, effective
    if not plan.supplement_requested:
        return False, "supplement_not_requested", effective
    if not plan.supplement_authorized:
        return False, "supplement_not_authorized", effective
    return True, None, effective


def _selected_parent_occs(
    claim: ClaimInventoryItem, selected_set: frozenset[str]
) -> tuple[ClaimOccurrence, ...]:
    if not selected_set:
        return claim.occurrences
    return tuple(
        occ for occ in claim.occurrences if occ.occurrence_id in selected_set
    )


def build_initial_supplement_claims(
    parent_run: VerificationRun,
    plan: VerificationPlan,
) -> tuple[ClaimInventoryItem, ...]:
    """Clone in-scope parent claims with strict 1-to-1 parent bindings."""
    assert parent_run.inventory is not None
    assert parent_run.answer is not None
    parent_inv = parent_run.inventory
    digest = parent_run.answer.answer_sha256
    selected_set = frozenset(parent_inv.selected_occurrence_ids)
    allowed_ids = (
        frozenset(plan.targets.claim_ids)
        if plan.mode == "selected"
        and plan.targets is not None
        and plan.targets.claim_ids
        else None
    )
    cloned: list[ClaimInventoryItem] = []
    for p_claim in parent_inv.in_scope_claims:
        if allowed_ids is not None and p_claim.claim_id not in allowed_ids:
            continue
        p_occs = _selected_parent_occs(p_claim, selected_set)
        if not p_occs:
            continue
        supp_occs = tuple(
            occ.model_copy(
                update={"candidate_locators": (), "original_citations": ()}
            )
            for occ in p_occs
        )
        binding = ParentClaimBinding(
            parent_claim_id=p_claim.claim_id,
            selected_occurrence_ids=tuple(occ.occurrence_id for occ in p_occs),
            answer_sha256=digest,
        )
        cloned.append(
            p_claim.model_copy(
                update={
                    "claim_id": f"supp-{p_claim.claim_id}"[:128],
                    "check_status": "not_requested",
                    "has_conflict": False,
                    "incomplete_reason": None,
                    "parent_binding": binding,
                    "occurrences": supp_occs,
                }
            )
        )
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
    """Tag retrieved supplement documents without dropping private flags."""
    normalized: list[dict[str, Any]] = []
    for raw in raw_docs:
        doc = dict(raw)
        has_channel = any(
            k in doc for k in ("source_channel", "channel", "source_channels")
        )
        if not has_channel:
            if doc.get("material_type") not in (
                "database_annotation",
                "uploaded_document",
            ):
                doc["source_channel"] = "supplement"
        elif (
            doc.get("source_channel") == "retrieval"
            or doc.get("channel") == "retrieval"
            or doc.get("source_channels") in (["retrieval"], ("retrieval",))
        ):
            doc.pop("channel", None)
            doc.pop("source_channels", None)
            doc["source_channel"] = "supplement"
        normalized.append(doc)
    return normalized


def _parent_evidence_keys(
    parent_run: VerificationRun,
) -> tuple[
    set[tuple[str, str, str]],
    set[tuple[str, str, str, str]],
]:
    corpus_keys: set[tuple[str, str, str]] = set()
    row_keys: set[tuple[str, str, str, str]] = set()
    if parent_run.corpus is not None:
        inaccessible: set[tuple[str, str | None]] = set()
        if parent_run.checks is not None:
            for rec in parent_run.checks.accounting.task_records:
                if rec.state == "inaccessible":
                    inaccessible.add((rec.doc_id, rec.version))
        for mrec in parent_run.corpus.records:
            for handle in mrec.channel_handles:
                if (
                    handle.version is None
                    or handle.acquisition_scope == "metadata_only"
                    or (handle.doc_id, handle.version) in inaccessible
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
    corpus_keys, row_keys = _parent_evidence_keys(parent_run)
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
