# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure canonicalization, validation, readiness, and commutative merge."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_sha256,
    load_strict_json_bytes,
)
from ...contracts.canonical_json import (
    canonical_json_bytes as _canonical_bytes,
)
from ._work_reports_models import (
    ATTRIBUTION_KINDS,
    SOURCE_KIND_FORMAL,
    SOURCE_KIND_SUPPLEMENTAL,
    VALIDITY_INVALIDATED,
    VALIDITY_NEEDS_REVIEW,
    VALIDITY_STALE_EVIDENCE,
    VALIDITY_UNVERIFIED,
    VALIDITY_VALID,
    AttributionDecision,
    AttributionRequest,
    ConflictDetail,
    Delta,
    EvidenceRef,
    ReportItem,
    SupplementalOutput,
    WorkDependency,
    WorkKey,
    WorkReportError,
)
from .records import (
    LedgerValidationError,
    deterministic_id,
    require_non_empty_text,
    require_strict_non_neg_int,
    validate_digest,
)

__all__ = [
    "MergeState",
    "MergeOutcome",
    "ReadinessResult",
    "canonical_delta_digest",
    "compute_revision_digest",
    "decide_attribution",
    "derive_dependencies",
    "evaluate_readiness",
    "item_to_dict",
    "merge_delta",
    "normalize_delta",
    "normalize_work_key",
    "pick_stronger_validity",
    "ref_to_dict",
    "supp_to_dict",
    "validate_validity",
]

_VALIDITY_RANK: Final[dict[str, int]] = {
    VALIDITY_VALID: 0,
    VALIDITY_UNVERIFIED: 1,
    VALIDITY_NEEDS_REVIEW: 2,
    VALIDITY_STALE_EVIDENCE: 3,
    VALIDITY_INVALIDATED: 4,
}


class ReadinessResult(NamedTuple):
    """Evaluated readiness gates required before flipping current."""

    body_ready: bool
    manifest_ready: bool
    evidence_ready: bool
    reason: str | None


class MergeState(NamedTuple):
    """Current published snapshot passed into pure merge evaluation."""

    current_revision: int
    current_dep_generation: int
    current_items: Mapping[str, ReportItem]
    current_gaps: tuple[str, ...]
    validity_map: Mapping[str, tuple[str, str | None, str | None]]


class MergeOutcome(NamedTuple):
    """Result of checking compatibility and merging one delta."""

    items: Mapping[str, ReportItem]
    gaps: tuple[str, ...]
    dep_generation: int
    conflicts: tuple[ConflictDetail, ...]
    revision_digest: str


def _wrap_text(value: object, label: str, *, max_len: int = 256) -> str:
    try:
        return require_non_empty_text(value, label, max_len=max_len)
    except LedgerValidationError as exc:
        raise WorkReportError(exc.code, exc.detail) from exc


def _wrap_int(value: object, label: str) -> int:
    try:
        return require_strict_non_neg_int(value, label)
    except LedgerValidationError as exc:
        raise WorkReportError(exc.code, exc.detail) from exc


def _wrap_digest(value: object, label: str) -> str:
    try:
        return validate_digest(value, label)
    except LedgerValidationError as exc:
        raise WorkReportError(exc.code, exc.detail) from exc


def _canonicalize_value(value: Any, label: str) -> Any:
    try:
        return load_strict_json_bytes(_canonical_bytes(value))
    except CanonicalJsonError as exc:
        raise WorkReportError("invalid_json_value", f"{label}: {exc}") from exc


def normalize_work_key(work: WorkKey) -> WorkKey:
    """Validate and return a normalized :class:`WorkKey`."""
    if not isinstance(work, WorkKey):
        raise WorkReportError("invalid_work_key", "expected WorkKey")
    return WorkKey(
        owner_id=_wrap_text(work.owner_id, "owner_id"),
        conversation_id=_wrap_text(work.conversation_id, "conversation_id"),
        work_id=_wrap_text(work.work_id, "work_id"),
    )


def validate_validity(validity: str) -> str:
    """Validate a conclusion validity status token."""
    if validity not in _VALIDITY_RANK:
        raise WorkReportError("invalid_validity", validity)
    return validity


def pick_stronger_validity(
    current: tuple[str, str | None, str | None],
    candidate: tuple[str, str | None, str | None],
) -> tuple[str, str | None, str | None]:
    """Return the higher-severity validity record between two states."""
    if _VALIDITY_RANK[candidate[0]] > _VALIDITY_RANK[current[0]]:
        return candidate
    return current


def _normalize_ref(ref: EvidenceRef) -> EvidenceRef:
    if ref.source_kind == SOURCE_KIND_SUPPLEMENTAL:
        raise WorkReportError(
            "supplemental_in_formal",
            f"evidence ref {ref.artifact_id} is supplemental",
        )
    if ref.source_kind != SOURCE_KIND_FORMAL:
        raise WorkReportError("invalid_source_kind", ref.source_kind)
    return EvidenceRef(
        artifact_id=_wrap_text(ref.artifact_id, "artifact_id"),
        logical_version=_wrap_int(ref.logical_version, "logical_version"),
        file_version=_wrap_int(ref.file_version, "file_version"),
        content_digest=_wrap_digest(ref.content_digest, "content_digest"),
        source_kind=SOURCE_KIND_FORMAL,
        verified=bool(ref.verified),
        dep_generation=_wrap_int(ref.dep_generation, "dep_generation"),
    )


def _normalize_item(item: ReportItem) -> ReportItem:
    if item.source_kind == SOURCE_KIND_SUPPLEMENTAL:
        raise WorkReportError(
            "supplemental_in_formal",
            f"formal item {item.key} cannot use supplemental source_kind",
        )
    if item.source_kind != SOURCE_KIND_FORMAL:
        raise WorkReportError("invalid_source_kind", item.source_kind)
    refs = tuple(
        sorted(
            {_normalize_ref(ref) for ref in item.evidence_refs},
            key=lambda r: (
                r.artifact_id,
                r.logical_version,
                r.file_version,
                r.content_digest,
            ),
        )
    )
    return ReportItem(
        key=_wrap_text(item.key, "item.key"),
        value=_canonicalize_value(item.value, f"item[{item.key}].value"),
        verdict=_wrap_text(item.verdict, "item.verdict"),
        evidence_refs=refs,
        method_id=(
            _wrap_text(item.method_id, "item.method_id")
            if item.method_id is not None
            else None
        ),
        method_version=(
            _wrap_text(item.method_version, "item.method_version")
            if item.method_version is not None
            else None
        ),
        data_digest=(
            _wrap_digest(item.data_digest, "item.data_digest")
            if item.data_digest is not None
            else None
        ),
        dep_generation=_wrap_int(item.dep_generation, "item.dep_generation"),
        source_task_id=(
            _wrap_text(item.source_task_id, "item.source_task_id")
            if item.source_task_id is not None
            else None
        ),
        source_kind=SOURCE_KIND_FORMAL,
        grounded=bool(item.grounded),
        validity=validate_validity(item.validity),
        stale_reason=item.stale_reason,
        correction_ref=item.correction_ref,
    )


def _normalize_supp(supp: SupplementalOutput) -> SupplementalOutput:
    return SupplementalOutput(
        group_id=_wrap_text(supp.group_id, "supp.group_id"),
        source_task_id=_wrap_text(supp.source_task_id, "supp.source_task_id"),
        source_run_id=(
            _wrap_text(supp.source_run_id, "supp.source_run_id")
            if supp.source_run_id is not None
            else None
        ),
        source=_wrap_int(supp.source, "supp.source"),
        summary=str(supp.summary),
        items=tuple(
            sorted({_wrap_text(name, "supp.item") for name in supp.items})
        ),
        digest=(
            _wrap_digest(supp.digest, "supp.digest") if supp.digest else ""
        ),
        compatibility_note=_wrap_text(
            supp.compatibility_note, "supp.compatibility_note"
        ),
    )


def _normalize_dep(dep: WorkDependency) -> WorkDependency:
    return WorkDependency(
        subject_key=_wrap_text(dep.subject_key, "dep.subject_key"),
        source_work_id=(
            _wrap_text(dep.source_work_id, "dep.source_work_id")
            if dep.source_work_id is not None
            else None
        ),
        artifact_id=_wrap_text(dep.artifact_id, "dep.artifact_id"),
        logical_version=_wrap_int(dep.logical_version, "dep.logical_version"),
        file_version=_wrap_int(dep.file_version, "dep.file_version"),
        content_digest=_wrap_digest(dep.content_digest, "dep.content_digest"),
        dep_generation=_wrap_int(dep.dep_generation, "dep.dep_generation"),
        direct=bool(dep.direct),
        upstream_conclusion_key=(
            _wrap_text(dep.upstream_conclusion_key, "dep.upstream_key")
            if dep.upstream_conclusion_key is not None
            else None
        ),
        source_kind=_wrap_text(dep.source_kind, "dep.source_kind"),
    )


def normalize_delta(delta: Delta) -> Delta:
    """Validate and canonically sort all fields inside ``delta``."""
    if not isinstance(delta, Delta):
        raise WorkReportError("invalid_delta", "expected Delta")
    items = tuple(
        sorted(
            (_normalize_item(item) for item in delta.items),
            key=lambda it: it.key,
        )
    )
    keys = [it.key for it in items]
    if len(keys) != len(set(keys)):
        raise WorkReportError("duplicate_item_key", "delta repeats item key")
    supps = tuple(
        sorted(
            (_normalize_supp(supp) for supp in delta.supplementals),
            key=lambda s: s.group_id,
        )
    )
    deps = tuple(
        sorted(
            {_normalize_dep(dep) for dep in delta.dependencies},
            key=lambda d: (
                d.subject_key,
                d.artifact_id,
                d.logical_version,
                d.file_version,
            ),
        )
    )
    gaps = tuple(sorted({_wrap_text(g, "gap") for g in delta.gaps}))
    retract = tuple(
        sorted({_wrap_text(k, "retract_key") for k in delta.retract_keys})
    )
    return Delta(
        delta_key=_wrap_text(delta.delta_key, "delta_key", max_len=200),
        items=items,
        dep_generation=_wrap_int(delta.dep_generation, "dep_generation"),
        body_ready=bool(delta.body_ready),
        manifest_ready=bool(delta.manifest_ready),
        evidence_ready=bool(delta.evidence_ready),
        generation_failed=bool(delta.generation_failed),
        failure_reason=delta.failure_reason,
        source_task_id=delta.source_task_id,
        source_run_id=delta.source_run_id,
        result_revision_id=delta.result_revision_id,
        reason=_wrap_text(delta.reason, "reason"),
        supplementals=supps,
        gaps=gaps,
        dependencies=deps,
        attribution=delta.attribution,
        retract_keys=retract,
        data_digest=(
            _wrap_digest(delta.data_digest, "data_digest")
            if delta.data_digest is not None
            else None
        ),
        method_id=delta.method_id,
        method_version=delta.method_version,
        recorded_at=(
            _wrap_int(delta.recorded_at, "recorded_at")
            if delta.recorded_at is not None
            else None
        ),
    )


def ref_to_dict(ref: EvidenceRef) -> dict[str, Any]:
    """Serialize an :class:`EvidenceRef` to canonical JSON primitives."""
    return {
        "artifact_id": ref.artifact_id,
        "content_digest": ref.content_digest,
        "dep_generation": ref.dep_generation,
        "file_version": ref.file_version,
        "logical_version": ref.logical_version,
        "source_kind": ref.source_kind,
        "verified": ref.verified,
    }


def item_to_dict(item: ReportItem) -> dict[str, Any]:
    """Serialize a :class:`ReportItem` to canonical JSON primitives."""
    return {
        "correction_ref": item.correction_ref,
        "data_digest": item.data_digest,
        "dep_generation": item.dep_generation,
        "evidence_refs": [ref_to_dict(ref) for ref in item.evidence_refs],
        "grounded": item.grounded,
        "key": item.key,
        "method_id": item.method_id,
        "method_version": item.method_version,
        "source_kind": item.source_kind,
        "source_task_id": item.source_task_id,
        "stale_reason": item.stale_reason,
        "validity": item.validity,
        "value": item.value,
        "verdict": item.verdict,
    }


def supp_to_dict(supp: SupplementalOutput) -> dict[str, Any]:
    """Serialize a :class:`SupplementalOutput` to JSON primitives."""
    return {
        "compatibility_note": supp.compatibility_note,
        "digest": supp.digest,
        "group_id": supp.group_id,
        "items": list(supp.items),
        "source": supp.source,
        "source_run_id": supp.source_run_id,
        "source_task_id": supp.source_task_id,
        "summary": supp.summary,
    }


def _dep_to_dict(dep: WorkDependency) -> dict[str, Any]:
    return {
        "artifact_id": dep.artifact_id,
        "content_digest": dep.content_digest,
        "dep_generation": dep.dep_generation,
        "direct": dep.direct,
        "file_version": dep.file_version,
        "logical_version": dep.logical_version,
        "source_kind": dep.source_kind,
        "source_work_id": dep.source_work_id,
        "subject_key": dep.subject_key,
        "upstream_conclusion_key": dep.upstream_conclusion_key,
    }


def _item_semantic_payload(item: ReportItem) -> dict[str, Any]:
    return {
        "data_digest": item.data_digest,
        "dep_generation": item.dep_generation,
        "key": item.key,
        "method_id": item.method_id,
        "method_version": item.method_version,
        "value": item.value,
        "verdict": item.verdict,
    }


def canonical_delta_digest(base: int, delta: Delta) -> str:
    """Compute the idempotency digest covering ``base`` and ``delta``."""
    return canonical_sha256(
        {
            "base": base,
            "body_ready": delta.body_ready,
            "data_digest": delta.data_digest,
            "delta_key": delta.delta_key,
            "dep_generation": delta.dep_generation,
            "dependencies": [_dep_to_dict(dep) for dep in delta.dependencies],
            "evidence_ready": delta.evidence_ready,
            "failure_reason": delta.failure_reason,
            "gaps": list(delta.gaps),
            "generation_failed": delta.generation_failed,
            "items": [item_to_dict(item) for item in delta.items],
            "manifest_ready": delta.manifest_ready,
            "method_id": delta.method_id,
            "method_version": delta.method_version,
            "reason": delta.reason,
            "result_revision_id": delta.result_revision_id,
            "retract_keys": list(delta.retract_keys),
            "source_run_id": delta.source_run_id,
            "source_task_id": delta.source_task_id,
            "supplementals": [supp_to_dict(s) for s in delta.supplementals],
        }
    )


def compute_revision_digest(
    items: Mapping[str, ReportItem],
    gaps: tuple[str, ...],
    dep_generation: int,
) -> str:
    """Return an order-independent digest of canonical formal report state."""
    return canonical_sha256(
        {
            "dep_generation": dep_generation,
            "gaps": sorted(gaps),
            "items": [
                _item_semantic_payload(items[key]) for key in sorted(items)
            ],
        }
    )


def evaluate_readiness(delta: Delta) -> ReadinessResult:
    """Verify body, manifest, and per-item evidence grounding gates."""
    reason: str | None = None
    evidence_ok = delta.evidence_ready
    if not delta.body_ready:
        reason = "body_not_ready"
    elif not delta.manifest_ready:
        reason = "manifest_not_ready"
    elif not delta.evidence_ready:
        reason = "evidence_not_ready"
    for item in delta.items:
        has_verified = bool(item.evidence_refs) and all(
            ref.verified and ref.source_kind == SOURCE_KIND_FORMAL
            for ref in item.evidence_refs
        )
        if not item.grounded or not has_verified:
            evidence_ok = False
            if reason is None:
                reason = "item_ungrounded"
    return ReadinessResult(
        body_ready=delta.body_ready,
        manifest_ready=delta.manifest_ready,
        evidence_ready=evidence_ok,
        reason=reason,
    )


def _conflict(
    key: str,
    reason: str,
    existing: Mapping[str, Any],
    incoming: Mapping[str, Any],
) -> ConflictDetail:
    ex_digest = canonical_sha256(dict(existing))
    in_digest = canonical_sha256(dict(incoming))
    cid = deterministic_id(
        "wrc",
        {
            "existing": ex_digest,
            "incoming": in_digest,
            "key": key,
            "reason": reason,
        },
    )
    return ConflictDetail(
        conflict_id=cid,
        key=key,
        reason=reason,
        existing_digest=ex_digest,
        incoming_digest=in_digest,
        existing_summary=MappingProxyType(dict(existing)),
        incoming_summary=MappingProxyType(dict(incoming)),
    )


def _merge_single_item(
    merged: dict[str, ReportItem],
    item: ReportItem,
    state: MergeState,
    incoming_dep_gen: int,
) -> ConflictDetail | None:
    existing = merged.get(item.key)
    if existing is None:
        return None
    ex_validity = state.validity_map.get(
        item.key, (existing.validity, None, None)
    )[0]
    if ex_validity in {VALIDITY_INVALIDATED, VALIDITY_STALE_EVIDENCE} and (
        item.dep_generation <= existing.dep_generation
        or item.dep_generation < state.current_dep_generation
    ):
        return _conflict(
            item.key,
            "stale_conclusion_cannot_restore",
            {"validity": ex_validity, **_item_semantic_payload(existing)},
            _item_semantic_payload(item),
        )
    if _item_semantic_payload(existing) == _item_semantic_payload(item):
        refs = tuple(
            sorted(
                {*existing.evidence_refs, *item.evidence_refs},
                key=lambda r: (
                    r.artifact_id,
                    r.logical_version,
                    r.file_version,
                    r.content_digest,
                ),
            )
        )
        merged[item.key] = existing._replace(evidence_refs=refs)
        return None
    if item.dep_generation < existing.dep_generation or (
        incoming_dep_gen < state.current_dep_generation
    ):
        return _conflict(
            item.key,
            "stale_dependency_generation",
            _item_semantic_payload(existing),
            _item_semantic_payload(item),
        )
    return _conflict(
        item.key,
        "substantive_item_conflict",
        _item_semantic_payload(existing),
        _item_semantic_payload(item),
    )


def merge_delta(state: MergeState, base: int, delta: Delta) -> MergeOutcome:
    """Check dep_generation and merge compatible updates commutatively."""
    if base > state.current_revision:
        raise WorkReportError(
            "future_base_revision",
            f"base {base} exceeds current {state.current_revision}",
        )
    conflicts: list[ConflictDetail] = []
    if state.current_revision > 0 and (
        delta.dep_generation < state.current_dep_generation
        or (
            base < state.current_revision
            and delta.dep_generation > state.current_dep_generation
        )
    ):
        conflicts.append(
            _conflict(
                "__dep_generation__",
                "dep_generation_mismatch",
                {"dep_generation": state.current_dep_generation},
                {"dep_generation": delta.dep_generation},
            )
        )
        return MergeOutcome(
            items=MappingProxyType(dict(sorted(state.current_items.items()))),
            gaps=tuple(sorted(state.current_gaps)),
            dep_generation=state.current_dep_generation,
            conflicts=tuple(conflicts),
            revision_digest=compute_revision_digest(
                state.current_items,
                state.current_gaps,
                state.current_dep_generation,
            ),
        )

    merged = dict(state.current_items)
    for retract_key in delta.retract_keys:
        merged.pop(retract_key, None)
    for item in delta.items:
        conflict = _merge_single_item(
            merged, item, state, delta.dep_generation
        )
        if conflict is not None:
            conflicts.append(conflict)
            continue
        if item.key not in merged:
            merged[item.key] = item
    sorted_items = MappingProxyType(dict(sorted(merged.items())))
    gap_pool = (set(state.current_gaps) | set(delta.gaps)) | set(
        delta.retract_keys
    )
    gaps = tuple(sorted(gap_pool - set(sorted_items)))
    next_gen = max(state.current_dep_generation, delta.dep_generation)
    return MergeOutcome(
        items=sorted_items,
        gaps=gaps,
        dep_generation=next_gen,
        conflicts=tuple(conflicts),
        revision_digest=compute_revision_digest(sorted_items, gaps, next_gen),
    )


def derive_dependencies(delta: Delta) -> tuple[WorkDependency, ...]:
    """Combine explicit dependencies with per-item verified evidence refs."""
    deps: dict[tuple[str, str, int, int], WorkDependency] = {}
    for item in delta.items:
        for ref in item.evidence_refs:
            key = (
                item.key,
                ref.artifact_id,
                ref.logical_version,
                ref.file_version,
            )
            deps[key] = WorkDependency(
                subject_key=item.key,
                source_work_id=None,
                artifact_id=ref.artifact_id,
                logical_version=ref.logical_version,
                file_version=ref.file_version,
                content_digest=ref.content_digest,
                dep_generation=max(ref.dep_generation, item.dep_generation),
                direct=True,
                upstream_conclusion_key=None,
                source_kind=ref.source_kind,
            )
    for dep in delta.dependencies:
        key = (
            dep.subject_key,
            dep.artifact_id,
            dep.logical_version,
            dep.file_version,
        )
        deps[key] = dep
    return tuple(
        sorted(
            deps.values(),
            key=lambda d: (
                d.subject_key,
                d.artifact_id,
                d.logical_version,
                d.file_version,
                d.source_work_id or "",
                d.upstream_conclusion_key or "",
            ),
        )
    )


def _new_work_id(req: AttributionRequest) -> str:
    if req.new_work_id is not None:
        return _wrap_text(req.new_work_id, "new_work_id")
    return deterministic_id(
        "work",
        {
            "conversation_id": req.conversation_id,
            "dataset_id": req.dataset_id,
            "intent_kind": req.intent_kind,
            "owner_id": req.owner_id,
            "sources": sorted(req.source_work_ids),
            "task_id": req.task_id,
        },
    )


def _decide_targeted(
    req: AttributionRequest,
    explicit_owner: str | None,
    sources: tuple[str, ...],
) -> AttributionDecision:
    if req.explicit_work_id is None:
        return AttributionDecision(
            intent_kind=req.intent_kind,
            action="needs_clarification",
            target_work_id=None,
            updates_existing=False,
            creates_new_work=False,
            link_only=False,
            source_links=(),
            dataset_id=req.dataset_id,
            needs_choice=True,
            reason="ambiguous_or_missing_work_attribution",
        )
    if explicit_owner is None:
        return AttributionDecision(
            intent_kind=req.intent_kind,
            action="needs_clarification",
            target_work_id=None,
            updates_existing=False,
            creates_new_work=False,
            link_only=False,
            source_links=(),
            dataset_id=req.dataset_id,
            needs_choice=True,
            reason="explicit_work_not_found",
        )
    return AttributionDecision(
        intent_kind=req.intent_kind,
        action="update_existing",
        target_work_id=req.explicit_work_id,
        updates_existing=True,
        creates_new_work=False,
        link_only=False,
        source_links=tuple((src, req.intent_kind) for src in sources),
        dataset_id=req.dataset_id,
        needs_choice=False,
        reason="explicit_work_attribution",
    )


def _decide_recompute(
    req: AttributionRequest,
    explicit_owner: str | None,
    sources: tuple[str, ...],
) -> AttributionDecision:
    if req.replace_existing and req.explicit_work_id is not None:
        if explicit_owner is None:
            return AttributionDecision(
                intent_kind="recompute",
                action="needs_clarification",
                target_work_id=None,
                updates_existing=False,
                creates_new_work=False,
                link_only=False,
                source_links=(),
                dataset_id=req.dataset_id,
                needs_choice=True,
                reason="explicit_work_not_found",
            )
        return AttributionDecision(
            intent_kind="recompute",
            action="update_existing",
            target_work_id=req.explicit_work_id,
            updates_existing=True,
            creates_new_work=False,
            link_only=False,
            source_links=tuple((src, "recomputed_from") for src in sources),
            dataset_id=req.dataset_id,
            needs_choice=False,
            reason="explicit_recompute_replace",
        )
    link_sources = tuple(
        sorted(
            {
                *sources,
                *(
                    (req.explicit_work_id,)
                    if req.explicit_work_id is not None
                    else ()
                ),
            }
        )
    )
    return AttributionDecision(
        intent_kind="recompute",
        action="create_new",
        target_work_id=_new_work_id(req),
        updates_existing=False,
        creates_new_work=True,
        link_only=False,
        source_links=tuple((src, "recomputed_from") for src in link_sources),
        dataset_id=req.dataset_id,
        needs_choice=False,
        reason="recompute_defaults_to_new_work",
    )


def decide_attribution(
    req: AttributionRequest,
    *,
    explicit_owner: str | None,
) -> AttributionDecision:
    """Apply pure D63/D64 attribution semantics for one validated request."""
    if req.intent_kind not in ATTRIBUTION_KINDS:
        raise WorkReportError("invalid_intent_kind", req.intent_kind)
    sources = tuple(sorted(set(req.source_work_ids)))
    if (
        req.explicit_work_id is not None
        and explicit_owner is not None
        and explicit_owner != req.owner_id
    ):
        raise WorkReportError(
            "work_owner_mismatch",
            f"{req.explicit_work_id} belongs to another owner",
        )
    if req.intent_kind in {"continuation", "supplement", "correction"}:
        return _decide_targeted(req, explicit_owner, sources)
    if req.intent_kind == "recompute":
        return _decide_recompute(req, explicit_owner, sources)
    if req.intent_kind == "reference":
        return AttributionDecision(
            intent_kind="reference",
            action="link_only",
            target_work_id=None,
            updates_existing=False,
            creates_new_work=False,
            link_only=True,
            source_links=tuple((src, "references") for src in sources),
            dataset_id=req.dataset_id,
            needs_choice=False,
            reason="reference_creates_link_only",
        )
    if req.intent_kind == "migration":
        if not req.dataset_id or req.dataset_id != req.dataset_id.strip():
            raise WorkReportError(
                "missing_dataset_id",
                "migration attribution requires dataset_id",
            )
        return AttributionDecision(
            intent_kind="migration",
            action="create_new",
            target_work_id=_new_work_id(req),
            updates_existing=False,
            creates_new_work=True,
            link_only=False,
            source_links=tuple((src, "migrated_from") for src in sources),
            dataset_id=req.dataset_id,
            needs_choice=False,
            reason="migration_binds_new_dataset_work",
        )
    return AttributionDecision(
        intent_kind="joint",
        action="create_new",
        target_work_id=_new_work_id(req),
        updates_existing=False,
        creates_new_work=True,
        link_only=False,
        source_links=tuple((src, "joint_input") for src in sources),
        dataset_id=req.dataset_id,
        needs_choice=False,
        reason="joint_analysis_defaults_to_new_work",
    )
