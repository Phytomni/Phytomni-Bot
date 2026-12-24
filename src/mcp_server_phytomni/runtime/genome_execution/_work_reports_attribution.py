# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure D63/D64 work attribution rulings and binding checks."""

from __future__ import annotations

from typing import Any

from ._work_reports_models import (
    ATTRIBUTION_KINDS,
    AttributionDecision,
    AttributionRequest,
    WorkKey,
    WorkReportError,
)
from .records import (
    LedgerValidationError,
    deterministic_id,
    require_non_empty_text,
)

__all__ = [
    "attribution_to_dict",
    "decide_attribution",
    "validate_attribution_binding",
]


def _wrap_text(value: object, label: str) -> str:
    try:
        return require_non_empty_text(value, label)
    except LedgerValidationError as exc:
        raise WorkReportError(exc.code, exc.detail) from exc


def attribution_to_dict(
    attr: AttributionRequest | None,
) -> dict[str, Any] | None:
    """Serialize ``attr`` canonically with sorted work-id tuples."""
    if attr is None:
        return None
    return {
        "candidate_work_ids": sorted(set(attr.candidate_work_ids)),
        "conversation_id": attr.conversation_id,
        "dataset_id": attr.dataset_id,
        "explicit_work_id": attr.explicit_work_id,
        "intent_kind": attr.intent_kind,
        "new_work_id": attr.new_work_id,
        "owner_id": attr.owner_id,
        "replace_existing": bool(attr.replace_existing),
        "source_work_ids": sorted(set(attr.source_work_ids)),
        "task_id": attr.task_id,
    }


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


def validate_attribution_binding(
    work: WorkKey,
    attr: AttributionRequest,
    decision: AttributionDecision,
    *,
    work_exists: bool,
) -> None:
    """Verify ``decision`` matches ``work`` owner, conversation, and state."""
    if attr.owner_id != work.owner_id or (
        attr.conversation_id != work.conversation_id
    ):
        raise WorkReportError(
            "attribution_scope_mismatch",
            "attribution scope does not match "
            f"{work.owner_id}/{work.conversation_id}",
        )
    if decision.link_only:
        raise WorkReportError(
            "attribution_link_only",
            "reference intent cannot revise a work report",
        )
    if decision.needs_choice:
        return
    if decision.updates_existing and decision.target_work_id != work.work_id:
        raise WorkReportError(
            "attribution_scope_mismatch",
            f"target {decision.target_work_id} != {work.work_id}",
        )
    if decision.creates_new_work and (
        decision.target_work_id != work.work_id or work_exists
    ):
        raise WorkReportError(
            "attribution_scope_mismatch",
            "create_new requires unused work matching "
            f"{decision.target_work_id}",
        )
