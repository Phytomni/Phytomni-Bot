# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared C3 verification request resolution and publisher hooks for HTTP."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, Final

from fastapi import HTTPException
from pydantic import ValidationError

from ..agents.review.claim_review_publisher import review_publisher_scope
from ..agents.shared.claim_verification._primary_hooks import (
    PrimaryVerificationContext,
    primary_verification_scope,
)
from ..agents.shared.claim_verification.request import (
    ClarificationRequiredError,
    extract_verification_intent,
    lock_plan_at_routing,
    normalize_agent,
    resolve_request,
    sanitize_brief_gene_identifier,
)
from ..agents.shared.claim_verification.types import (
    AccessContext,
    AdmissionOptions,
    VerificationPlan,
)
from ..contracts.claim_evidence import VerificationRequest
from ..runtime._execution_c3_http_v2 import (
    default_claim_evidence_storage_root,
)
from ..runtime.claim_review_store_publisher import StoreBackedReviewPublisher
from ..runtime.claim_store import ClaimEvidenceStore, PublishBinding

_COVERED_AGENTS: Final[frozenset[str]] = frozenset(
    {
        "review",
        "reviewagent",
        "review_agent",
        "knowledge",
        "knowledgeagent",
        "knowledge_agent",
        "brief_gene",
        "briefgene",
        "briefgeneagent",
        "brief_gene_agent",
    }
)


def parse_verification_option(raw: Any) -> VerificationRequest | None:
    """Validate an explicit ``verification`` option or return ``None``."""
    if raw is None:
        return None
    if isinstance(raw, VerificationRequest):
        return raw
    try:
        return VerificationRequest.model_validate(raw)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422, detail="invalid verification request"
        ) from exc


def resolve_http_verification_plan(
    agent_or_tool: str,
    user_query: str,
    verification: Any,
    *,
    access: AccessContext | None = None,
    locked_at_routing: bool = False,
) -> VerificationPlan | None:
    """Resolve explicit and NL C3 intent for covered agents, failing closed."""
    key = agent_or_tool.strip().lower()
    option = parse_verification_option(verification)
    if key not in _COVERED_AGENTS:
        if option is not None:
            raise HTTPException(
                status_code=400,
                detail="verification is not supported for this agent",
            )
        return None
    canonical = normalize_agent(key)
    try:
        if canonical == "brief_gene":
            if option is not None:
                sanitize_brief_gene_identifier(user_query, option)
            intent = None
        else:
            intent = extract_verification_intent(user_query)
        plan = resolve_request(
            canonical,
            intent,
            option,
            options=AdmissionOptions(
                access=access, locked_at_routing=locked_at_routing
            ),
        )
    except ClarificationRequiredError as exc:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "verification_clarification_required",
                "reason_code": exc.reason_code,
                "message": exc.message,
            },
        ) from exc
    return lock_plan_at_routing(plan, canonical) if locked_at_routing else plan


def attach_verification_argument(
    tool_name: str,
    arguments: dict[str, Any],
    verification: VerificationRequest | None,
) -> None:
    """Forward validated ``verification`` only to C3-covered agent payloads."""
    if verification is None:
        return
    if tool_name.strip().lower() not in _COVERED_AGENTS:
        raise HTTPException(
            status_code=400,
            detail="verification is not supported for this agent",
        )
    arguments["verification"] = verification.model_dump(mode="json")


def build_review_store_publisher(
    db_path: str,
    owner: str,
    *,
    run_id: str | None = None,
    tenant_id: str | None = None,
    material_permissions: frozenset[str] = frozenset(),
) -> StoreBackedReviewPublisher:
    """Create a real ``ClaimEvidenceStore`` publisher for one Review run."""
    store = ClaimEvidenceStore(
        db_path, default_claim_evidence_storage_root(db_path)
    )
    access = AccessContext(
        owner_id=owner,
        tenant_id=tenant_id,
        material_permissions=material_permissions,
    )
    return StoreBackedReviewPublisher(
        store,
        access,
        binding=PublishBinding(run_id=run_id) if run_id else None,
    )


@contextmanager
def review_c3_runtime_scope(
    db_path: str,
    owner: str,
    *,
    run_id: str | None = None,
    plan: VerificationPlan | None = None,
) -> Iterator[StoreBackedReviewPublisher]:
    """Bind both primary verification context and real store publisher."""
    publisher = build_review_store_publisher(db_path, owner, run_id=run_id)
    ctx = PrimaryVerificationContext(plan=plan)
    with (
        primary_verification_scope(ctx),
        review_publisher_scope(publisher),
    ):
        yield publisher


def attach_and_lock_expert_verification(
    tool_name: str,
    slug: str,
    user_query: str,
    arguments: dict[str, Any],
    verification: VerificationRequest | None,
) -> None:
    """Attach validated ``verification`` and lock routing plan if present."""
    if verification is None:
        return
    attach_verification_argument(tool_name, arguments, verification)
    resolve_http_verification_plan(
        slug, user_query, verification, locked_at_routing=True
    )


__all__ = [
    "attach_and_lock_expert_verification",
    "attach_verification_argument",
    "build_review_store_publisher",
    "parse_verification_option",
    "resolve_http_verification_plan",
    "review_c3_runtime_scope",
]
