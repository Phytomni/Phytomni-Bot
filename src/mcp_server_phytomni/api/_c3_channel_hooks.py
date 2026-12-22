# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared C3 verification request resolution and publisher hooks for HTTP."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import HTTPException
from pydantic import ValidationError

from ..agents.review.claim_review_publisher import (
    current_review_publisher,
    review_publisher_scope,
)
from ..agents.shared.claim_verification._primary_hooks import (
    PrimaryVerificationContext,
    current_primary_verification,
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
from ..agents.shared.claim_verification.service import VerifyAnswerKwargs
from ..agents.shared.claim_verification.types import (
    AccessContext,
    AdmissionOptions,
    VerificationPlan,
)
from ..contracts.claim_evidence import VerificationRequest
from ..mcp._claim_stream import (
    DeliveryAttachmentConfig,
    attach_recorded_delivery,
)
from ..mcp.result_formatting import build_tool_result_envelope
from ..runtime._execution_c3_http_v2 import (
    COVERED_C3_SLUGS as _COVERED_AGENTS,
)
from ..runtime._execution_c3_http_v2 import (
    default_claim_evidence_storage_root,
)
from ..runtime.claim_review_store_publisher import StoreBackedReviewPublisher
from ..runtime.claim_store import ClaimEvidenceStore, PublishBinding


@dataclass(frozen=True, slots=True)
class HttpC3ScopeConfig:
    """Owner, tenant, material permissions, and DB path for an HTTP C3 run."""

    db_path: str
    owner: str
    run_id: str | None = None
    tenant_id: str | None = None
    material_permissions: frozenset[str] = frozenset()
    bind_review_publisher: bool = True

    def to_access(self) -> AccessContext:
        """Build the immutable ``AccessContext`` for this HTTP request."""
        return AccessContext(
            owner_id=self.owner,
            tenant_id=self.tenant_id,
            material_permissions=self.material_permissions,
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
    access: AccessContext | None = None,
) -> Iterator[StoreBackedReviewPublisher]:
    """Bind primary verification context and real store publisher."""
    tenant_id = access.tenant_id if access is not None else None
    mat_perms = (
        access.material_permissions if access is not None else frozenset()
    )
    publisher = build_review_store_publisher(
        db_path,
        owner,
        run_id=run_id,
        tenant_id=tenant_id,
        material_permissions=mat_perms,
    )
    resolved_access = (
        access
        if access is not None
        else AccessContext(
            owner_id=owner,
            tenant_id=tenant_id,
            material_permissions=mat_perms,
        )
    )
    ctx = PrimaryVerificationContext(
        plan=plan,
        verify_kwargs={"access_context": resolved_access},
    )
    with (
        primary_verification_scope(ctx),
        review_publisher_scope(publisher),
    ):
        yield publisher


def resolve_http_access_context(
    owner: str,
    persistence: Any = None,
    request: Mapping[str, Any] | None = None,
) -> AccessContext:
    """Resolve optional tenant/material scope from persistence or request."""
    if request is not None:
        explicit = request.get("access_context")
        if isinstance(explicit, AccessContext) and explicit.owner_id == owner:
            return explicit
    resolver = (
        getattr(persistence, "current_access_context", None)
        if persistence is not None
        else None
    )
    if callable(resolver):
        ctx = resolver(owner)
        if isinstance(ctx, AccessContext) and ctx.owner_id == owner:
            return ctx
    return AccessContext(owner_id=owner)


def build_http_c3_scope_config(
    app_module: Any,
    owner: str | None,
    *,
    run_id: str | None = None,
    request: Mapping[str, Any] | None = None,
    bind_review_publisher: bool = True,
) -> HttpC3ScopeConfig | None:
    """Build an ``HttpC3ScopeConfig`` resolving app persistence access."""
    if not isinstance(owner, str) or not owner.strip():
        return None
    deps_factory = getattr(app_module, "_a2ui_runtime_dependencies", None)
    persistence = (
        getattr(deps_factory(), "persistence", None)
        if callable(deps_factory)
        else None
    )
    access = resolve_http_access_context(
        owner, persistence=persistence, request=request
    )
    return HttpC3ScopeConfig(
        db_path=app_module.resolve_tasks_db_path(),
        owner=owner,
        run_id=run_id,
        tenant_id=access.tenant_id,
        material_permissions=access.material_permissions,
        bind_review_publisher=bind_review_publisher,
    )


@contextmanager
def _temporary_access_context(
    kwargs: VerifyAnswerKwargs, access: AccessContext
) -> Iterator[None]:
    had_key = "access_context" in kwargs
    previous = kwargs.get("access_context")
    kwargs["access_context"] = access
    try:
        yield
    finally:
        if had_key:
            kwargs["access_context"] = previous
        else:
            kwargs.pop("access_context", None)


def attach_and_lock_expert_verification(
    tool_name: str,
    slug: str,
    user_query: str,
    arguments: dict[str, Any],
    verification: VerificationRequest | None,
) -> VerificationPlan | None:
    """Attach optional ``verification`` and lock routing plan for C3."""
    if verification is not None:
        attach_verification_argument(tool_name, arguments, verification)
    if slug.strip().lower() not in _COVERED_AGENTS:
        return None
    return resolve_http_verification_plan(
        slug, user_query, verification, locked_at_routing=True
    )


@contextmanager
def expert_c3_scope(
    tool_name: str,
    slug: str,
    payload: Any,
    arguments: dict[str, Any],
    *,
    access: AccessContext | None = None,
) -> Iterator[VerificationPlan | None]:
    """Validate, lock, and bind C3 verification around routed Expert calls."""
    if payload.verification is not None:
        attach_verification_argument(
            tool_name, arguments, payload.verification
        )
    if slug.strip().lower() not in _COVERED_AGENTS:
        yield None
        return
    plan = resolve_http_verification_plan(
        slug,
        payload.user_query,
        payload.verification,
        access=access,
        locked_at_routing=True,
    )
    if plan is None:
        yield None
        return
    verify_kwargs: VerifyAnswerKwargs = (
        {"access_context": access} if access is not None else {}
    )
    with primary_verification_scope(
        PrimaryVerificationContext(plan=plan, verify_kwargs=verify_kwargs)
    ):
        yield plan


@contextmanager
def http_c3_verification_scope(
    agent: str,
    user_query: str,
    raw_ver: Any,
    config: HttpC3ScopeConfig | None,
) -> Iterator[PrimaryVerificationContext | None]:
    """Bind locked C3 plan, access context, and Review store for HTTP runs."""
    if config is None:
        if raw_ver is not None or agent.strip().lower() in _COVERED_AGENTS:
            raise HTTPException(
                status_code=400,
                detail="verification requires an authenticated owner context",
            )
        yield None
        return
    access = config.to_access()
    active_ctx = current_primary_verification()
    plan = (
        active_ctx.plan
        if active_ctx is not None and active_ctx.plan is not None
        else resolve_http_verification_plan(
            agent, user_query, raw_ver, access=access
        )
    )
    if plan is None:
        yield None
        return
    with ExitStack() as stack:
        if active_ctx is None:
            active_ctx = stack.enter_context(
                primary_verification_scope(
                    PrimaryVerificationContext(
                        plan=plan,
                        verify_kwargs={"access_context": access},
                    )
                )
            )
        elif "access_context" not in active_ctx.verify_kwargs:
            stack.enter_context(
                _temporary_access_context(active_ctx.verify_kwargs, access)
            )
        if (
            config.bind_review_publisher
            and agent == "review"
            and current_review_publisher() is None
        ):
            publisher = build_review_store_publisher(
                config.db_path,
                config.owner,
                run_id=config.run_id,
                tenant_id=config.tenant_id,
                material_permissions=config.material_permissions,
            )
            stack.enter_context(review_publisher_scope(publisher))
        yield active_ctx


def attach_http_recorded_delivery(
    envelope: Any,
    ctx: PrimaryVerificationContext | None,
    config: HttpC3ScopeConfig | None,
    *,
    tool_name: str,
) -> Any:
    """Encode a recorded HTTP VerificationRun onto the tool envelope."""
    if config is None or ctx is None or not ctx.recorded_runs:
        return envelope
    raw = getattr(envelope, "raw", None)
    if not isinstance(raw, Mapping):
        return envelope
    store = ClaimEvidenceStore(
        config.db_path, default_claim_evidence_storage_root(config.db_path)
    )
    updated_raw = attach_recorded_delivery(
        raw,
        ctx=ctx,
        config=DeliveryAttachmentConfig(
            store=store,
            access=config.to_access(),
            run_id=config.run_id,
        ),
    )
    if updated_raw is raw:
        return envelope
    return build_tool_result_envelope(tool_name, updated_raw)


__all__ = [
    "HttpC3ScopeConfig",
    "attach_and_lock_expert_verification",
    "attach_http_recorded_delivery",
    "attach_verification_argument",
    "build_http_c3_scope_config",
    "build_review_store_publisher",
    "expert_c3_scope",
    "http_c3_verification_scope",
    "parse_verification_option",
    "resolve_http_access_context",
    "resolve_http_verification_plan",
    "review_c3_runtime_scope",
]
