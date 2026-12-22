# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared recheck request guards, error mapping, and V2 dispatch helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal

from pydantic import ValidationError

from ..agents.shared.claim_verification._recheck_support import (
    RecheckPrerequisiteError,
    RegisteredVerificationSource,
    fail,
)
from ..agents.shared.claim_verification.materials import MaterialAccess
from ..agents.shared.claim_verification.recheck import (
    RecheckKwargs,
    recheck_detailed,
)
from ..agents.shared.claim_verification.request import normalize_agent
from ..agents.shared.claim_verification.types import (
    AccessContext,
    VerificationRun,
)
from ..api.lifecycle_contract import SafeApiError
from ..contracts.claim_evidence import VerificationRequest
from ..mcp.formatting.claim_delivery import (
    DEFAULT_CHANNEL_INLINE_LIMIT_BYTES,
    DeliveryEncodeOptions,
    encode_delivery,
)
from ._execution_c3_http_v2 import (
    COVERED_C3_SLUGS,
    default_claim_evidence_storage_root,
)
from .claim_recheck_store import StoreBackedRecheckRegistry
from .claim_store import ClaimEvidenceStore, PublishBinding
from .execution_reservation_v2 import EXPERT_ROUTER_AGENT_SLUG

COVERED_RECHECK_SLUGS: Final[frozenset[str]] = COVERED_C3_SLUGS
ALLOWED_RECHECK_ARGUMENT_KEYS: Final[frozenset[str]] = frozenset(
    {"verification", "locale"}
)
_STATUS_BY_CODE: Final[dict[str, int]] = {
    "recheck_mixed_request": 400,
    "recheck_source_not_found": 404,
    "recheck_source_unmapped": 404,
    "recheck_source_tombstoned": 404,
    "recheck_owner_mismatch": 404,
    "recheck_tenant_mismatch": 404,
    "recheck_access_revoked": 403,
    "recheck_agent_mismatch": 403,
    "recheck_source_expired": 410,
    "recheck_material_access_unavailable": 503,
    "recheck_integrity_failed": 503,
    "recheck_material_missing": 409,
    "recheck_version_mismatch": 409,
    "recheck_answer_mismatch": 409,
    "recheck_source_inaccessible": 409,
    "recheck_source_incomplete": 409,
    "recheck_idempotency_conflict": 409,
}


@dataclass(frozen=True, slots=True)
class RecheckAccessRequest:
    """Unified access-resolution input across HTTP, Execution V2, and MCP."""

    owner_id: str
    channel: Literal["http", "v2", "mcp"]
    request: Any = None
    execution_id: str | None = None


@dataclass(frozen=True, slots=True)
class RecheckRuntime:
    """Resolved store, material-access, answer-loader, and verifier seams."""

    registry: StoreBackedRecheckRegistry
    material_access_factory: (
        Callable[[AccessContext, RegisteredVerificationSource], Any] | None
    ) = None
    answer_loader: (
        Callable[[RegisteredVerificationSource, AccessContext], str | None]
        | None
    ) = None
    verifier: Any = None
    policy: Any = None
    access_resolver: Callable[[RecheckAccessRequest], AccessContext] | None = (
        None
    )


@dataclass(frozen=True, slots=True)
class RecheckCallOptions:
    """Optional agent lock, idempotency key, and publish binding."""

    expected_agent: str | None = None
    allowed_agents: frozenset[str] | None = None
    idempotency_key: str | None = None
    binding: PublishBinding | None = None


@dataclass(frozen=True, slots=True)
class V2RecheckDispatch:
    """Bundled inputs for intercepting an Execution V2 recheck command."""

    agent_slug: str
    arguments: Mapping[str, Any]
    owner: str | None
    db_path: str
    app_state: Any
    execution_id: str | None = None


def is_present_value(value: Any) -> bool:
    """Return whether a request argument carries a non-empty value."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, set, dict)):
        return bool(value)
    return True


def is_recheck_mapping(raw_verification: Any) -> bool:
    """Return True when ``raw_verification`` declares ``recheck`` intent."""
    if isinstance(raw_verification, VerificationRequest):
        return raw_verification.request_kind == "recheck"
    if isinstance(raw_verification, Mapping):
        return raw_verification.get("request_kind") == "recheck" or (
            raw_verification.get("recheck_of") is not None
        )
    return False


def extract_recheck_request(
    raw_verification: Any,
) -> VerificationRequest | None:
    """Parse ``verification`` when it represents a recheck request."""
    if not is_recheck_mapping(raw_verification):
        return None
    if isinstance(raw_verification, VerificationRequest):
        return raw_verification
    try:
        parsed = VerificationRequest.model_validate(raw_verification)
    except ValidationError:
        raise fail("recheck_mixed_request") from None
    if parsed.request_kind != "recheck" or parsed.recheck_of is None:
        raise fail("recheck_mixed_request")
    return parsed


def validate_recheck_only_arguments(arguments: Mapping[str, Any]) -> None:
    """Enforce the strict recheck-only argument allowlist."""
    if not set(arguments).issubset(ALLOWED_RECHECK_ARGUMENT_KEYS):
        raise fail("recheck_mixed_request")
    if "locale" in arguments and arguments["locale"] not in {
        None,
        "en-US",
        "zh-CN",
    }:
        raise fail("recheck_mixed_request")


def extract_v2_recheck_request(
    arguments: Mapping[str, Any],
) -> VerificationRequest | None:
    """Extract and validate a recheck-only Execution V2 command."""
    req = extract_recheck_request(arguments.get("verification"))
    if req is None:
        return None
    validate_recheck_only_arguments(arguments)
    return req


def is_covered_recheck_agent(agent: str) -> bool:
    """Return whether ``agent`` is eligible for C3 historical rechecks."""
    return agent.strip().lower() in COVERED_RECHECK_SLUGS


def recheck_error_status_code(reason_code: str) -> int:
    """Map a sanitized recheck failure code to its HTTP status code."""
    return _STATUS_BY_CODE.get(reason_code, 409)


def recheck_error_to_safe_api_error(
    exc: RecheckPrerequisiteError,
) -> SafeApiError:
    """Convert ``RecheckPrerequisiteError`` to a safe ``SafeApiError``."""
    return SafeApiError(
        status_code=recheck_error_status_code(exc.reason_code),
        code=exc.reason_code,
        message=exc.message,
        stage="claim_recheck",
        retryable=False,
    )


def build_recheck_runtime_from_state(
    app_state: Any, db_path: str
) -> RecheckRuntime:
    """Resolve optional recheck DI seams from ``app.state`` with defaults."""
    registry = getattr(app_state, "c3_recheck_registry", None)
    if registry is None:
        store = getattr(app_state, "claim_evidence_store", None)
        if not isinstance(store, ClaimEvidenceStore):
            store = ClaimEvidenceStore(
                db_path, default_claim_evidence_storage_root(db_path)
            )
        registry = StoreBackedRecheckRegistry(store, db_path)
    return RecheckRuntime(
        registry=registry,
        material_access_factory=getattr(
            app_state, "c3_material_access_factory", None
        ),
        answer_loader=getattr(app_state, "c3_answer_loader", None),
        verifier=getattr(app_state, "c3_recheck_verifier", None),
        policy=getattr(app_state, "c3_recheck_policy", None),
        access_resolver=getattr(app_state, "c3_recheck_access_resolver", None),
    )


def _wrap_material_access_factory(
    runtime: RecheckRuntime,
) -> (
    Callable[
        [AccessContext, RegisteredVerificationSource], MaterialAccess | None
    ]
    | None
):
    factory = runtime.material_access_factory
    if not callable(factory):
        return None

    def _build(
        access: AccessContext, source: RegisteredVerificationSource
    ) -> MaterialAccess | None:
        candidate = factory(access, source)
        return candidate if isinstance(candidate, MaterialAccess) else None

    return _build


def format_recheck_envelope(
    run: VerificationRun,
    access: AccessContext,
    store: ClaimEvidenceStore,
    *,
    idempotent_replay: bool = False,
    binding: PublishBinding | None = None,
) -> dict[str, Any]:
    """Encode an immutable recheck run into its public channel envelope."""
    assert run.bundle is not None
    encoded = encode_delivery(
        run,
        DEFAULT_CHANNEL_INLINE_LIMIT_BYTES,
        access,
        options=DeliveryEncodeOptions(store=store, binding=binding),
    )
    return {
        "object": "claim_evidence.recheck",
        "status": "succeeded",
        "verification_id": run.verification_id,
        "record_kind": "recheck",
        "parent_verification_id": run.parent_verification_id,
        "agent": run.plan.agent,
        "answer_identity": run.bundle.answer_identity.model_dump(mode="json"),
        "claim_delivery": encoded,
        "idempotent_replay": idempotent_replay,
        "d32_applied": False,
    }


async def execute_recheck_envelope(
    source_id: str,
    access: AccessContext,
    runtime: RecheckRuntime,
    options: RecheckCallOptions | None = None,
) -> dict[str, Any]:
    """Execute one pre-routed recheck and format its encoded delivery."""
    opts = options if options is not None else RecheckCallOptions()
    if opts.expected_agent is not None:
        try:
            normalize_agent(opts.expected_agent)
        except ValueError:
            raise fail("recheck_agent_mismatch", source_id) from None
    if opts.allowed_agents is not None:
        if not opts.allowed_agents:
            raise fail("recheck_agent_mismatch", source_id)
        for raw_agent in opts.allowed_agents:
            try:
                normalize_agent(raw_agent)
            except ValueError:
                raise fail("recheck_agent_mismatch", source_id) from None
    kwargs: RecheckKwargs = {
        "source_registry": runtime.registry,
        "material_access_factory": _wrap_material_access_factory(runtime),
        "answer_loader": runtime.answer_loader,
        "expected_agent": opts.expected_agent,
        "allowed_agents": opts.allowed_agents,
        "verifier": runtime.verifier,
        "idempotency_key": opts.idempotency_key,
        "policy": runtime.policy,
        "publish_binding": opts.binding,
    }
    outcome = await recheck_detailed(source_id, access, **kwargs)
    return format_recheck_envelope(
        outcome.run,
        access,
        runtime.registry.store,
        idempotent_replay=outcome.idempotent_replay,
        binding=opts.binding,
    )


def validate_v2_admission_recheck(
    agent_slug: str, arguments: Mapping[str, Any]
) -> None:
    """Validate V2 admission recheck commands before reserving any row."""
    try:
        req = extract_v2_recheck_request(arguments)
    except RecheckPrerequisiteError as exc:
        raise recheck_error_to_safe_api_error(exc) from exc
    if req is None:
        return
    if (
        agent_slug != EXPERT_ROUTER_AGENT_SLUG
        and not is_covered_recheck_agent(agent_slug)
    ):
        raise SafeApiError(
            status_code=403,
            code="recheck_agent_mismatch",
            message="Requested agent does not support historical recheck.",
            stage="claim_recheck",
            retryable=False,
        )


def guard_entrypoint_recheck(arguments: Mapping[str, Any]) -> None:
    """Block mixed or unhandled recheck commands before Runtime START."""
    if not is_recheck_mapping(arguments.get("verification")):
        return
    extract_v2_recheck_request(arguments)
    raise ValueError(
        "recheck commands must execute through the dedicated recheck path"
    )


async def dispatch_v2_recheck(
    dispatch: V2RecheckDispatch,
) -> dict[str, Any] | None:
    """Intercept pure V2 recheck commands before routing or generation."""
    try:
        req = extract_v2_recheck_request(dispatch.arguments)
        if req is None:
            return None
        assert req.recheck_of is not None
        expected_agent: str | None = None
        if dispatch.agent_slug != EXPERT_ROUTER_AGENT_SLUG:
            if not is_covered_recheck_agent(dispatch.agent_slug):
                raise fail("recheck_agent_mismatch", req.recheck_of)
            expected_agent = dispatch.agent_slug
        runtime = build_recheck_runtime_from_state(
            dispatch.app_state, dispatch.db_path
        )
        access = _resolve_v2_access(
            dispatch.app_state, dispatch.owner, dispatch.execution_id
        )
        return await execute_recheck_envelope(
            req.recheck_of,
            access,
            runtime,
            RecheckCallOptions(
                expected_agent=expected_agent,
                idempotency_key=dispatch.execution_id,
            ),
        )
    except RecheckPrerequisiteError as exc:
        raise recheck_error_to_safe_api_error(exc) from exc


def _resolve_v2_access(
    app_state: Any, owner: str | None, execution_id: str | None
) -> AccessContext:
    if not isinstance(owner, str) or not owner.strip():
        raise fail("recheck_access_revoked")
    resolver = getattr(app_state, "c3_recheck_access_resolver", None)
    if callable(resolver):
        ctx = resolver(
            RecheckAccessRequest(
                owner_id=owner,
                channel="v2",
                execution_id=execution_id,
            )
        )
        if isinstance(ctx, AccessContext) and ctx.owner_id == owner:
            return ctx
    return AccessContext(owner_id=owner)


__all__ = [
    "ALLOWED_RECHECK_ARGUMENT_KEYS",
    "COVERED_RECHECK_SLUGS",
    "RecheckAccessRequest",
    "RecheckCallOptions",
    "RecheckRuntime",
    "V2RecheckDispatch",
    "build_recheck_runtime_from_state",
    "dispatch_v2_recheck",
    "execute_recheck_envelope",
    "extract_recheck_request",
    "extract_v2_recheck_request",
    "format_recheck_envelope",
    "guard_entrypoint_recheck",
    "is_covered_recheck_agent",
    "is_present_value",
    "is_recheck_mapping",
    "recheck_error_status_code",
    "recheck_error_to_safe_api_error",
    "validate_recheck_only_arguments",
    "validate_v2_admission_recheck",
]
