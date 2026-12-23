# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C3 v2 AG-UI stream carrier, event emission, and MCP handler scopes."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from typing import Any

from ..agents.review.claim_review_publisher import (
    current_review_publisher,
    review_publisher_scope,
)
from ..agents.shared.claim_verification._primary_hooks import (
    PrimaryVerificationContext,
    current_primary_verification,
    refine_primary_verification_scope,
)
from ..agents.shared.claim_verification.request import (
    ClarificationRequiredError,
    extract_verification_intent,
    normalize_agent,
    resolve_request,
    sanitize_brief_gene_identifier,
)
from ..agents.shared.claim_verification.types import (
    AccessContext,
    AdmissionOptions,
    VerificationPlan,
    VerificationRun,
)
from ..contracts.claim_evidence import (
    LEGACY_ALIAS_KEYS,
    ClaimEvidenceContractError,
    EvidenceRef,
    VerificationRequest,
)
from ..runtime._execution_c3_http_v2 import (
    default_claim_evidence_storage_root,
)
from ..runtime.claim_review_store_publisher import StoreBackedReviewPublisher
from ..runtime.claim_store import ClaimEvidenceStore, PublishBinding
from ..runtime.request_context import current_request_user
from ..runtime.task_manager import resolve_tasks_db_path
from ._claim_resources import (
    DEFAULT_CLAIM_RESOURCE_REGISTRY,
    ClaimResourceRegistry,
)
from .formatting._c3_rebind import rebind_run_for_cited_payload
from .formatting._claim_delivery_codec import (
    extract_v2_delivery_mapping,
    is_v2_claim_delivery,
    reconstruct_delivery_payload,
    reject_legacy_aliases,
    to_agui_claim_evidence_event,
)
from .formatting.claim_delivery import (
    DEFAULT_CHANNEL_INLINE_LIMIT_BYTES,
    DeliveryEncodeOptions,
    encode_delivery,
)
from .formatting.models import (
    FormattedToolResult,
    replace_claim_evidence_artifact,
)


@dataclass(slots=True)
class StreamClaimState:
    """Mutable claim-evidence state accumulated over one AG-UI stream."""

    claim_evidence: list[Mapping[str, Any]] | None = None
    claim_inventory: list[Mapping[str, Any]] | None = None
    claim_delivery: dict[str, Any] | None = None


def record_claim_evidence_event(carrier: Any, value: Any) -> None:
    """Record a ``phyto.claim_evidence`` custom event, rejecting aliases."""
    if not isinstance(value, Mapping):
        return
    for key in value:
        if key in LEGACY_ALIAS_KEYS:
            raise ClaimEvidenceContractError("invalid_format", f"$.{key}")
    is_v2 = is_v2_claim_delivery(value)
    if is_v2 or "claim_evidence" not in value:
        reject_legacy_aliases(value)
    state: StreamClaimState = carrier.claim_state
    if is_v2:
        rebuilt = reconstruct_delivery_payload(value)
        state.claim_delivery = rebuilt
        if rebuilt["delivery_state"] == "inline":
            state.claim_inventory = [
                dict(item) for item in rebuilt["claim_inventory"]
            ]
            state.claim_evidence = [
                dict(item) for item in rebuilt["claim_evidence"]
            ]
        else:
            state.claim_inventory = None
            state.claim_evidence = None
        return
    raw_inv = value.get("claim_inventory")
    if isinstance(raw_inv, Sequence) and not isinstance(raw_inv, (str, bytes)):
        state.claim_inventory = [
            dict(item) for item in raw_inv if isinstance(item, Mapping)
        ]
    raw_items = value.get("claim_evidence")
    if isinstance(raw_items, Sequence) and not isinstance(
        raw_items, (str, bytes)
    ):
        state.claim_evidence = [
            dict(item) for item in raw_items if isinstance(item, Mapping)
        ]


def mapping_list_from(value: Any, key: str) -> list[Mapping[str, Any]]:
    """Extract a list of mapping entries under ``key`` from a payload."""
    if not isinstance(value, Mapping):
        return []
    items = value.get(key)
    if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
        return []
    return [dict(item) for item in items if isinstance(item, Mapping)]


def record_stream_custom_event(carrier: Any, event: Any) -> None:
    """Capture terminal reference, evidence, and follow-up payloads."""
    name = event.data.get("name")
    value = event.data.get("value")
    if name == "phyto.references":
        carrier.references = mapping_list_from(value, "doc_list")
    elif name == "phyto.claim_evidence":
        record_claim_evidence_event(carrier, value)
    elif (
        name == "phyto.follow_up"
        and isinstance(value, Sequence)
        and not isinstance(value, (str, bytes))
    ):
        carrier.follow_up_questions = [str(item) for item in value]


def apply_stream_claim_evidence(
    carrier: Any, formatted: dict[str, Any], result: dict[str, Any]
) -> None:
    """Populate terminal stream result while preserving explicit empty v2."""
    state: StreamClaimState = carrier.claim_state
    if isinstance(state.claim_delivery, Mapping):
        rebuilt = reconstruct_delivery_payload(state.claim_delivery)
        for key, value in rebuilt.items():
            formatted[key] = value
        return
    if state.claim_inventory is not None:
        formatted["claim_inventory"] = [
            dict(item) for item in state.claim_inventory
        ]
    if state.claim_evidence is not None:
        formatted["claim_evidence"] = [
            dict(item) for item in state.claim_evidence
        ]
        if state.claim_evidence:
            result["execution"] = replace_claim_evidence_artifact(
                None, state.claim_evidence
            )


def build_claim_evidence_event_value(
    formatted: FormattedToolResult,
) -> dict[str, Any] | None:
    """Build the ``phyto.claim_evidence`` payload with no legacy aliases."""
    delivery = getattr(formatted, "claim_delivery", None)
    if isinstance(delivery, Mapping):
        return to_agui_claim_evidence_event(delivery)
    inv = getattr(formatted, "claim_inventory", None)
    if inv is not None:
        return {
            "claim_inventory": [dict(item) for item in inv],
            "claim_evidence": [
                dict(item) for item in formatted.claim_evidence
            ],
        }
    if formatted.claim_evidence:
        return {
            "claim_evidence": [dict(item) for item in formatted.claim_evidence]
        }
    return None


def public_claim_result_for_tool(
    tool_name: str,
    value: Any,
    formatted: FormattedToolResult,
    base_result: dict[str, Any],
) -> dict[str, Any]:
    """Attach v2 delivery metadata or legacy inline artifact to V2 result."""
    del tool_name
    if getattr(formatted, "claim_delivery", None) is not None:
        return base_result
    if formatted.claim_evidence:
        raw_exec = value.get("execution") if isinstance(value, Mapping) else {}
        base_result["execution"] = replace_claim_evidence_artifact(
            raw_exec, formatted.claim_evidence
        )
    return base_result


def _canonical_access(
    access: AccessContext | None, default_owner: str
) -> AccessContext:
    if isinstance(access, AccessContext):
        return access
    return AccessContext(
        owner_id=current_request_user() or default_owner,
        tenant_id=None,
        material_permissions=frozenset(),
    )


def resolve_mcp_verification_plan(
    agent: str,
    user_query: str,
    verification: VerificationRequest | None,
    private_state: Mapping[str, Any],
) -> VerificationPlan:
    """Resolve explicit/NL verification intent for one MCP handler call."""
    prelocked = private_state.get("verification_plan")
    if isinstance(prelocked, VerificationPlan):
        if agent == "brief_gene" and verification is not None:
            sanitize_brief_gene_identifier(user_query, verification)
        return prelocked
    canonical = normalize_agent(agent)
    if canonical == "brief_gene":
        if verification is not None:
            sanitize_brief_gene_identifier(user_query, verification)
        intent = None
    else:
        intent = extract_verification_intent(user_query)
    return resolve_request(
        canonical,
        intent,
        verification,
        options=AdmissionOptions(),
    )


def format_notice_payload(
    reason_code: str,
    message: str,
    **flags: Any,
) -> dict[str, Any]:
    """Return a structured non-mutating notice payload for MCP callers."""
    return {
        **flags,
        "reason_code": reason_code,
        "message": message,
        "choices": [
            {
                "role": "assistant",
                "message": {"content": message},
            }
        ],
    }


def clarification_result(exc: ClarificationRequiredError) -> dict[str, Any]:
    """Return a structured non-mutating clarification payload for MCP."""
    return format_notice_payload(
        exc.reason_code, exc.message, clarification_required=True
    )


def _active_mcp_session(request_ctx_var: Any) -> Any | None:
    if request_ctx_var is None:
        return None
    try:
        return request_ctx_var.get().session
    except LookupError:
        return None


@dataclass(frozen=True, slots=True)
class DeliveryAttachmentConfig:
    """Optional delivery-encoding and MCP resource registration settings."""

    store: ClaimEvidenceStore | None = None
    access: AccessContext | None = None
    run_id: str | None = None
    session: Any | None = None
    registry: ClaimResourceRegistry = DEFAULT_CLAIM_RESOURCE_REGISTRY
    limit_bytes: int = DEFAULT_CHANNEL_INLINE_LIMIT_BYTES


def encode_and_register_run(
    run: VerificationRun, config: DeliveryAttachmentConfig
) -> dict[str, Any]:
    """Encode ``run`` via ``encode_delivery`` and register MCP ref views."""
    db_path = resolve_tasks_db_path()
    store = (
        config.store
        if config.store is not None
        else ClaimEvidenceStore(
            db_path, default_claim_evidence_storage_root(db_path)
        )
    )
    access = _canonical_access(config.access, "mcp-local")
    binding = PublishBinding(run_id=config.run_id) if config.run_id else None
    encoded = encode_delivery(
        run,
        config.limit_bytes,
        access,
        options=DeliveryEncodeOptions(store=store, binding=binding),
    )
    if (
        encoded.get("delivery_state") == "reference"
        and config.session is not None
        and "claim_evidence_ref" in encoded
    ):
        ref = EvidenceRef.model_validate(encoded["claim_evidence_ref"])
        config.registry.register(
            session=config.session,
            store=store,
            ref=ref,
            access=access,
        )
    return encoded


def attach_recorded_delivery(
    payload: Any,
    *,
    ctx: PrimaryVerificationContext | None = None,
    config: DeliveryAttachmentConfig | None = None,
) -> Any:
    """Attach the latest recorded C3 v2 delivery onto a message response."""
    active_ctx = current_primary_verification() if ctx is None else ctx
    if active_ctx is None or not active_ctx.recorded_runs:
        return payload
    if not isinstance(payload, Mapping):
        return payload
    choices = payload.get("choices")
    if not isinstance(choices, Sequence) or not choices:
        return payload
    first = choices[0]
    if not isinstance(first, Mapping) or not isinstance(
        first.get("message"), Mapping
    ):
        return payload
    msg = first["message"]
    if is_v2_claim_delivery(msg) or is_v2_claim_delivery(
        msg.get("claim_delivery")
    ):
        return payload
    cfg = config if config is not None else DeliveryAttachmentConfig()
    latest_run = rebind_run_for_cited_payload(
        active_ctx.recorded_runs[-1], payload
    )
    if latest_run is not active_ctx.recorded_runs[-1]:
        active_ctx.recorded_runs[-1] = latest_run
    encoded = encode_and_register_run(latest_run, cfg)
    updated_choices = list(choices)
    updated_first = dict(first)
    updated_msg = dict(msg)
    updated_msg["claim_delivery"] = encoded
    updated_first["message"] = updated_msg
    updated_choices[0] = updated_first
    updated_payload = dict(payload)
    updated_payload["choices"] = updated_choices
    return updated_payload


def attach_merged_mcp_delivery(
    state: Mapping[str, Any],
    merge_fn: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    run_id: str | None = None,
    request_ctx_var: Any = None,
    session: Any = None,
) -> dict[str, Any]:
    """Promote ``main_response``, merge intermediate state, attach delivery."""
    copy = dict(state)
    main = copy.get("main_response")
    if not copy.get("final_response") and isinstance(main, Mapping) and main:
        copy["final_response"] = main
    return attach_mcp_delivery(
        merge_fn(copy),
        run_id=run_id,
        request_ctx_var=request_ctx_var,
        session=session,
    )


def attach_mcp_delivery(
    result: Any,
    *,
    run_id: str | None,
    request_ctx_var: Any = None,
    access: AccessContext | None = None,
    session: Any = None,
) -> Any:
    """Encode recorded MCP run and register session resource when present."""
    ctx = current_primary_verification()
    if ctx is None or not ctx.recorded_runs:
        return result
    active_session = (
        session
        if session is not None
        else _active_mcp_session(request_ctx_var)
    )
    active_access = (
        access
        if access is not None
        else ctx.verify_kwargs.get("access_context")
    )
    return attach_recorded_delivery(
        result,
        ctx=ctx,
        config=DeliveryAttachmentConfig(
            access=active_access, run_id=run_id, session=active_session
        ),
    )


@contextmanager
def mcp_verification_scope(
    agent: str,
    plan: VerificationPlan,
    *,
    run_id: str | None = None,
    access: AccessContext | None = None,
) -> Iterator[PrimaryVerificationContext]:
    """Bind primary verification scope (and real Review store when absent)."""
    resolved_access = _canonical_access(access, "mcp-local")
    with ExitStack() as stack:
        active_primary = stack.enter_context(
            refine_primary_verification_scope(
                plan=plan, access=resolved_access
            )
        )
        if agent == "review" and current_review_publisher() is None:
            db_path = resolve_tasks_db_path()
            store = ClaimEvidenceStore(
                db_path, default_claim_evidence_storage_root(db_path)
            )
            publisher = StoreBackedReviewPublisher(
                store,
                resolved_access,
                binding=PublishBinding(run_id=run_id) if run_id else None,
            )
            stack.enter_context(review_publisher_scope(publisher))
        yield active_primary


def seed_verification_state(
    initial_state: Mapping[str, Any],
    args: Any,
    private_state: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Attach optional verification request/plan seed without altering IDs."""
    seeded = dict(initial_state)
    verification = getattr(args, "verification", None)
    if verification is not None:
        seeded["verification_request"] = verification.model_dump(mode="json")
    if isinstance(private_state, Mapping):
        plan = private_state.get("verification_plan")
        if plan is not None:
            seeded["verification_plan"] = plan
    return seeded


def resolve_stdio_plan_for_tool(
    tool_name: str, args: Any, private_state: Mapping[str, Any] | None = None
) -> tuple[str, VerificationPlan] | None:
    """Return ``(canonical_agent, plan)`` for C3-covered stdio tools."""
    slug_map = {
        "KnowledgeAgent": "knowledge",
        "ReviewAgent": "review",
        "BriefGeneAgent": "brief_gene",
    }
    agent = slug_map.get(tool_name)
    if agent is None:
        return None
    query = str(getattr(args, "user_query", "") or "")
    verification = getattr(args, "verification", None)
    plan = resolve_mcp_verification_plan(
        agent, query, verification, private_state or {}
    )
    return agent, plan


def chunk_content_delta(chunk: Mapping[str, Any]) -> str:
    """Return the assistant content delta from one provider chunk."""
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    return content if isinstance(content, str) else ""


def extract_v2_from_message(
    message: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Thin re-export avoiding duplicate v2 detection helpers."""
    return extract_v2_delivery_mapping(message)


__all__ = [
    "DeliveryAttachmentConfig",
    "StreamClaimState",
    "apply_stream_claim_evidence",
    "attach_mcp_delivery",
    "attach_merged_mcp_delivery",
    "attach_recorded_delivery",
    "build_claim_evidence_event_value",
    "chunk_content_delta",
    "clarification_result",
    "encode_and_register_run",
    "extract_v2_from_message",
    "format_notice_payload",
    "mapping_list_from",
    "mcp_verification_scope",
    "public_claim_result_for_tool",
    "record_claim_evidence_event",
    "record_stream_custom_event",
    "resolve_mcp_verification_plan",
    "resolve_stdio_plan_for_tool",
    "seed_verification_state",
]
