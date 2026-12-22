# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C3 v2 AG-UI stream carrier, event emission, and MCP handler scopes."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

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
    normalize_agent,
    resolve_request,
    sanitize_brief_gene_identifier,
)
from ..agents.shared.claim_verification.types import (
    AccessContext,
    AdmissionOptions,
    VerificationPlan,
)
from ..contracts.claim_evidence import (
    LEGACY_ALIAS_KEYS,
    ClaimEvidenceContractError,
    VerificationRequest,
)
from ..runtime._execution_c3_http_v2 import (
    default_claim_evidence_storage_root,
)
from ..runtime.claim_review_store_publisher import StoreBackedReviewPublisher
from ..runtime.claim_store import ClaimEvidenceStore, PublishBinding
from ..runtime.request_context import current_request_user
from ..runtime.task_manager import resolve_tasks_db_path
from .formatting._claim_delivery_codec import (
    extract_v2_delivery_mapping,
    is_v2_claim_delivery,
    reconstruct_delivery_payload,
    to_agui_claim_evidence_event,
)
from .formatting.models import (
    FormattedToolResult,
    replace_claim_evidence_artifact,
)


@dataclass(slots=True)
class StreamClaimState:
    """Mutable claim-evidence state accumulated over one AG-UI stream."""

    claim_evidence: list[Mapping[str, Any]] = field(default_factory=list)
    claim_inventory: list[Mapping[str, Any]] | None = None
    claim_delivery: dict[str, Any] | None = None


def record_claim_evidence_event(carrier: Any, value: Any) -> None:
    """Record a ``phyto.claim_evidence`` custom event, rejecting aliases."""
    if not isinstance(value, Mapping):
        return
    if any(alias in value for alias in LEGACY_ALIAS_KEYS):
        raise ClaimEvidenceContractError("invalid_format", "claims")
    state: StreamClaimState = carrier.claim_state
    if is_v2_claim_delivery(value):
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
            state.claim_evidence = []
        return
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
    if state.claim_evidence:
        formatted["claim_evidence"] = [
            dict(item) for item in state.claim_evidence
        ]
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


def clarification_result(exc: ClarificationRequiredError) -> dict[str, Any]:
    """Return a structured non-mutating clarification payload for MCP."""
    return {
        "clarification_required": True,
        "reason_code": exc.reason_code,
        "message": exc.message,
        "choices": [
            {
                "role": "assistant",
                "message": {"content": exc.message},
            }
        ],
    }


@contextmanager
def mcp_verification_scope(
    agent: str,
    plan: VerificationPlan,
    *,
    run_id: str | None = None,
) -> Iterator[None]:
    """Bind primary verification scope (and real Review store when absent)."""
    active_primary = current_primary_verification()
    primary_cm = (
        None
        if active_primary is not None
        else primary_verification_scope(PrimaryVerificationContext(plan=plan))
    )
    publisher_cm = None
    if agent == "review" and current_review_publisher() is None:
        db_path = resolve_tasks_db_path()
        owner = current_request_user() or "mcp-local"
        store = ClaimEvidenceStore(
            db_path, default_claim_evidence_storage_root(db_path)
        )
        publisher = StoreBackedReviewPublisher(
            store,
            AccessContext(owner_id=owner, tenant_id=None),
            binding=PublishBinding(run_id=run_id) if run_id else None,
        )
        publisher_cm = review_publisher_scope(publisher)
    if primary_cm is not None:
        primary_cm.__enter__()
    try:
        if publisher_cm is not None:
            publisher_cm.__enter__()
        try:
            yield
        finally:
            if publisher_cm is not None:
                publisher_cm.__exit__(None, None, None)
    finally:
        if primary_cm is not None:
            primary_cm.__exit__(None, None, None)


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


def extract_v2_from_message(
    message: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Thin re-export avoiding duplicate v2 detection helpers."""
    return extract_v2_delivery_mapping(message)


__all__ = [
    "StreamClaimState",
    "apply_stream_claim_evidence",
    "build_claim_evidence_event_value",
    "clarification_result",
    "extract_v2_from_message",
    "mapping_list_from",
    "mcp_verification_scope",
    "public_claim_result_for_tool",
    "record_claim_evidence_event",
    "record_stream_custom_event",
    "resolve_mcp_verification_plan",
    "seed_verification_state",
]
