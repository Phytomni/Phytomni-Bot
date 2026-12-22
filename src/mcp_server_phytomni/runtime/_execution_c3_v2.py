# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal Execution V2 helpers for C3 claim-evidence publication."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from typing import Any, Final, Literal

from ..agents.shared.claim_verification._primary_hooks import (
    PrimaryVerificationContext,
    current_primary_verification,
    primary_verification_scope,
)
from ..agents.shared.claim_verification._recheck_support import (
    RecheckPrerequisiteError,
)
from ..agents.shared.claim_verification.types import (
    AccessContext,
    VerificationRun,
)
from ..contracts.claim_evidence import (
    AnswerIdentityV2,
    EvidenceBundle,
    EvidenceRef,
)
from ._execution_c3_http_v2 import (
    CLAIM_EVIDENCE_ARTIFACT_NAME,
    CLAIM_EVIDENCE_ARTIFACT_ROLE,
    CLAIM_EVIDENCE_MEDIA_TYPE,
    claim_evidence_delivery_ref,
)
from .claim_recheck_store import (
    InitialManifestInput,
    register_initial_manifest,
)
from .claim_store import (
    ClaimAccessDeniedError,
    ClaimEvidenceStore,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    ClaimStoreError,
    ClaimStoreIntegrityError,
    PublishBinding,
)
from .execution_event_limits import DEFAULT_EXECUTION_EVENT_LIMITS
from .execution_journal_v2 import (
    EventStatus,
    ExecutionEventType,
    ExecutionEventV2,
    MessagePublicPayload,
)
from .execution_json_artifact_v2 import (
    ExecutionJsonArtifactStore,
    publish_outcome_artifacts,
)
from .execution_runtime_contracts import (
    ClaimEvidenceManifestHint,
    ClaimEvidencePublication,
    DriverOutcome,
    ExecutionCommand,
    ExecutionContext,
    ExecutionRuntimeError,
    ExecutionServices,
)
from .execution_runtime_support_v2 import (
    RuntimeEventPublication,
    assistant_message_id,
    message_content_and_sha256,
    message_event_summary_and_token,
)
from .execution_target_store_v2 import (
    ExecutionTargetBindingConflictError,
    ExecutionTargetBindingV2,
    ExecutionTargetStore,
)
from .public_execution_safety import (
    PublicExecutionDataError,
    validate_public_execution_value,
)

C3_VERIFIED_AGENTS: Final[frozenset[str]] = frozenset(
    {"knowledge", "brief_gene", "review"}
)
_MAX_MESSAGE_CHUNK_CHARS: Final[int] = 8192
_MAX_REASON_LEN: Final[int] = 256
_EVENT_ID_PLACEHOLDER: Final[str] = "e" * 64
_OCCURRED_AT_PLACEHOLDER: Final[str] = "2026-12-31T23:59:59.999999+00:00"
_SAFE_REASON_CHARS: Final[set[str]] = set(
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._:-"
)

ClaimEvidenceState = Literal["reference", "unavailable"]


@dataclass(frozen=True, slots=True)
class _ChunkSlice:
    text: str
    base_offset: int
    chunk_index: int
    chunk_count: int
    is_final: bool


@dataclass(frozen=True, slots=True)
class _BoundIdentity:
    execution_id: str
    message_id: str
    output_revision: int
    content_sha256: str


@dataclass(frozen=True, slots=True)
class C3MessagePlanInput:
    """Inputs required to chunk a message carrying C3 state within 16 KiB."""

    context: ExecutionContext
    outcome: DriverOutcome
    body: tuple[str, str, str, tuple[Mapping[str, str | bool], ...]]
    operation_token: str
    claim_state: tuple[
        ClaimEvidenceState | None, EvidenceRef | None, str | None
    ]
    max_event_bytes: int = DEFAULT_EXECUTION_EVENT_LIMITS.max_event_bytes

    @property
    def message_id(self) -> str:
        """Return reserved message ID."""
        return self.body[0]

    @property
    def content(self) -> str:
        """Return raw visible answer content."""
        return self.body[1]

    @property
    def content_sha256(self) -> str:
        """Return SHA-256 hex digest of raw UTF-8 content."""
        return self.body[2]

    @property
    def references(self) -> tuple[Mapping[str, str | bool], ...]:
        """Return unrelated literature references."""
        return self.body[3]


@dataclass(frozen=True, slots=True)
class _ResolvedC3Outcome:
    state: ClaimEvidenceState
    ref: EvidenceRef | None
    unavailable_reason: str | None


@dataclass(frozen=True, slots=True)
class C3PublishStores:
    """Collaborating stores used during publish-after-storage C3 emission."""

    claim_store: ClaimEvidenceStore | None
    target_store: ExecutionTargetStore | None
    json_store: ExecutionJsonArtifactStore | None


@dataclass(frozen=True, slots=True)
class C3PublishContext:
    """Per-call identity and journal hooks for C3 outcome publication."""

    context: ExecutionContext
    outcome: DriverOutcome
    command: ExecutionCommand
    operation_token: str
    admitted_message_id: str | None
    append_publication: Callable[
        [ExecutionContext, RuntimeEventPublication], None
    ]
    max_event_bytes: int = DEFAULT_EXECUTION_EVENT_LIMITS.max_event_bytes


@dataclass(frozen=True, slots=True)
class C3RuntimeDispatch:
    """Runtime dependencies forwarded when publishing a C3 outcome."""

    context: ExecutionContext
    outcome: DriverOutcome
    command: ExecutionCommand
    operation_token: str
    journal: Any
    reservations: Any
    stores: tuple[Any, Any, Any, Any]


def is_c3_verified_agent(agent_slug: str) -> bool:
    """Return whether ``agent_slug`` is eligible for C3 primary checks."""
    return agent_slug in C3_VERIFIED_AGENTS


def _sanitize_unavailable_reason(raw: str | None, fallback: str) -> str:
    if not raw or not raw.strip():
        return fallback
    cleaned = raw.strip()
    if len(cleaned) > _MAX_REASON_LEN or any(
        ch not in _SAFE_REASON_CHARS for ch in cleaned
    ):
        return fallback
    try:
        validate_public_execution_value(cleaned, max_string_chars=256)
    except PublicExecutionDataError:
        return fallback
    return cleaned


def _store_error_reason(exc: BaseException) -> str:
    if isinstance(exc, ClaimStoreConflictError):
        return "claim_evidence_conflict"
    if isinstance(exc, ClaimRecordExpiredError):
        return "claim_evidence_expired"
    if isinstance(exc, ClaimAccessDeniedError):
        return _sanitize_unavailable_reason(
            exc.reason_code, "claim_evidence_access_denied"
        )
    if isinstance(exc, ClaimStoreIntegrityError):
        return "claim_evidence_integrity_failed"
    if isinstance(exc, ClaimStoreError):
        return _sanitize_unavailable_reason(
            exc.reason_code, "claim_evidence_storage_unavailable"
        )
    return "claim_evidence_storage_unavailable"


def validate_message_claim_evidence(payload: MessagePublicPayload) -> None:
    """Validate closed tri-state C3 fields on ``MessagePublicPayload``."""
    state = payload.claim_evidence_state
    ref = payload.claim_evidence_ref
    reason = payload.claim_evidence_unavailable_reason
    if state is None:
        if ref is not None or reason is not None:
            raise ValueError("claim_evidence_state_required")
        return
    if payload.chunk_index != payload.chunk_count - 1:
        raise ValueError("claim_evidence_requires_final_chunk")
    if state == "reference":
        if ref is None or reason is not None:
            raise ValueError("claim_evidence_reference_invalid")
        identity = ref.answer_identity
        if identity.kind != "v2":
            raise ValueError("claim_evidence_requires_v2_identity")
        if (
            identity.message_id != payload.message_id
            or identity.output_revision != payload.output_revision
            or identity.answer_sha256 != payload.content_sha256
        ):
            raise ValueError("claim_evidence_identity_mismatch")
        return
    if ref is not None or reason is None or not reason.strip():
        raise ValueError("claim_evidence_unavailable_invalid")


def validate_event_claim_evidence(event: ExecutionEventV2) -> None:
    """Verify V2 event execution ID matches any attached ``EvidenceRef``."""
    payload = event.public_payload
    if not isinstance(payload, MessagePublicPayload):
        return
    ref = payload.claim_evidence_ref
    if ref is None:
        return
    if (
        ref.answer_identity.kind != "v2"
        or ref.answer_identity.execution_id != event.execution_id
    ):
        raise ValueError("claim_evidence_execution_mismatch")


def _candidate_event_dict(
    plan: C3MessagePlanInput,
    chunk: _ChunkSlice,
) -> dict[str, Any]:
    completed = plan.outcome.terminal and chunk.is_final
    output_revision = max(1, plan.outcome.provider_revision)
    event_type = (
        ExecutionEventType.MESSAGE_COMPLETED
        if completed
        else ExecutionEventType.MESSAGE_SNAPSHOT
    )
    payload: dict[str, Any] = {
        "output_revision": output_revision,
        "message_id": plan.message_id,
        "source_message_id": plan.message_id,
        "base_offset": chunk.base_offset,
        "offset": chunk.base_offset + len(chunk.text),
        "total_length": len(plan.content),
        "chunk_index": chunk.chunk_index,
        "chunk_count": chunk.chunk_count,
        "content_sha256": plan.content_sha256,
        "text": chunk.text,
    }
    state, ref, unavail = plan.claim_state
    if chunk.is_final:
        if completed and plan.references:
            payload["references"] = [dict(item) for item in plan.references]
        if state is not None:
            payload["claim_evidence_state"] = state
            if ref is not None:
                payload["claim_evidence_ref"] = ref.model_dump(mode="json")
            if unavail is not None:
                payload["claim_evidence_unavailable_reason"] = unavail
    summary_text, token = message_event_summary_and_token(
        plan.operation_token,
        output_revision,
        chunk.chunk_index,
        completed=completed,
    )
    key = f"runtime:{plan.context.current_span_id}:{event_type.value}:{token}"
    return {
        "schema_version": 2,
        "event_id": _EVENT_ID_PLACEHOLDER,
        "execution_id": plan.context.execution_id,
        "seq": 999_999,
        "type": event_type.value,
        "status": plan.outcome.status.value,
        "occurred_at": _OCCURRED_AT_PLACEHOLDER,
        "source": "message",
        "span_id": plan.context.current_span_id,
        "parent_span_id": plan.context.parent_span_id,
        "work_unit_id": None,
        "attempt": 1,
        "summary": {"key": event_type.value, "text": summary_text},
        "public_payload": payload,
        "target": None,
        "idempotency_key": key,
    }


def _encoded_utf8_len(event_dict: Mapping[str, Any]) -> int:
    return len(
        json.dumps(event_dict, ensure_ascii=False).encode(
            "utf-8", errors="strict"
        )
    )


def _max_fitting_prefix(
    plan: C3MessagePlanInput,
    bounds: tuple[int, int],
    reserve: tuple[int, int],
) -> int:
    start, high = bounds
    reserve_index, reserve_count = reserve
    low = start + 1
    best = start
    while low <= high:
        mid = (low + high) // 2
        chunk = _ChunkSlice(
            text=plan.content[start:mid],
            base_offset=len(plan.content),
            chunk_index=reserve_index,
            chunk_count=reserve_count,
            is_final=False,
        )
        size = _encoded_utf8_len(_candidate_event_dict(plan, chunk))
        if size <= plan.max_event_bytes:
            best = mid
            low = mid + 1
        else:
            high = mid - 1
    return best


def _split_c3_chunks(plan: C3MessagePlanInput) -> tuple[str, ...]:
    reserve_count = max(10_000, len(plan.content) + 1)
    reserve_index = reserve_count - 1
    empty_chunk = _ChunkSlice(
        text="",
        base_offset=len(plan.content),
        chunk_index=reserve_index,
        chunk_count=reserve_count,
        is_final=True,
    )
    if _encoded_utf8_len(_candidate_event_dict(plan, empty_chunk)) > (
        plan.max_event_bytes
    ):
        raise ExecutionRuntimeError("claim_evidence_event_too_large")
    if not plan.content:
        return ("",)
    chunks: list[str] = []
    pos = 0
    total = len(plan.content)
    while pos < total:
        high = min(total, pos + _MAX_MESSAGE_CHUNK_CHARS)
        if high == total:
            tail = _ChunkSlice(
                text=plan.content[pos:total],
                base_offset=pos,
                chunk_index=reserve_index,
                chunk_count=reserve_count,
                is_final=True,
            )
            if _encoded_utf8_len(_candidate_event_dict(plan, tail)) <= (
                plan.max_event_bytes
            ):
                chunks.append(plan.content[pos:total])
                return tuple(chunks)
        end = _max_fitting_prefix(
            plan, (pos, high), (reserve_index, reserve_count)
        )
        if end <= pos:
            raise ExecutionRuntimeError("claim_evidence_event_too_large")
        chunks.append(plan.content[pos:end])
        pos = end
        if pos == total:
            chunks.append("")
            return tuple(chunks)
    return tuple(chunks)


def build_c3_message_publications(
    plan: C3MessagePlanInput,
) -> tuple[RuntimeEventPublication, ...]:
    """Build ordered message events guaranteed <= ``max_event_bytes``."""
    chunks = _split_c3_chunks(plan)
    output_revision = max(1, plan.outcome.provider_revision)
    chunk_count = len(chunks)
    base_offset = 0
    publications: list[RuntimeEventPublication] = []
    for chunk_index, text in enumerate(chunks):
        is_final = chunk_index == chunk_count - 1
        completed = plan.outcome.terminal and is_final
        event_dict = _candidate_event_dict(
            plan,
            _ChunkSlice(text, base_offset, chunk_index, chunk_count, is_final),
        )
        if _encoded_utf8_len(event_dict) > plan.max_event_bytes:
            raise ExecutionRuntimeError("claim_evidence_event_too_large")
        event_type = (
            ExecutionEventType.MESSAGE_COMPLETED
            if completed
            else ExecutionEventType.MESSAGE_SNAPSHOT
        )
        summary_text, token = message_event_summary_and_token(
            plan.operation_token,
            output_revision,
            chunk_index,
            completed=completed,
        )
        publications.append(
            RuntimeEventPublication(
                event_type=event_type,
                status=EventStatus(plan.outcome.status.value),
                payload=dict(event_dict["public_payload"]),
                summary=(event_type.value, summary_text),
                operation_token=token,
                source="message",
            )
        )
        base_offset += len(text)
    return tuple(publications)


def _bundle_matches_identity(
    bundle: EvidenceBundle,
    expected: _BoundIdentity,
) -> str | None:
    identity = bundle.answer_identity
    if not isinstance(identity, AnswerIdentityV2):
        return "answer_identity_mismatch"
    checks = (
        (
            identity.execution_id,
            expected.execution_id,
            "answer_identity_mismatch",
        ),
        (identity.message_id, expected.message_id, "message_id_mismatch"),
        (
            identity.output_revision,
            expected.output_revision,
            "output_revision_mismatch",
        ),
        (
            identity.answer_sha256,
            expected.content_sha256,
            "answer_sha256_mismatch",
        ),
    )
    for actual, target, reason in checks:
        if actual != target:
            return reason
    return None


def _preflight_c3_publish(
    pub: ClaimEvidencePublication,
    stores: C3PublishStores,
    expected: _BoundIdentity,
) -> str | None:
    if pub.bundle is None:
        return _sanitize_unavailable_reason(
            pub.unavailable_reason, "claim_evidence_unavailable"
        )
    if stores.claim_store is None:
        return "claim_evidence_store_unavailable"
    if stores.target_store is None:
        return "target_store_unavailable"
    return _bundle_matches_identity(pub.bundle, expected)


def _publish_c3_record(
    pub: ClaimEvidencePublication,
    call: C3PublishContext,
    stores: C3PublishStores,
    expected: _BoundIdentity,
) -> _ResolvedC3Outcome:
    reason = _preflight_c3_publish(pub, stores, expected)
    if reason is not None:
        return _ResolvedC3Outcome(
            state="unavailable", ref=None, unavailable_reason=reason
        )
    assert (
        pub.bundle is not None
        and stores.claim_store is not None
        and stores.target_store is not None
    )
    access = pub.access or AccessContext(
        owner_id=call.context.owner_ref,
        tenant_id=None,
        material_permissions=frozenset(),
    )
    binding = PublishBinding(
        run_id=call.context.run_id,
        expires_at=pub.expires_at,
        ttl_seconds=pub.ttl_seconds,
    )
    try:
        ref = stores.claim_store.publish(pub.bundle, access, binding=binding)
        hint = pub.manifest
        with suppress(
            RecheckPrerequisiteError, sqlite3.Error, OSError, ValueError
        ):
            register_initial_manifest(
                stores.claim_store,
                InitialManifestInput(
                    source_id=pub.bundle.verification_id,
                    access=access,
                    agent=(
                        hint.agent
                        if hint is not None and hint.agent
                        else call.context.agent.slug
                    ),
                    bundle=pub.bundle,
                    corpus=hint.corpus if hint is not None else None,
                    segment_digests=(
                        hint.segment_digests if hint is not None else None
                    ),
                    material_access=(
                        hint.material_access if hint is not None else None
                    ),
                ),
            )
    except (ClaimStoreError, OSError, sqlite3.Error, ValueError) as exc:
        return _ResolvedC3Outcome(
            state="unavailable",
            ref=None,
            unavailable_reason=_store_error_reason(exc),
        )
    return _ResolvedC3Outcome(
        state="reference", ref=ref, unavailable_reason=None
    )


def _bind_c3_target(
    ref: EvidenceRef,
    call: C3PublishContext,
    target_store: ExecutionTargetStore,
) -> str | None:
    target_binding = ExecutionTargetBindingV2(
        owner=call.context.owner_ref,
        execution_id=call.context.execution_id,
        kind="artifact",
        target_id=ref.id,
        role=CLAIM_EVIDENCE_ARTIFACT_ROLE,
        name=CLAIM_EVIDENCE_ARTIFACT_NAME,
        media_type=CLAIM_EVIDENCE_MEDIA_TYPE,
        size_bytes=ref.size_bytes,
        delivery_ref=claim_evidence_delivery_ref(
            ref.verification_id, ref.view_id
        ),
    )
    try:
        target_store.put(target_binding)
    except (
        ExecutionTargetBindingConflictError,
        LookupError,
        OSError,
        sqlite3.Error,
    ):
        return "claim_evidence_target_unavailable"
    return None


def _build_resolved_publications(
    call: C3PublishContext,
    body: tuple[str, str, str, tuple[Mapping[str, str | bool], ...]],
    resolved: _ResolvedC3Outcome,
) -> tuple[RuntimeEventPublication, ...]:
    return build_c3_message_publications(
        C3MessagePlanInput(
            context=call.context,
            outcome=call.outcome,
            body=body,
            operation_token=call.operation_token,
            claim_state=(
                resolved.state,
                resolved.ref,
                resolved.unavailable_reason,
            ),
            max_event_bytes=call.max_event_bytes,
        )
    )


def publish_outcome_with_c3(
    call: C3PublishContext,
    stores: C3PublishStores,
) -> None:
    """Persist C3 evidence & target before emitting final message ref."""
    result = call.outcome.result
    if result is None or result.claim_evidence is None:
        return
    content, content_sha256 = message_content_and_sha256(result)
    if not content:
        publish_outcome_artifacts(
            json_store=stores.json_store,
            target_store=stores.target_store,
            context=call.context,
            outcome=call.outcome,
            append_publication=call.append_publication,
        )
        return
    message_id = assistant_message_id(
        call.context,
        call.command,
        admitted_message_id=call.admitted_message_id,
    )
    output_revision = max(1, call.outcome.provider_revision)
    expected = _BoundIdentity(
        call.context.execution_id,
        message_id,
        output_revision,
        content_sha256,
    )
    body = (message_id, content, content_sha256, result.references)
    resolved = _publish_c3_record(
        result.claim_evidence, call, stores, expected
    )
    publications = _build_resolved_publications(call, body, resolved)
    if resolved.ref is not None and stores.target_store is not None:
        bind_error = _bind_c3_target(resolved.ref, call, stores.target_store)
        if bind_error is not None:
            resolved = _ResolvedC3Outcome(
                state="unavailable",
                ref=None,
                unavailable_reason=bind_error,
            )
            publications = _build_resolved_publications(call, body, resolved)
    for publication in publications:
        call.append_publication(call.context, publication)
    publish_outcome_artifacts(
        json_store=stores.json_store,
        target_store=stores.target_store,
        context=call.context,
        outcome=call.outcome,
        append_publication=call.append_publication,
    )
    if resolved.ref is not None:
        call.append_publication(
            call.context,
            RuntimeEventPublication(
                event_type=ExecutionEventType.ARTIFACT_PUBLISHED,
                status=EventStatus(call.outcome.status.value),
                payload={
                    "name": CLAIM_EVIDENCE_ARTIFACT_NAME,
                    "media_type": CLAIM_EVIDENCE_MEDIA_TYPE,
                    "size_bytes": resolved.ref.size_bytes,
                },
                summary=(
                    "result.claim_evidence.published",
                    "Claim evidence published",
                ),
                operation_token=f"resource:artifact:{resolved.ref.id}",
                source="artifact",
                target={"kind": "artifact", "id": resolved.ref.id},
            ),
        )


def resolve_driver_v2_identity(
    context: ExecutionContext,
    command: ExecutionCommand,
    services: ExecutionServices,
    *,
    output_revision: int = 1,
) -> tuple[str, str, int]:
    """Resolve reserved ``(execution_id, message_id, output_revision)``."""
    reservations = getattr(services, "reservations", None)
    reader = getattr(reservations, "admitted_assistant_message_id", None)
    raw_admitted = (
        reader(owner=context.owner_ref, execution_id=context.execution_id)
        if callable(reader)
        else None
    )
    admitted = raw_admitted if isinstance(raw_admitted, str) else None
    msg_id = assistant_message_id(
        context, command, admitted_message_id=admitted
    )
    return (context.execution_id, msg_id, max(1, output_revision))


def _publication_from_run(run: VerificationRun) -> ClaimEvidencePublication:
    if run.bundle is not None:
        return ClaimEvidencePublication(
            bundle=run.bundle,
            manifest=ClaimEvidenceManifestHint(
                agent=run.plan.agent, corpus=run.corpus
            ),
        )
    reason = (
        run.delivery.unavailable_reason if run.delivery is not None else None
    )
    return ClaimEvidencePublication(
        unavailable_reason=reason or "verification_incomplete"
    )


def _publication_from_private(value: Any) -> ClaimEvidencePublication | None:
    if value is None:
        return None
    if type(value).__name__ == "PrivateInvocation" and hasattr(value, "value"):
        value = value.value
    if isinstance(value, EvidenceBundle):
        return ClaimEvidencePublication(bundle=value)
    if isinstance(value, VerificationRun):
        return _publication_from_run(value)
    if isinstance(value, Mapping):
        pending = value.get("c3_pending_approval")
        if isinstance(pending, Mapping):
            bundle = pending.get("bundle")
            if isinstance(bundle, EvidenceBundle):
                return ClaimEvidencePublication(bundle=bundle)
            reason = pending.get("unavailable_reason")
            if isinstance(reason, str):
                return ClaimEvidencePublication(unavailable_reason=reason)
    return None


def propagate_driver_claim_evidence(
    context: ExecutionContext,
    outcome: DriverOutcome,
    recorded_runs: Sequence[VerificationRun],
) -> DriverOutcome:
    """Attach captured C3 evidence strictly for eligible public agents."""
    result = outcome.result
    if result is None or not is_c3_verified_agent(context.agent.slug):
        if result is not None and result.claim_evidence is not None:
            return replace(
                outcome, result=replace(result, claim_evidence=None)
            )
        return outcome
    if result.claim_evidence is not None:
        return outcome
    pub: ClaimEvidencePublication | None = None
    if recorded_runs:
        pub = _publication_from_run(recorded_runs[-1])
    else:
        pub = _publication_from_private(result.private_value)
    if pub is None:
        return outcome
    return replace(outcome, result=replace(result, claim_evidence=pub))


def _reconcile_default_scope_revision(
    outcome: DriverOutcome,
    default_identity: tuple[str, str, int],
) -> DriverOutcome:
    result = outcome.result
    target_rev = max(1, outcome.provider_revision)
    if (
        result is None
        or result.claim_evidence is None
        or result.claim_evidence.bundle is None
        or target_rev == default_identity[2]
    ):
        return outcome
    bundle = result.claim_evidence.bundle
    identity = bundle.answer_identity
    if (
        not isinstance(identity, AnswerIdentityV2)
        or (
            identity.execution_id,
            identity.message_id,
            identity.output_revision,
        )
        != default_identity
    ):
        return outcome
    rebound = bundle.model_copy(
        update={
            "answer_identity": identity.model_copy(
                update={"output_revision": target_rev}
            )
        }
    )
    return replace(
        outcome,
        result=replace(
            result,
            claim_evidence=replace(result.claim_evidence, bundle=rebound),
        ),
    )


async def execute_driver_with_c3(
    handler: Callable[
        [ExecutionContext, ExecutionCommand, ExecutionServices],
        Awaitable[DriverOutcome],
    ],
    context: ExecutionContext,
    command: ExecutionCommand,
    services: ExecutionServices,
) -> DriverOutcome:
    """Run one driver handler under C3 capture scope for eligible agents."""
    if not is_c3_verified_agent(context.agent.slug):
        outcome = await handler(context, command, services)
        if not isinstance(outcome, DriverOutcome):
            raise ExecutionRuntimeError("invalid_driver_outcome")
        return propagate_driver_claim_evidence(context, outcome, ())
    active = current_primary_verification()
    default_identity: tuple[str, str, int] | None = None
    if active is not None:
        start_len = len(active.recorded_runs)
        outcome = await handler(context, command, services)
        recorded = tuple(active.recorded_runs[start_len:])
    else:
        default_identity = resolve_driver_v2_identity(
            context, command, services
        )
        pctx = PrimaryVerificationContext(v2_identity=default_identity)
        with primary_verification_scope(pctx):
            outcome = await handler(context, command, services)
        recorded = tuple(pctx.recorded_runs)
    if not isinstance(outcome, DriverOutcome):
        raise ExecutionRuntimeError("invalid_driver_outcome")
    propagated = propagate_driver_claim_evidence(context, outcome, recorded)
    if default_identity is None:
        return propagated
    return _reconcile_default_scope_revision(propagated, default_identity)


def publish_c3_from_runtime(
    dispatch: C3RuntimeDispatch,
    append_publication: Callable[
        [ExecutionContext, RuntimeEventPublication], None
    ],
) -> None:
    """Invoke C3 publish-after-storage using Runtime collaborators."""
    limits = getattr(
        getattr(dispatch.journal, "_settings", None),
        "limits",
        DEFAULT_EXECUTION_EVENT_LIMITS,
    )
    admitted = dispatch.reservations.admitted_assistant_message_id(
        owner=dispatch.context.owner_ref,
        execution_id=dispatch.context.execution_id,
    )
    publish_outcome_with_c3(
        C3PublishContext(
            context=dispatch.context,
            outcome=dispatch.outcome,
            command=dispatch.command,
            operation_token=dispatch.operation_token,
            admitted_message_id=admitted,
            append_publication=append_publication,
            max_event_bytes=min(
                DEFAULT_EXECUTION_EVENT_LIMITS.max_event_bytes,
                limits.max_event_bytes,
            ),
        ),
        C3PublishStores(
            dispatch.stores[3], dispatch.stores[0], dispatch.stores[2]
        ),
    )


__all__ = [
    "C3MessagePlanInput",
    "C3PublishContext",
    "C3PublishStores",
    "C3RuntimeDispatch",
    "C3_VERIFIED_AGENTS",
    "ClaimEvidenceState",
    "build_c3_message_publications",
    "execute_driver_with_c3",
    "is_c3_verified_agent",
    "propagate_driver_claim_evidence",
    "publish_c3_from_runtime",
    "publish_outcome_with_c3",
    "resolve_driver_v2_identity",
    "validate_event_claim_evidence",
    "validate_message_claim_evidence",
]
