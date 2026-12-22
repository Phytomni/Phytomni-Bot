# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests covering C3 V2 helper validation, error mapping, and edges."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from tests.support.c3_store_helpers import (
    MutableClock,
    build_bundle,
    make_claim,
    make_material,
    make_row,
    sha256_text,
)
from tests.support.execution_projection_v2 import execution_message_payload

from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as primary_hooks,
)
from mcp_server_phytomni.agents.shared.claim_verification.request import (
    resolve_request,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
    Delivery,
    VerificationOutputs,
    VerificationRecordMeta,
    VerificationRun,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    EvidenceBundle,
)
from mcp_server_phytomni.public_agent_catalog import public_agent_spec
from mcp_server_phytomni.runtime._execution_c3_v2 import (
    C3PublishContext,
    C3PublishStores,
    execute_driver_with_c3,
    propagate_driver_claim_evidence,
    publish_outcome_with_c3,
    resolve_driver_v2_identity,
    validate_event_claim_evidence,
    validate_message_claim_evidence,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimEvidenceStore,
    ClaimRecordExpiredError,
    ClaimStoreConflictError,
    ClaimStoreError,
    ClaimStoreIntegrityError,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionJournalValidationError,
    ExecutionStatus,
    MessagePublicPayload,
    parse_execution_event_v2,
)
from mcp_server_phytomni.runtime.execution_projection_v2 import (
    apply_execution_event_v2,
    empty_execution_projection_v2,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ClaimEvidencePublication,
    DriverOutcome,
    ExecutionCommand,
    ExecutionContext,
    ExecutionRuntimeError,
    TransportNeutralResult,
)
from mcp_server_phytomni.runtime.execution_target_store_v2 import (
    SQLiteExecutionTargetStore,
)


def _bundle(
    *,
    execution_id: str = "exec-u1",
    message_id: str = "msg-u1",
    output_revision: int = 1,
    answer: str = "OsSYN1 boosts stem length.",
    non_v2: bool = False,
) -> EvidenceBundle:
    identity: AnswerIdentityV2 | AnswerIdentityNonV2 = (
        AnswerIdentityNonV2(
            kind="non_v2",
            answer_id="ans-u1",
            answer_sha256=sha256_text(answer),
        )
        if non_v2
        else AnswerIdentityV2(
            kind="v2",
            execution_id=execution_id,
            message_id=message_id,
            output_revision=output_revision,
            answer_sha256=sha256_text(answer),
        )
    )
    claim = make_claim(1)
    return build_bundle(
        identity,
        "ver-u1",
        (make_material("doc-pub"),),
        (claim,),
        (make_row(claim.claim_id, claim.text),),
    )


def _ctx(slug: str = "knowledge") -> ExecutionContext:
    spec = public_agent_spec(slug)
    assert spec is not None
    return ExecutionContext(
        owner_ref="alice",
        execution_id="exec-u1",
        fingerprint_version=1,
        fingerprint="1" * 64,
        agent=spec,
        root_span_id="span-root",
        current_span_id="span-root",
        transport="http",
    )


def _publish_ref(tmp_path: Path, bundle: EvidenceBundle) -> Any:
    db_path = tmp_path / "u.db"
    SQLiteExecutionReservationRepository(str(db_path)).reserve(
        execution_id="exec-u1",
        owner="alice",
        command=ExecutionCommand(agent_slug="knowledge", arguments={"q": "x"}),
        fingerprint="1" * 64,
        fingerprint_version=1,
    )
    store = ClaimEvidenceStore(db_path, tmp_path / "c3", clock=MutableClock())
    return (
        db_path,
        store,
        store.publish(
            bundle,
            AccessContext(
                owner_id="alice",
                tenant_id=None,
                material_permissions=frozenset(),
            ),
        ),
    )


def test_validate_message_and_event_claim_evidence_rejects_mismatches(
    tmp_path: Path,
) -> None:
    """Reject non-final refs, non-v2 refs, bad reasons, and wrong exec ID."""
    answer = "OsSYN1 boosts stem length."
    _db, _store, ref = _publish_ref(tmp_path, _bundle(answer=answer))
    base: dict[str, Any] = execution_message_payload(
        answer, output_revision=1, message_id="msg-u1"
    )
    cases = (
        {
            **base,
            "chunk_count": 2,
            "claim_evidence_state": "reference",
            "claim_evidence_ref": ref,
        },
        {
            **base,
            "message_id": "msg-other",
            "claim_evidence_state": "reference",
            "claim_evidence_ref": ref,
        },
        {
            **base,
            "claim_evidence_state": "unavailable",
            "claim_evidence_unavailable_reason": "   ",
        },
        {
            **base,
            "claim_evidence_state": "unavailable",
            "claim_evidence_ref": ref,
            "claim_evidence_unavailable_reason": "boom",
        },
    )
    for bad in cases:
        with pytest.raises(ValueError):
            validate_message_claim_evidence(
                MessagePublicPayload.model_construct(**bad)
            )
    event_raw = {
        "schema_version": 2,
        "idempotency_key": "evt-x-1",
        "event_id": "evt-x",
        "execution_id": "exec-other",
        "target": None,
        "seq": 1,
        "type": "message.completed",
        "public_payload": {
            **base,
            "claim_evidence_state": "reference",
            "claim_evidence_ref": ref.model_dump(mode="json"),
        },
        "status": "succeeded",
        "occurred_at": "2026-12-22T01:00:00Z",
        "source": "message",
        "span_id": "span-u1",
        "parent_span_id": None,
        "work_unit_id": None,
        "attempt": 1,
        "summary": {"key": "message.completed", "text": "Message completed"},
    }
    with pytest.raises(ExecutionJournalValidationError, match="invalid_event"):
        parse_execution_event_v2(event_raw)
    event_raw["execution_id"] = "exec-u1"
    validate_event_claim_evidence(parse_execution_event_v2(event_raw))


@pytest.mark.parametrize(
    ("exc", "expected_reason"),
    [
        (ClaimStoreConflictError("dup"), "claim_evidence_conflict"),
        (ClaimRecordExpiredError("exp"), "claim_evidence_expired"),
        (ClaimAccessDeniedError("owner_mismatch"), "owner_mismatch"),
        (ClaimStoreIntegrityError("bad"), "claim_evidence_integrity_failed"),
        (ClaimStoreError("custom_code"), "custom_code"),
        (
            ClaimStoreError("/secret/path"),
            "claim_evidence_storage_unavailable",
        ),
    ],
)
def test_publish_maps_store_errors_and_preflight_failures(
    tmp_path: Path,
    exc: Exception,
    expected_reason: str,
) -> None:
    """Preflight and ClaimStoreError failures emit safe unavailable codes."""
    db_path, store, _ref = _publish_ref(tmp_path, _bundle())
    events: list[Any] = []

    class _FailStore(ClaimEvidenceStore):
        def publish(self, bundle: Any, access: Any, **kwargs: Any) -> Any:
            del bundle, access, kwargs
            raise exc

    fail_store = _FailStore(db_path, tmp_path / "c3", clock=MutableClock())
    call = C3PublishContext(
        context=_ctx(),
        outcome=DriverOutcome(
            status=ExecutionStatus.SUCCEEDED,
            provider_revision=1,
            result=TransportNeutralResult(
                answer="OsSYN1 boosts stem length.",
                claim_evidence=ClaimEvidencePublication(bundle=_bundle()),
            ),
        ),
        command=ExecutionCommand(
            agent_slug="knowledge",
            arguments={"__assistant_message_id": "msg-u1"},
        ),
        operation_token="op",
        admitted_message_id=None,
        append_publication=lambda _ctx_arg, pub: events.append(pub),
    )
    publish_outcome_with_c3(
        call,
        C3PublishStores(
            fail_store, SQLiteExecutionTargetStore(str(db_path)), None
        ),
    )
    assert events[-1].payload["claim_evidence_state"] == "unavailable"
    assert (
        events[-1].payload["claim_evidence_unavailable_reason"]
        == expected_reason
    )
    # Missing stores, unavailable_reason-only, identity mismatch, empty answer.
    for pub, stores, want in (
        (
            ClaimEvidencePublication(unavailable_reason="C:\\bad\\path"),
            C3PublishStores(store, None, None),
            "claim_evidence_unavailable",
        ),
        (
            ClaimEvidencePublication(bundle=_bundle()),
            C3PublishStores(None, None, None),
            "claim_evidence_store_unavailable",
        ),
        (
            ClaimEvidencePublication(bundle=_bundle()),
            C3PublishStores(store, None, None),
            "target_store_unavailable",
        ),
        (
            ClaimEvidencePublication(bundle=_bundle(non_v2=True)),
            C3PublishStores(
                store, SQLiteExecutionTargetStore(str(db_path)), None
            ),
            "answer_identity_mismatch",
        ),
        (
            ClaimEvidencePublication(bundle=_bundle(message_id="msg-bad")),
            C3PublishStores(
                store, SQLiteExecutionTargetStore(str(db_path)), None
            ),
            "message_id_mismatch",
        ),
    ):
        assert _publish_preflight_reason(call.command, pub, stores) == want


def _publish_preflight_reason(
    command: ExecutionCommand,
    pub: ClaimEvidencePublication,
    stores: C3PublishStores,
) -> str:
    collected: list[Any] = []
    publish_outcome_with_c3(
        C3PublishContext(
            context=_ctx(),
            outcome=DriverOutcome(
                status=ExecutionStatus.SUCCEEDED,
                provider_revision=1,
                result=TransportNeutralResult(
                    answer="OsSYN1 boosts stem length.",
                    claim_evidence=pub,
                ),
            ),
            command=command,
            operation_token="op2",
            admitted_message_id=None,
            append_publication=lambda _c, p: collected.append(p),
        ),
        stores,
    )
    return str(collected[-1].payload["claim_evidence_unavailable_reason"])


@dataclass
class PrivateInvocation:
    """Test double matching PrivateInvocation unwrapping shape."""

    value: Any


def test_propagate_driver_claim_evidence_variants() -> None:
    """Unwrap PrivateInvocation, VerificationRun, Bundle, Review pending."""
    bundle = _bundle()
    run_no_bundle = VerificationRun(
        plan=resolve_request("review", None, None),
        outputs=VerificationOutputs(
            delivery=Delivery(
                delivery_state="unavailable",
                can_deliver_answer=True,
                degraded=True,
                unavailable_reason="storage_missing",
            )
        ),
        meta=VerificationRecordMeta(verification_id="ver-nb"),
    )
    ctx = _ctx("review")
    for private_val, want_bundle, want_reason in (
        (PrivateInvocation(value=bundle), bundle, None),
        (run_no_bundle, None, "storage_missing"),
        ({"c3_pending_approval": {"bundle": bundle}}, bundle, None),
        (
            {"c3_pending_approval": {"unavailable_reason": "draft_gap"}},
            None,
            "draft_gap",
        ),
        ("plain", None, None),
    ):
        outcome = DriverOutcome.succeeded(
            TransportNeutralResult(answer="x", private_value=private_val)
        )
        updated = propagate_driver_claim_evidence(ctx, outcome, ())
        assert updated.result is not None
        if want_bundle is None and want_reason is None:
            assert updated.result.claim_evidence is None
        else:
            assert updated.result.claim_evidence is not None
            assert updated.result.claim_evidence.bundle == want_bundle
            assert (
                updated.result.claim_evidence.unavailable_reason == want_reason
            )
    empty_out = DriverOutcome.succeeded(
        TransportNeutralResult(
            answer="",
            claim_evidence=ClaimEvidencePublication(bundle=bundle),
        )
    )
    seen: list[Any] = []
    publish_outcome_with_c3(
        C3PublishContext(
            context=_ctx(),
            outcome=empty_out,
            command=ExecutionCommand(agent_slug="knowledge", arguments={}),
            operation_token="empty",
            admitted_message_id=None,
            append_publication=lambda _c, p: seen.append(p),
        ),
        C3PublishStores(None, None, None),
    )
    assert not seen


def test_event_too_large_does_not_register_target_binding(
    tmp_path: Path,
) -> None:
    """Event overflow raises before target_store.put registers any binding."""
    db_path = tmp_path / "overflow.db"
    SQLiteExecutionReservationRepository(str(db_path)).reserve(
        execution_id="exec-u1",
        owner="alice",
        command=ExecutionCommand(agent_slug="knowledge", arguments={}),
        fingerprint="1" * 64,
        fingerprint_version=1,
    )
    store = ClaimEvidenceStore(db_path, tmp_path / "c3", clock=MutableClock())
    recorded_puts: list[Any] = []

    class _SpyTargetStore(SQLiteExecutionTargetStore):
        def put(self, binding: Any) -> Any:
            recorded_puts.append(binding)
            return super().put(binding)

    target_store = _SpyTargetStore(str(db_path))
    events: list[Any] = []
    call = C3PublishContext(
        context=_ctx(),
        outcome=DriverOutcome(
            status=ExecutionStatus.SUCCEEDED,
            provider_revision=1,
            result=TransportNeutralResult(
                answer="OsSYN1 boosts stem length.",
                claim_evidence=ClaimEvidencePublication(bundle=_bundle()),
            ),
        ),
        command=ExecutionCommand(
            agent_slug="knowledge",
            arguments={"__assistant_message_id": "msg-u1"},
        ),
        operation_token="op-overflow",
        admitted_message_id=None,
        append_publication=lambda _c, p: events.append(p),
        max_event_bytes=512,
    )
    with pytest.raises(
        ExecutionRuntimeError, match="claim_evidence_event_too_large"
    ):
        publish_outcome_with_c3(
            call, C3PublishStores(store, target_store, None)
        )
    assert not events
    assert not recorded_puts


async def test_execute_driver_with_c3_reconciles_provider_revision() -> None:
    """Default scope reconciles output_revision when provider returns >= 2."""
    ctx = _ctx("knowledge")
    cmd = ExecutionCommand(
        agent_slug="knowledge",
        arguments={"__assistant_message_id": "msg-u1"},
    )
    services: Any = object()
    assert resolve_driver_v2_identity(
        ctx, cmd, services, output_revision=3
    ) == (
        "exec-u1",
        "msg-u1",
        3,
    )
    observed: list[tuple[str, str, int]] = []

    async def _handler(
        _ctx: ExecutionContext,
        _cmd: ExecutionCommand,
        _svc: Any,
    ) -> DriverOutcome:
        active = primary_hooks.current_primary_verification()
        assert active is not None and active.v2_identity is not None
        observed.append(active.v2_identity)
        exec_id, msg_id, rev = active.v2_identity
        bundle = _bundle(
            execution_id=exec_id, message_id=msg_id, output_revision=rev
        )
        run = VerificationRun(
            plan=resolve_request("knowledge", None, None),
            outputs=VerificationOutputs(bundle=bundle),
            meta=VerificationRecordMeta(verification_id="ver-u1"),
        )
        active.recorded_runs.append(run)
        return DriverOutcome(
            status=ExecutionStatus.SUCCEEDED,
            provider_revision=2,
            result=TransportNeutralResult(answer="OsSYN1 boosts stem length."),
        )

    assert primary_hooks.current_primary_verification() is None
    outcome = await execute_driver_with_c3(_handler, ctx, cmd, services)
    assert observed == [("exec-u1", "msg-u1", 1)]
    assert outcome.result is not None
    assert outcome.result.claim_evidence is not None
    assert outcome.result.claim_evidence.bundle is not None
    assert outcome.result.claim_evidence.bundle.answer_identity.kind == "v2"
    assert (
        outcome.result.claim_evidence.bundle.answer_identity.output_revision
        == 2
    )


def test_projection_upgrades_unavailable_to_reference_at_equal_position(
    tmp_path: Path,
) -> None:
    """Equal (revision, offset) upgrades unavailable->reference, never down."""
    _db, _store, ref = _publish_ref(tmp_path, _bundle())
    text = "OsSYN1 boosts stem length."
    base_payload: dict[str, Any] = execution_message_payload(
        text, output_revision=1, message_id="msg-u1"
    )

    def _event(seq: int, extra: dict[str, Any]) -> Any:
        return parse_execution_event_v2(
            {
                "schema_version": 2,
                "idempotency_key": f"evt-eq-{seq}",
                "event_id": f"evt-eq-{seq}",
                "execution_id": "exec-u1",
                "target": None,
                "seq": seq,
                "type": "message.completed",
                "public_payload": {**base_payload, **extra},
                "status": "succeeded",
                "occurred_at": "2026-12-22T01:00:00Z",
                "source": "message",
                "span_id": "span-u1",
                "parent_span_id": None,
                "work_unit_id": None,
                "attempt": 1,
                "summary": {"key": "message.completed", "text": "done"},
            }
        )

    proj = empty_execution_projection_v2("exec-u1")
    proj = apply_execution_event_v2(
        proj,
        _event(
            1,
            {
                "claim_evidence_state": "unavailable",
                "claim_evidence_unavailable_reason": "storage_retry",
            },
        ),
    )
    assert proj.claim_evidence_state == "unavailable"
    assert proj.claim_evidence_unavailable_reason == "storage_retry"
    proj = apply_execution_event_v2(
        proj,
        _event(
            2,
            {
                "claim_evidence_state": "reference",
                "claim_evidence_ref": ref.model_dump(mode="json"),
            },
        ),
    )
    assert proj.claim_evidence_state == "reference"
    assert proj.claim_evidence_ref == ref
    assert proj.claim_evidence_unavailable_reason is None
    proj = apply_execution_event_v2(
        proj,
        _event(
            3,
            {
                "claim_evidence_state": "unavailable",
                "claim_evidence_unavailable_reason": "late_failure",
            },
        ),
    )
    assert proj.claim_evidence_state == "reference"
    assert proj.claim_evidence_ref == ref
    assert proj.claim_evidence_unavailable_reason is None
