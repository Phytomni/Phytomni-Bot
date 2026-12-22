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
    propagate_driver_claim_evidence,
    publish_outcome_with_c3,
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
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.execution_runtime_contracts import (
    ClaimEvidencePublication,
    DriverOutcome,
    ExecutionCommand,
    ExecutionContext,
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
    base: dict[str, Any] = {
        "output_revision": 1,
        "message_id": "msg-u1",
        "source_message_id": "msg-u1",
        "base_offset": 0,
        "offset": len(answer),
        "total_length": len(answer),
        "chunk_index": 0,
        "chunk_count": 1,
        "content_sha256": sha256_text(answer),
        "text": answer,
    }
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
