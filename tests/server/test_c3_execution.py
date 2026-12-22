# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server tests for C3 Execution V2 publication, sizing, and drivers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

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
from tests.support.execution_runtime_v2 import build_local_graph_runtime_stack

from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as primary_hooks,
)
from mcp_server_phytomni.agents.shared.claim_verification.request import (
    resolve_request,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
    FrozenAnswer,
    VerificationOutputs,
    VerificationRecordMeta,
    VerificationRun,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityV2,
    ClaimEvidenceRow,
    EvidenceAssociation,
    EvidenceBundle,
    EvidenceRef,
    MaterialSummaryEntry,
)
from mcp_server_phytomni.public_agent_catalog import public_agent_spec
from mcp_server_phytomni.runtime._execution_c3_v2 import (
    C3MessagePlanInput,
    build_c3_message_publications,
)
from mcp_server_phytomni.runtime.claim_store import ClaimEvidenceStore
from mcp_server_phytomni.runtime.execution_drivers_v2 import (
    LocalGraphDriver,
    ResumableGraphDriver,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionEventType,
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
    DriverOperation,
    DriverOutcome,
    ExecutionArtifactRef,
    ExecutionCommand,
    ExecutionContext,
    ExecutionRuntimeError,
    ExecutionServices,
    TransportNeutralResult,
)
from mcp_server_phytomni.runtime.execution_runtime_v2 import ExecutionRuntime
from mcp_server_phytomni.runtime.execution_target_store_v2 import (
    ExecutionTargetBindingV2,
    SQLiteExecutionTargetStore,
)
from mcp_server_phytomni.runtime.execution_work_store_v2 import (
    SQLiteExecutionWorkRepository,
)

pytestmark = pytest.mark.server

_OWNER = "alice"
_MSG_ID = "msg-c3-001"
_EXEC_ID = "exec-c3-v2-001"
_MAX_EVENT_BYTES = 16_384


def _make_v2_bundle(
    *,
    execution_id: str = _EXEC_ID,
    output_revision: int = 1,
    answer: str = "OsSYN1 boosts stem length [1].",
    verification_id: str = "ver-c3-001",
    flags: tuple[bool, bool, int, int] = (False, False, 2, 0),
) -> EvidenceBundle:
    upload, with_conflict, claim_count, pad_chars = flags
    identity = AnswerIdentityV2(
        kind="v2",
        execution_id=execution_id,
        message_id=_MSG_ID,
        output_revision=output_revision,
        answer_sha256=sha256_text(answer),
    )
    materials: list[MaterialSummaryEntry] = [make_material("doc-pub")]
    if upload:
        materials.append(
            make_material("doc-upload", version="v2", upload=True)
        )
    claims = tuple(
        make_claim(idx, flags=(with_conflict and idx == 1, upload, upload))
        for idx in range(1, claim_count + 1)
    )
    rows: list[ClaimEvidenceRow] = [
        make_row(claims[0].claim_id, claims[0].text)
    ]
    if upload:
        rows.append(
            make_row(
                claims[0].claim_id,
                claims[0].text,
                target=("doc-upload", "private_vault_sec7#p3"),
                relation_and_scope=("contradicts", "original_citation"),
                private_meta=(
                    "Private counter-evidence excerpt.",
                    "Secret Upload Title",
                    "doc-upload",
                ),
            )
        )
    elif with_conflict:
        rows.append(
            make_row(
                claims[0].claim_id,
                claims[0].text,
                target=("doc-pub", "p9"),
                relation_and_scope=("contradicts", "same_round_other"),
            )
        )
    if pad_chars > 0:
        rows.append(
            ClaimEvidenceRow(
                claim_id=claims[0].claim_id,
                text=claims[0].text,
                doc_id="doc-pub",
                version="v1",
                version_source="upstream",
                version_byte_length=None,
                locator="p-pad",
                relation="related_only",
                snippet="x" * min(pad_chars, 280),
                doc_title="Padding Study",
                verification_origin="auto_suggested",
                associations=(
                    EvidenceAssociation(
                        occurrence_id=claims[0].occurrences[0].occurrence_id,
                        source_scope="same_round_other",
                    ),
                ),
            )
        )
    return build_bundle(
        identity, verification_id, tuple(materials), claims, tuple(rows)
    )


@dataclass
class _OrderRecorder:
    steps: list[str]
    fail_target: bool = False
    crash_final_chunk: bool = False
    crashed_once: bool = False


class _RecordingClaimStore(ClaimEvidenceStore):
    def __init__(
        self,
        db_path: Path,
        storage_root: Path,
        recorder: _OrderRecorder,
        *,
        fail_publish: bool = False,
    ) -> None:
        super().__init__(db_path, storage_root, clock=MutableClock())
        self._recorder = recorder
        self._fail_publish = fail_publish

    def publish(self, bundle: Any, access: Any, **kwargs: Any) -> EvidenceRef:
        self._recorder.steps.append("claim_store.publish")
        if self._fail_publish:
            raise OSError(f"disk full at {self.storage_root}/secret.tmp")
        return super().publish(bundle, access, **kwargs)


class _RecordingTargetStore(SQLiteExecutionTargetStore):
    def __init__(self, db_path: str, recorder: _OrderRecorder) -> None:
        super().__init__(db_path)
        self._recorder = recorder

    def put(self, binding: ExecutionTargetBindingV2) -> None:
        self._recorder.steps.append(f"target_store.put:{binding.role}")
        if self._recorder.fail_target and binding.role == "claim_evidence":
            raise OSError("target db write failed")
        super().put(binding)


class _RecordingJournal(SQLiteExecutionJournal):
    def __init__(self, db_path: str, recorder: _OrderRecorder) -> None:
        super().__init__(db_path)
        self._recorder = recorder

    def append(self, execution_id: str, *, owner: str, intent: Any) -> Any:
        if (
            self._recorder.crash_final_chunk
            and not self._recorder.crashed_once
            and intent.type is ExecutionEventType.MESSAGE_COMPLETED
        ):
            self._recorder.crashed_once = True
            self._recorder.steps.append("journal.crash_before_final")
            raise RuntimeError("simulated crash before final chunk")
        event = super().append(execution_id, owner=owner, intent=intent)
        if intent.type in {
            ExecutionEventType.MESSAGE_SNAPSHOT,
            ExecutionEventType.MESSAGE_COMPLETED,
            ExecutionEventType.ARTIFACT_PUBLISHED,
        }:
            self._recorder.steps.append(intent.type.value)
        return event


def _build_runtime(
    db_path: Path,
    handler: Any,
    *,
    claim_store: ClaimEvidenceStore,
    target_store: SQLiteExecutionTargetStore | None = None,
    journal: SQLiteExecutionJournal | None = None,
) -> tuple[
    ExecutionRuntime,
    SQLiteExecutionReservationRepository,
    SQLiteExecutionJournal,
]:
    t_store = target_store or SQLiteExecutionTargetStore(str(db_path))
    j_store = journal or SQLiteExecutionJournal(str(db_path))
    reservations = SQLiteExecutionReservationRepository(str(db_path))
    work = SQLiteExecutionWorkRepository(str(db_path))
    ops = {DriverOperation.START: handler}
    runtime = ExecutionRuntime(
        reservations=reservations,
        journal=j_store,
        work=work,
        drivers={
            "local_graph": LocalGraphDriver(ops),
            "resumable_graph": ResumableGraphDriver(ops),
        },
        target_store=t_store,
        claim_evidence_store=claim_store,
    )
    return runtime, reservations, j_store


def _make_static_handler(outcome: DriverOutcome) -> Any:
    async def handler(
        context: ExecutionContext,
        command: ExecutionCommand,
        services: ExecutionServices,
    ) -> DriverOutcome:
        del context, command, services
        return outcome

    return handler


def _c3_outcome(
    answer: str,
    bundle: EvidenceBundle,
    *,
    revision: int = 1,
    publication: ClaimEvidencePublication | None = None,
    extras: tuple[
        tuple[dict[str, str | bool], ...],
        tuple[ExecutionArtifactRef, ...],
    ] = ((), ()),
) -> DriverOutcome:
    return DriverOutcome(
        status=ExecutionStatus.SUCCEEDED,
        provider_revision=revision,
        result=TransportNeutralResult(
            answer=answer,
            references=extras[0],
            artifacts=extras[1],
            claim_evidence=publication
            or ClaimEvidencePublication(bundle=bundle),
        ),
    )


def _exec_cmd(agent_slug: str, query: str = "rice") -> ExecutionCommand:
    return ExecutionCommand(
        agent_slug=agent_slug,
        arguments={"query": query, "__assistant_message_id": _MSG_ID},
    )


async def _run_start(
    runtime: ExecutionRuntime,
    agent_slug: str,
    fp_char: str,
    *,
    execution_id: str = _EXEC_ID,
) -> None:
    await runtime.start(
        owner=_OWNER,
        execution_id=execution_id,
        fingerprint_version=1,
        fingerprint=fp_char * 64,
        command=_exec_cmd(agent_slug),
        transport="http",
    )


def _exec_ctx(
    reservations: SQLiteExecutionReservationRepository,
    agent_slug: str,
    fp_char: str,
) -> ExecutionContext:
    record = reservations.get(owner=_OWNER, execution_id=_EXEC_ID)
    spec = public_agent_spec(agent_slug)
    assert spec is not None
    return ExecutionContext(
        owner_ref=_OWNER,
        execution_id=_EXEC_ID,
        fingerprint_version=1,
        fingerprint=fp_char * 64,
        agent=spec,
        root_span_id=record.root_span_id,
        current_span_id=record.root_span_id,
        transport="http",
    )


def _raw_message_event(payload_extra: dict[str, Any]) -> dict[str, Any]:
    text = "OsSYN1 boosts stem length."
    return {
        "schema_version": 2,
        "event_id": "evt-c3-val",
        "execution_id": _EXEC_ID,
        "seq": 1,
        "type": "message.completed",
        "status": "succeeded",
        "occurred_at": "2026-12-22T00:00:00Z",
        "source": "message",
        "span_id": "span-root",
        "parent_span_id": None,
        "work_unit_id": None,
        "attempt": 1,
        "summary": {"key": "message.completed", "text": "Message completed"},
        "public_payload": {
            **execution_message_payload(
                text,
                output_revision=1,
                message_id=_MSG_ID,
            ),
            **payload_extra,
        },
        "target": None,
        "idempotency_key": "c3-val-1",
    }


def _unrelated_artifacts() -> tuple[ExecutionArtifactRef, ...]:
    return (
        ExecutionArtifactRef(
            role="report",
            target_kind="artifact",
            target_id="art-report-1",
            name="report.csv",
            media_type="text/csv",
            size_bytes=10,
            private_delivery_ref="obs://bucket/report.csv",
        ),
        ExecutionArtifactRef(
            role="table",
            target_kind="artifact",
            target_id="art-table-2",
            name="table.tsv",
            media_type="text/tab-separated-values",
            size_bytes=20,
            private_delivery_ref="obs://bucket/table.tsv",
        ),
    )


async def test_publish_after_storage_order_refs_and_isolation(
    tmp_path: Path,
) -> None:
    """Persist evidence and register target before final chunk ref."""
    answer = "OsSYN1 boosts stem length [1]."
    bundle = _make_v2_bundle(answer=answer, flags=(False, True, 2, 0))
    recorder = _OrderRecorder(steps=[])
    db_path = tmp_path / "exec.db"
    outcome = _c3_outcome(
        answer,
        bundle,
        extras=(
            ({"title": "Rice Stem Study", "di": "10.1/rice.1"},),
            _unrelated_artifacts(),
        ),
    )
    runtime, _res, journal = _build_runtime(
        db_path,
        _make_static_handler(outcome),
        claim_store=_RecordingClaimStore(db_path, tmp_path / "c3", recorder),
        target_store=_RecordingTargetStore(str(db_path), recorder),
        journal=_RecordingJournal(str(db_path), recorder),
    )
    await _run_start(runtime, "knowledge", "1")
    assert recorder.steps.index("claim_store.publish") < recorder.steps.index(
        "target_store.put:claim_evidence"
    )
    assert recorder.steps.index(
        "target_store.put:claim_evidence"
    ) < recorder.steps.index("message.completed")
    page = journal.list_events(_EXEC_ID, owner=_OWNER, limit=100)
    assert page is not None
    done = next(
        ev
        for ev in page.items
        if ev.type is ExecutionEventType.MESSAGE_COMPLETED
    )
    payload = cast(MessagePublicPayload, done.public_payload)
    assert payload.claim_evidence_state == "reference"
    assert payload.claim_evidence_ref is not None
    assert payload.claim_evidence_ref.answer_identity == bundle.answer_identity
    assert payload.references is not None
    assert [r.di for r in payload.references] == ["10.1/rice.1"]
    assert all(
        k not in done.to_public_dict()["public_payload"]
        for k in ("claim_evidence", "claim_inventory", "bundle")
    )
    proj = journal.get_projection(_EXEC_ID, owner=_OWNER)
    assert proj.claim_evidence_ref == payload.claim_evidence_ref
    assert [r.name for r in proj.results[:2]] == ["report.csv", "table.tsv"]
    assert any(
        t.kind.value == "artifact" and t.id == payload.claim_evidence_ref.id
        for t in proj.targets
    )


@pytest.mark.parametrize(
    "extra",
    [
        {"claim_evidence": [{"claim_id": "claim-001"}]},
        {"claim_inventory": []},
        {"claims": []},
        {"claim_evidence_unavailable_reason": "stray"},
        {"claim_evidence_state": "reference"},
    ],
)
def test_v2_event_rejects_inline_or_malformed_c3_fields(
    extra: dict[str, Any],
) -> None:
    """Closed MessagePublicPayload forbids inline rows and bad tri-states."""
    with pytest.raises(
        ExecutionJournalValidationError, match="invalid_public_payload"
    ):
        parse_execution_event_v2(_raw_message_event(extra))


@pytest.mark.parametrize("failure_mode", ["store", "target"])
async def test_publish_after_storage_injected_failure_no_dangling_ref(
    tmp_path: Path,
    failure_mode: str,
) -> None:
    """Storage or target failure yields unavailable status, zero ref."""
    answer = "OsSYN1 boosts stem length [1]."
    bundle = _make_v2_bundle(answer=answer)
    recorder = _OrderRecorder(steps=[], fail_target=failure_mode == "target")
    db_path = tmp_path / "exec.db"
    runtime, _res, journal = _build_runtime(
        db_path,
        _make_static_handler(_c3_outcome(answer, bundle)),
        claim_store=_RecordingClaimStore(
            db_path,
            tmp_path / "c3",
            recorder,
            fail_publish=(failure_mode == "store"),
        ),
        target_store=_RecordingTargetStore(str(db_path), recorder),
        journal=_RecordingJournal(str(db_path), recorder),
    )
    await _run_start(runtime, "knowledge", "2")
    proj = journal.get_projection(_EXEC_ID, owner=_OWNER)
    assert proj.claim_evidence_ref is None
    assert proj.claim_evidence_state == "unavailable"
    assert proj.claim_evidence_unavailable_reason is not None
    assert str(tmp_path) not in proj.claim_evidence_unavailable_reason
    assert not any(
        t.kind.value == "artifact" and t.id.startswith("art-")
        for t in proj.targets
    )


async def test_publish_after_storage_crash_replay_is_idempotent(
    tmp_path: Path,
) -> None:
    """Crash before final chunk leaves no dangling ref; replay recovers."""
    answer = "稻" * 5_600
    bundle = _make_v2_bundle(answer=answer, flags=(False, True, 2, 0))
    recorder = _OrderRecorder(steps=[], crash_final_chunk=True)
    db_path = tmp_path / "exec.db"
    outcome = _c3_outcome(answer, bundle)
    runtime, reservations, journal = _build_runtime(
        db_path,
        _make_static_handler(outcome),
        claim_store=_RecordingClaimStore(db_path, tmp_path / "c3", recorder),
        target_store=_RecordingTargetStore(str(db_path), recorder),
        journal=_RecordingJournal(str(db_path), recorder),
    )
    with pytest.raises(RuntimeError, match="simulated crash"):
        await _run_start(runtime, "knowledge", "3")
    assert (
        journal.get_projection(_EXEC_ID, owner=_OWNER).claim_evidence_ref
        is None
    )
    for _ in range(2):
        getattr(runtime, "_publish_outcome")(
            _exec_ctx(reservations, "knowledge", "3"),
            outcome,
            command=_exec_cmd("knowledge"),
            operation_token="start",
        )
    page = journal.list_events(_EXEC_ID, owner=_OWNER, limit=100)
    assert page is not None
    msgs = [
        ev
        for ev in page.items
        if ev.type
        in {
            ExecutionEventType.MESSAGE_SNAPSHOT,
            ExecutionEventType.MESSAGE_COMPLETED,
        }
    ]
    assert [ev.type for ev in msgs] == [
        ExecutionEventType.MESSAGE_SNAPSHOT,
        ExecutionEventType.MESSAGE_COMPLETED,
    ]
    final_ref = cast(
        MessagePublicPayload, msgs[-1].public_payload
    ).claim_evidence_ref
    assert final_ref is not None
    assert (
        journal.get_projection(_EXEC_ID, owner=_OWNER).claim_evidence_ref
        == final_ref
    )


async def test_s20_late_older_revision_never_overwrites_newer_ref(
    tmp_path: Path,
) -> None:
    """Late revision 1 is archived without clobbering active revision 2."""
    ans_v1 = "Draft v1 claim."
    ans_v2 = "Final v2 claim with update."
    b_v1 = _make_v2_bundle(
        output_revision=1, answer=ans_v1, verification_id="ver-rev-1"
    )
    b_v2 = _make_v2_bundle(
        output_revision=2, answer=ans_v2, verification_id="ver-rev-2"
    )
    db_path = tmp_path / "exec.db"
    runtime, reservations, journal = _build_runtime(
        db_path,
        _make_static_handler(_c3_outcome(ans_v2, b_v2, revision=2)),
        claim_store=ClaimEvidenceStore(
            db_path, tmp_path / "c3", clock=MutableClock()
        ),
    )
    await _run_start(runtime, "review", "4")
    ref_v2 = journal.get_projection(_EXEC_ID, owner=_OWNER).claim_evidence_ref
    assert ref_v2 is not None
    getattr(runtime, "_publish_outcome")(
        _exec_ctx(reservations, "review", "4"),
        _c3_outcome(ans_v1, b_v1, revision=1),
        command=_exec_cmd("review"),
        operation_token="late-rev1",
    )
    proj = journal.get_projection(_EXEC_ID, owner=_OWNER)
    assert (proj.output_revision, proj.output_offset) == (2, len(ans_v2))
    assert proj.claim_evidence_ref == ref_v2
    page = journal.list_events(_EXEC_ID, owner=_OWNER, limit=100)
    assert page is not None
    by_rev = {
        cast(MessagePublicPayload, ev.public_payload)
        .output_revision: cast(MessagePublicPayload, ev.public_payload)
        .claim_evidence_ref
        for ev in page.items
        if ev.type is ExecutionEventType.MESSAGE_COMPLETED
    }
    assert by_rev[2] == ref_v2
    assert by_rev[1] is not None and by_rev[1].verification_id == "ver-rev-1"


@pytest.mark.parametrize("agent_slug", ["knowledge", "brief_gene"])
async def test_driver_propagates_verification_run_only_for_c3_agents(
    tmp_path: Path,
    agent_slug: str,
) -> None:
    """Eligible agents propagate recorded runs; DeepGenome never does."""
    answer = "OsSYN1 boosts stem length [1]."
    bundle = _make_v2_bundle(answer=answer)
    run = VerificationRun(
        plan=resolve_request(cast(Any, agent_slug), None, None),
        answer=FrozenAnswer(
            answer_identity=bundle.answer_identity,
            text=answer,
            answer_sha256=sha256_text(answer),
            agent=cast(Any, agent_slug),
        ),
        outputs=VerificationOutputs(bundle=bundle),
        meta=VerificationRecordMeta(verification_id="ver-driver-1"),
    )
    plain = DriverOutcome(
        status=ExecutionStatus.SUCCEEDED,
        provider_revision=1,
        result=TransportNeutralResult(answer=answer),
    )

    async def recording_handler(
        context: ExecutionContext,
        command: ExecutionCommand,
        services: ExecutionServices,
    ) -> DriverOutcome:
        del context, command, services
        pctx = primary_hooks.current_primary_verification()
        if pctx is not None:
            pctx.recorded_runs.append(run)
        return plain

    db_path = tmp_path / f"{agent_slug}.db"
    runtime, _res, journal = _build_runtime(
        db_path,
        recording_handler,
        claim_store=ClaimEvidenceStore(
            db_path, tmp_path / f"{agent_slug}-c3", clock=MutableClock()
        ),
    )
    with primary_hooks.primary_verification_scope(
        primary_hooks.PrimaryVerificationContext()
    ):
        await _run_start(runtime, agent_slug, "5")
    proj = journal.get_projection(_EXEC_ID, owner=_OWNER)
    assert proj.claim_evidence_state == "reference"
    assert proj.claim_evidence_ref is not None
    if agent_slug == "knowledge":
        stack = build_local_graph_runtime_stack(
            tmp_path / "non_c3.db",
            _make_static_handler(_c3_outcome(answer, bundle)),
        )
        await _run_start(stack.runtime, "deep_genome", "6", execution_id="nc3")
        nc3 = stack.journal.get_projection("nc3", owner=_OWNER)
        assert nc3.claim_evidence_state is None
        assert nc3.claim_evidence_ref is None


async def test_utf8_event_size_rechunks_chinese_newlines_and_escapes(
    tmp_path: Path,
) -> None:
    """Re-chunk when full serialized UTF-8 event would exceed 16,384 bytes."""
    answer = '水稻“产量”\n基因\\表达"\t实验。' * 420
    bundle = _make_v2_bundle(answer=answer, flags=(False, True, 2, 280))
    db_path = tmp_path / "utf8.db"
    runtime, _res, journal = _build_runtime(
        db_path,
        _make_static_handler(
            _c3_outcome(
                answer,
                bundle,
                extras=(
                    ({"title": "中文水稻综述" * 8, "di": "10.1/cn"},),
                    (),
                ),
            )
        ),
        claim_store=ClaimEvidenceStore(
            db_path, tmp_path / "utf8-c3", clock=MutableClock()
        ),
    )
    await _run_start(runtime, "knowledge", "7")
    page = journal.list_events(_EXEC_ID, owner=_OWNER, limit=100)
    assert page is not None
    for event in page.items:
        raw = event.to_public_dict()
        full = json.dumps(raw, ensure_ascii=False).encode("utf-8")
        compact = json.dumps(
            raw, ensure_ascii=False, separators=(",", ":")
        ).encode("utf-8")
        assert len(full) <= _MAX_EVENT_BYTES
        assert len(compact) <= _MAX_EVENT_BYTES
    payloads = [
        cast(MessagePublicPayload, ev.public_payload)
        for ev in page.items
        if ev.type
        in {
            ExecutionEventType.MESSAGE_SNAPSHOT,
            ExecutionEventType.MESSAGE_COMPLETED,
        }
    ]
    assert len(payloads) >= 2
    assert "".join(p.text for p in payloads) == answer
    assert [p.chunk_index for p in payloads] == list(range(len(payloads)))
    assert {p.chunk_count for p in payloads} == {len(payloads)}
    assert {p.total_length for p in payloads} == {len(answer)}
    assert {p.content_sha256 for p in payloads} == {sha256_text(answer)}
    cursor = 0
    for item in payloads:
        assert (item.base_offset, item.offset) == (
            cursor,
            cursor + len(item.text),
        )
        cursor = item.offset
    assert cursor == len(answer)
    assert all(p.claim_evidence_ref is None for p in payloads[:-1])
    assert payloads[-1].claim_evidence_ref is not None


async def test_utf8_event_size_fails_explicitly_when_ref_alone_overflows(
    tmp_path: Path,
) -> None:
    """Fail explicitly if empty final chunk with claim_evidence_ref > limit."""
    answer = "OsSYN1 boosts stem length."
    bundle = _make_v2_bundle(answer=answer, flags=(False, True, 2, 0))
    db_path = tmp_path / "exec.db"
    reservations = SQLiteExecutionReservationRepository(str(db_path))
    reservations.reserve(
        execution_id=_EXEC_ID,
        owner=_OWNER,
        command=ExecutionCommand(agent_slug="knowledge", arguments={"q": "x"}),
        fingerprint="8" * 64,
        fingerprint_version=1,
    )
    store = ClaimEvidenceStore(db_path, tmp_path / "c3", clock=MutableClock())
    ref = store.publish(
        bundle,
        AccessContext(
            owner_id=_OWNER, tenant_id=None, material_permissions=frozenset()
        ),
    )
    plan_input = C3MessagePlanInput(
        context=_exec_ctx(reservations, "knowledge", "8"),
        outcome=DriverOutcome(
            status=ExecutionStatus.SUCCEEDED,
            provider_revision=1,
            result=TransportNeutralResult(answer=answer),
        ),
        body=(_MSG_ID, answer, sha256_text(answer), ()),
        operation_token="start",
        claim_state=("reference", ref, None),
        max_event_bytes=512,
    )
    with pytest.raises(
        ExecutionRuntimeError, match="claim_evidence_event_too_large"
    ):
        build_c3_message_publications(plan_input)
