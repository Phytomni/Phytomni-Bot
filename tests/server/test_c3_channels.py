# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for C3 v2 HTTP, AG-UI, and MCP channel delivery parity and safety."""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from unittest.mock import AsyncMock

import pytest
from tests.support.http_fakes import open_asgi_client
from tests.support.research_fakes import research_inventory_entry
from tests.support.stdio_progress_fakes import patch_stdio_progress_seams

from mcp_server_phytomni.agents.research import (
    document_evidence as research_doc_ev,
)
from mcp_server_phytomni.agents.research.document_evidence import (
    ConvertedResearchSection,
    ManagedDocumentObservation,
    ManagedDocumentPayload,
    ResearchEvidenceRequest,
    evidence_persistence_metadata,
    extract_research_evidence,
)
from mcp_server_phytomni.agents.research.input_inventory import (
    ResearchInputInventory,
    ResearchInventoryEntry,
)
from mcp_server_phytomni.agents.review.claim_review import (
    handle_review_resume,
    prepare_review_pause,
)
from mcp_server_phytomni.agents.review.claim_review_publisher import (
    InMemoryReviewPublisher,
)
from mcp_server_phytomni.agents.shared.claim_verification.request import (
    resolve_request,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
    CheckResult,
    Delivery,
    DeliveryAssessment,
    FrozenAnswer,
    Inventory,
    Summary,
    SummaryCounts,
    VerificationOutputs,
    VerificationRecordMeta,
    VerificationRun,
)
from mcp_server_phytomni.api import a2ui_resume as a2ui_resume_mod
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    ClaimEvidenceContractError,
    ClaimEvidenceRow,
    ClaimInventoryItem,
    ClaimOccurrence,
    EvidenceAssociation,
    EvidenceBundle,
    EvidenceRef,
    MaterialSummaryEntry,
    OriginalCitationCheck,
    VerificationRequest,
    canonical_bundle_bytes,
)
from mcp_server_phytomni.mcp import app as mcp_app_mod
from mcp_server_phytomni.mcp._claim_resources import ClaimResourceRegistry
from mcp_server_phytomni.mcp.app import _tracked_stream_carrier
from mcp_server_phytomni.mcp.formatting import cited as cited_mod
from mcp_server_phytomni.mcp.formatting.cited import (
    extract_deterministic_claim_evidence,
    verify_claim_evidence_post_hoc,
)
from mcp_server_phytomni.mcp.formatting.claim_delivery import (
    DeliveryEncodeOptions,
    delivery_canonical_digest,
    encode_delivery,
    reconstruct_delivery_payload,
    to_agui_claim_evidence_event,
    to_blocking_formatted_fields,
)
from mcp_server_phytomni.mcp.formatting.execution import (
    apply_compatibility_projection,
)
from mcp_server_phytomni.mcp.formatting.models import (
    ExecutionProjection,
    FormattedToolResult,
    formatted_result_to_dict,
)
from mcp_server_phytomni.mcp.formatting.redaction import strip_agent_result
from mcp_server_phytomni.mcp.result_formatting import AguiEvent, custom
from mcp_server_phytomni.mcp.schemas import (
    BriefGeneAgent,
    KnowledgeAgent,
    ReviewAgent,
)
from mcp_server_phytomni.runtime.claim_projection import DefaultMaterialPolicy
from mcp_server_phytomni.runtime.claim_review_store_publisher import (
    StoreBackedReviewPublisher,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimEvidenceStore,
    ClaimRecordExpiredError,
    PublishBinding,
)
from mcp_server_phytomni.runtime.resume import elicit_review_decision

pytestmark = pytest.mark.server

_ANSWER_TEXT = "OsSYN1 raises drought yield [1]."
_DOC_ID_SUP = "doc-sup-001"
_DOC_ID_CON = "doc-con-002"
type _VerStatus = Literal["not_requested", "running", "complete", "incomplete"]
type _FixtureMode = Literal["normal", "empty", "restricted", "missing"]


@dataclass(frozen=True, slots=True)
class SyntheticRunSpec:
    """Parameters controlling one synthetic non-V2 verification run."""

    answer_id: str = "ans-c3-ch-1"
    verification_id: str = "ver-c3-ch-1"
    mode: _FixtureMode = "normal"
    pad_bytes: int = 0
    verification_status: _VerStatus = "complete"
    incomplete_reason: str | None = None


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _build_evidence_rows(
    spec: SyntheticRunSpec,
) -> tuple[ClaimEvidenceRow, ...]:
    extra_note = "x" * spec.pad_bytes
    snippet_sup = (
        "OsSYN1 increased drought yield."
        if not extra_note
        else f"OsSYN1 {extra_note}"[:280]
    )
    rows = [
        ClaimEvidenceRow(
            claim_id="claim-1",
            text="OsSYN1 raises drought yield.",
            doc_id=_DOC_ID_SUP,
            locator="p1",
            relation="supports",
            snippet=snippet_sup,
            doc_title="Support Paper",
            verification_origin="auto_suggested",
            version="v1",
            version_source="upstream",
            version_byte_length=None,
            associations=(
                EvidenceAssociation(
                    occurrence_id="occ-1", source_scope="original_citation"
                ),
            ),
        ),
        ClaimEvidenceRow(
            claim_id="claim-1",
            text="OsSYN1 raises drought yield.",
            doc_id=_DOC_ID_CON,
            version="v2",
            version_source="upstream",
            version_byte_length=None,
            locator="p2",
            relation="contradicts",
            snippet="OsSYN1 reduced drought yield in field trials.",
            doc_title="Conflict Upload Paper",
            verification_origin="auto_suggested",
            associations=(
                EvidenceAssociation(
                    occurrence_id="occ-1", source_scope="same_round_other"
                ),
            ),
        ),
    ]
    if spec.pad_bytes > 0:
        for idx in range((spec.pad_bytes // 180) + 1):
            rows.append(
                ClaimEvidenceRow(
                    claim_id="claim-1",
                    text="OsSYN1 raises drought yield.",
                    doc_id=_DOC_ID_SUP,
                    version="v1",
                    version_source="upstream",
                    version_byte_length=None,
                    locator=f"p{idx + 10}",
                    relation="related_only",
                    snippet=f"Context passage {idx} " + ("a" * 120),
                    doc_title="Support Paper",
                    verification_origin="auto_suggested",
                    associations=(
                        EvidenceAssociation(
                            occurrence_id="occ-1",
                            source_scope="same_round_other",
                        ),
                    ),
                )
            )
    return tuple(rows)


def _build_fixture_tables(
    spec: SyntheticRunSpec,
) -> tuple[
    tuple[ClaimInventoryItem, ...],
    tuple[ClaimEvidenceRow, ...],
    tuple[MaterialSummaryEntry, ...],
]:
    if spec.mode == "empty":
        return (), (), ()
    occ = ClaimOccurrence(
        occurrence_id="occ-1",
        quote=_ANSWER_TEXT,
        context=_ANSWER_TEXT,
        start=0,
        end=len(_ANSWER_TEXT),
        section_id="results",
        candidate_locators=(),
        original_citations=(
            OriginalCitationCheck(
                citation_ref="[1]",
                doc_id=_DOC_ID_SUP,
                version="v1",
                version_source="upstream",
                version_byte_length=None,
                accessibility="accessible",
                inaccessible_reason=None,
                relation="supports",
            ),
        ),
    )
    done = spec.verification_status == "complete"
    inv = (
        ClaimInventoryItem(
            claim_id="claim-1",
            text="OsSYN1 raises drought yield.",
            qualifiers=("drought",),
            in_target_scope=True,
            scope_status="in_scope",
            check_status="complete" if done else "incomplete",
            has_conflict=True,
            incomplete_reason=(
                None if done else (spec.incomplete_reason or "incomplete")
            ),
            occurrences=(occ,),
        ),
    )
    materials = (
        MaterialSummaryEntry(
            doc_id=_DOC_ID_SUP,
            acquisition_scope="full_text",
            material_type="paper",
            source_channels=("retrieval",),
            version="v1",
            version_source="upstream",
            version_byte_length=None,
        ),
        MaterialSummaryEntry(
            doc_id=_DOC_ID_CON,
            version="v2",
            version_source="upstream",
            version_byte_length=None,
            material_type=(
                "uploaded_document" if spec.mode == "restricted" else "paper"
            ),
            source_channels=(
                ("upload",) if spec.mode == "restricted" else ("retrieval",)
            ),
            acquisition_scope="excerpt",
        ),
    )
    return inv, _build_evidence_rows(spec), materials


def make_non_v2_run(spec: SyntheticRunSpec | None = None) -> VerificationRun:
    """Construct a deterministic non-V2 ``VerificationRun`` fixture."""
    cfg = spec if spec is not None else SyntheticRunSpec()
    digest = _sha256(_ANSWER_TEXT)
    identity = AnswerIdentityNonV2(
        kind="non_v2",
        answer_id=cfg.answer_id,
        answer_sha256=digest,
    )
    inv_items, rows, materials = _build_fixture_tables(cfg)
    done = cfg.verification_status == "complete"
    is_missing = cfg.mode == "missing"
    bundle = (
        None
        if is_missing
        else EvidenceBundle(
            schema_version=2,
            answer_identity=identity,
            verification_id=cfg.verification_id,
            record_kind="initial",
            parent_verification_id=None,
            scope_summary="all",
            material_summary=materials,
            claim_inventory=inv_items,
            claim_evidence=rows,
            inventory_status="complete",
            verification_status=cfg.verification_status,
            incomplete_reason=cfg.incomplete_reason,
            claim_count=len(inv_items),
            row_count=len(rows),
        )
    )
    summary = Summary(
        inventory_status="complete",
        verification_status=cfg.verification_status,
        incomplete_reason=cfg.incomplete_reason,
        counts=SummaryCounts(
            claim_count=len(inv_items),
            row_count=len(rows),
            in_scope_count=len(inv_items),
            completed_count=len(inv_items) if done else 0,
            conflict_count=0 if cfg.mode == "empty" else 1,
        ),
    )
    delivery = Delivery(
        delivery_state="unavailable" if is_missing else "inline",
        can_deliver_answer=True,
        degraded=not done,
        unavailable_reason="bundle_missing" if is_missing else None,
        verification_id=cfg.verification_id,
        assessment=DeliveryAssessment(
            status="complete" if (done and not is_missing) else "incomplete",
            verification_gap=cfg.incomplete_reason,
            required_verification=True,
        ),
    )
    return VerificationRun(
        plan=resolve_request("review", None, None),
        answer=FrozenAnswer(
            answer_identity=identity,
            text=_ANSWER_TEXT,
            answer_sha256=digest,
            agent="review",
        ),
        outputs=VerificationOutputs(
            inventory=Inventory(inventory_status="complete", claims=inv_items),
            checks=CheckResult(
                claim_outcomes=inv_items,
                evidence_rows=rows,
                verification_status=cfg.verification_status,
                incomplete_reason=cfg.incomplete_reason,
            ),
            summary=summary,
            delivery=delivery,
            bundle=bundle,
        ),
        meta=VerificationRecordMeta(
            verification_id=cfg.verification_id,
            record_kind="initial",
            parent_verification_id=None,
        ),
    )


class _ElicitSession:
    """Minimal MCP session double for elicitation decision tests."""

    def __init__(
        self,
        *,
        capable: bool,
        action: str,
        content: dict[str, Any] | None = None,
    ) -> None:
        self._capable = capable
        self._action = action
        self._content = content
        self.calls = 0

    def check_client_capability(self, _cap: Any) -> bool:
        """Report whether the client supports MCP elicitation."""
        return self._capable

    async def elicit(self, message: str, **kwargs: Any) -> Any:
        """Return the scripted elicitation action and payload."""
        del message, kwargs
        self.calls += 1
        return SimpleNamespace(action=self._action, content=self._content)


async def _assert_stdio_and_empty_parity(
    monkeypatch: pytest.MonkeyPatch,
    blocking_fields: dict[str, Any],
    expected_digest: str,
    access: AccessContext,
) -> None:
    async def _no_enrich(_tool_name: str, _raw: Any) -> None:
        return None

    async def _fake_astream(
        *_args: Any, **_kwargs: Any
    ) -> AsyncIterator[object]:
        _args[3].append(
            {
                "final_response": {
                    "choices": [
                        {
                            "message": {
                                "content": _ANSWER_TEXT,
                                "doc_list": [],
                                **blocking_fields,
                            }
                        }
                    ]
                }
            }
        )
        if _kwargs.get("yield_tick"):
            yield {"kind": "phyto.progress"}

    monkeypatch.setattr(mcp_app_mod, "_maybe_enrich_cited", _no_enrich)
    patch_stdio_progress_seams(
        monkeypatch,
        mcp_app_mod,
        AsyncMock(),
        _fake_astream,
        getattr(mcp_app_mod, "_stdio_terminal_payload"),
    )
    drive = getattr(mcp_app_mod, "_drive_stdio_progress")
    session = AsyncMock()
    args = {"user_query": "OsSYN1", "obs_file_list": []}
    out_tok = await drive(
        "KnowledgeAgent",
        args,
        progress_token="tok-c3",
        session=session,
        run_id="run-stdio-tok",
    )
    out_notok = await drive(
        "KnowledgeAgent",
        args,
        progress_token=None,
        session=session,
        run_id="run-stdio-notok",
    )
    assert (
        delivery_canonical_digest(json.loads(out_tok[0].text)["formatted"])
        == expected_digest
    )
    assert (
        delivery_canonical_digest(json.loads(out_notok[0].text)["formatted"])
        == expected_digest
    )

    empty_run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-empty-1",
            verification_id="ver-empty-1",
            mode="empty",
        )
    )
    empty_enc = encode_delivery(empty_run, limit_bytes=65_536, access=access)
    assert empty_enc["claim_inventory"] == []
    assert empty_enc["claim_evidence"] == []
    empty_dict = strip_agent_result(
        {
            "formatted": formatted_result_to_dict(
                FormattedToolResult(
                    answer="No claims.",
                    claim_evidence=(),
                    claim_inventory=(),
                    claim_delivery=empty_enc,
                )
            )
        }
    )["formatted"]
    assert empty_dict["claim_inventory"] == []
    assert empty_dict["claim_evidence"] == []
    assert delivery_canonical_digest(empty_dict) == delivery_canonical_digest(
        empty_enc
    )


def _encode_large_ref(
    store: ClaimEvidenceStore,
    access: AccessContext,
) -> EvidenceRef:
    big_run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-big-1",
            verification_id="ver-big-1",
            mode="restricted",
            pad_bytes=2048,
        )
    )
    no_store = encode_delivery(big_run, limit_bytes=256, access=access)
    assert no_store["delivery_state"] == "unavailable"
    assert "claim_inventory" not in no_store
    assert "claim_evidence_ref" not in no_store

    ref_enc = encode_delivery(
        big_run,
        limit_bytes=256,
        access=access,
        options=DeliveryEncodeOptions(
            store=store, binding=PublishBinding(run_id="run-big-1")
        ),
    )
    assert ref_enc["delivery_state"] == "reference"
    assert "claim_inventory" not in ref_enc
    assert "claim_evidence" not in ref_enc

    missing_enc = encode_delivery(
        make_non_v2_run(SyntheticRunSpec(mode="missing")),
        limit_bytes=65_536,
        access=access,
    )
    assert missing_enc["delivery_state"] == "unavailable"
    denied_enc = encode_delivery(
        big_run,
        limit_bytes=65_536,
        access=access,
        options=DeliveryEncodeOptions(
            policy=DefaultMaterialPolicy(
                unseparable_doc_ids=frozenset({_DOC_ID_CON})
            )
        ),
    )
    assert denied_enc["unavailable_reason"] == "restricted_content_unseparable"
    return EvidenceRef.model_validate(ref_enc["claim_evidence_ref"])


def _assert_mcp_session_binding(
    store: ClaimEvidenceStore, ref: EvidenceRef, access: AccessContext
) -> None:
    res_registry = ClaimResourceRegistry()
    sess_a = SimpleNamespace(session_id="mcp-sess-a")
    sess_b = SimpleNamespace(session_id="mcp-sess-b")
    res_registry.register(session=sess_a, store=store, ref=ref, access=access)
    payload_a = res_registry.read_resource(
        f"phytomni://claim-evidence/{ref.id}", session=sess_a
    )
    assert hashlib.sha256(payload_a).hexdigest() == ref.content_sha256
    with pytest.raises(ClaimAccessDeniedError):
        res_registry.read_resource(
            f"phytomni://claim-evidence/{ref.id}", session=sess_b
        )


async def _assert_http_and_mcp_resources(
    monkeypatch: pytest.MonkeyPatch,
    issued_api_key: str,
    store: ClaimEvidenceStore,
    ref: EvidenceRef,
    access: AccessContext,
) -> None:
    current_access = {"ctx": access}
    api_app = api_app_module.create_app()
    api_app.state.claim_evidence_store = store
    api_app.state.claim_access_context = lambda _o, _r: current_access["ctx"]
    headers = {"Authorization": f"Bearer {issued_api_key}"}
    async with open_asgi_client(
        monkeypatch, api_app, base_url="http://api.test"
    ) as client:
        resp = await client.get(
            f"/v1/claim-evidence/{ref.id}", headers=headers
        )
        assert resp.status_code == 200
        assert resp.headers["Cache-Control"] == "no-store"
        assert hashlib.sha256(resp.content).hexdigest() == ref.content_sha256
        inv = await client.get(
            f"/v1/claim-evidence/{ref.id}?view=inventory&page_size=1",
            headers=headers,
        )
        assert len(inv.json()["items"]) == 1
        det = await client.get(
            f"/v1/claim-evidence/{ref.id}"
            "?view=detail&claim_id=claim-1&page_size=2",
            headers=headers,
        )
        assert det.json()["next_cursor"]
        current_access["ctx"] = AccessContext(
            owner_id="u1",
            tenant_id="tenant-other",
            material_permissions=frozenset({_DOC_ID_CON}),
        )
        cross = await client.get(
            f"/v1/claim-evidence/{ref.id}", headers=headers
        )
        assert cross.status_code == 404
        assert _DOC_ID_CON not in cross.text
        await _assert_http_revocation_and_renewal(
            client, headers, ref, current_access
        )
    _assert_mcp_session_binding(store, ref, access)


async def _assert_http_revocation_and_renewal(
    client: Any,
    headers: dict[str, str],
    ref: EvidenceRef,
    current_access: dict[str, AccessContext],
) -> None:
    current_access["ctx"] = AccessContext(
        owner_id="u1",
        tenant_id="tenant-a",
        material_permissions=frozenset(),
    )
    assert (
        await client.get(f"/v1/claim-evidence/{ref.id}", headers=headers)
    ).status_code == 403
    renewed = await client.get(
        f"/v1/claim-evidence/records/{ref.verification_id}/view",
        headers=headers,
    )
    assert renewed.json()["redacted_material_count"] == 1
    new_ref = EvidenceRef.model_validate(renewed.json()["claim_evidence_ref"])
    body = await client.get(
        f"/v1/claim-evidence/{new_ref.id}", headers=headers
    )
    assert "Conflict Upload Paper" not in body.text
    assert any(
        row["relation"] == "contradicts"
        for row in json.loads(body.content)["claim_evidence"]
    )


async def _assert_inline_and_agui_parity(
    encoded: dict[str, Any], expected_digest: str
) -> dict[str, Any]:
    blocking_fields = to_blocking_formatted_fields(encoded)
    projected = apply_compatibility_projection(
        FormattedToolResult(
            answer=_ANSWER_TEXT,
            claim_evidence=tuple(blocking_fields["claim_evidence"]),
            claim_inventory=tuple(blocking_fields["claim_inventory"]),
            claim_delivery=encoded,
        ),
        ExecutionProjection(),
    )
    blocking_dict = strip_agent_result(
        {"formatted": formatted_result_to_dict(projected)}
    )["formatted"]
    assert delivery_canonical_digest(blocking_dict) == expected_digest

    agui_value = to_agui_claim_evidence_event(encoded)
    assert "claims" not in agui_value
    assert delivery_canonical_digest(agui_value) == expected_digest

    async def _raw_agui() -> AsyncIterator[AguiEvent]:
        yield custom("phyto.claim_evidence", agui_value)

    carrier = _tracked_stream_carrier(_raw_agui())
    _ = [ev async for ev in carrier.body_iterator]
    assert (
        delivery_canonical_digest(
            carrier.runtime_terminal_result()["formatted"]
        )
        == expected_digest
    )
    with pytest.raises(ClaimEvidenceContractError):
        reconstruct_delivery_payload(
            {"schema_version": 2, "delivery_state": "inline", "claims": []}
        )
    return blocking_fields


async def test_equivalent_channels(
    issued_api_key: str,
    tasks_db_path: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Inline digest parity, empty preservation, ref-only, auth, and MCP."""
    access = AccessContext(
        owner_id="u1",
        tenant_id="tenant-a",
        material_permissions=frozenset({_DOC_ID_CON}),
    )
    run = make_non_v2_run()
    assert run.bundle is not None
    encoded = encode_delivery(run, limit_bytes=65_536, access=access)
    assert encoded["delivery_state"] == "inline"
    expected_digest = delivery_canonical_digest(encoded)
    assert (
        expected_digest
        == hashlib.sha256(canonical_bundle_bytes(run.bundle)).hexdigest()
    )
    blocking_fields = await _assert_inline_and_agui_parity(
        encoded, expected_digest
    )
    await _assert_stdio_and_empty_parity(
        monkeypatch, blocking_fields, expected_digest, access
    )
    store = ClaimEvidenceStore(tasks_db_path, tmp_path / "http_c3_storage")
    ref = _encode_large_ref(store, access)
    await _assert_http_and_mcp_resources(
        monkeypatch, issued_api_key, store, ref, access
    )
    req_opt = VerificationRequest(
        request_kind="initial", mode="all", supplement=False
    )
    assert (
        BriefGeneAgent(
            user_query="AT1G01010", verification=req_opt
        ).verification
        == req_opt
    )
    assert KnowledgeAgent(
        user_query="OsSYN1", obs_file_list=[], verification=req_opt
    ).verification
    assert ReviewAgent(
        user_query="Review OsSYN1", obs_file_list=[], verification=req_opt
    ).verification


def make_pending_review_state(
    pub: Any, run: VerificationRun, *, draft_revision: int = 1
) -> dict[str, Any]:
    """Publish ``run`` and build the Review ``c3_pending_draft`` state."""
    snap = pub.publish(run, draft_revision=draft_revision)
    pause = prepare_review_pause(run, draft_revision=draft_revision)
    return {
        "summary_content": _ANSWER_TEXT,
        "c3_pending_draft": {
            "handle_id": snap.handle_id,
            "answer_id": snap.answer_id,
            "answer_sha256": snap.answer_sha256,
            "verification_id": snap.verification_id,
            "draft_revision": draft_revision,
            "answer_identity": pause["verification_binding"][
                "answer_identity"
            ],
            "verification_binding": pause["verification_binding"],
        },
    }


async def _assert_resume_gate_rejects_non_human(
    rej: dict[str, Any],
) -> None:
    pub = InMemoryReviewPublisher()
    state = make_pending_review_state(pub, make_non_v2_run())
    agent = SimpleNamespace(_c3_publisher=pub)
    for dec in (
        rej,
        {"action": "accept", "content": {"approved": False}},
        {"fields": {"note": "x"}, "approved": False},
        {"selected": ["opt_a"]},
        {"approved": True, "auto_approve": True},
    ):
        delta = await handle_review_resume(agent, state, dec, next_round=1)
        outcome = delta["c3_review_outcome"]
        assert outcome["human_approved"] is False
        if dec.get("auto_approve") is not True:
            assert outcome["approved"] is False
    is_withdrawn = getattr(a2ui_resume_mod, "_is_withdrawn_resume")
    assert (
        is_withdrawn("review", {"fields": {"note": "x"}, "approved": False})
        is True
    )


async def test_accept_is_not_approval() -> None:
    """Form accept with approved=false or missing never enters approval."""
    rej = await elicit_review_decision(
        _ElicitSession(
            capable=True, action="accept", content={"approved": False}
        ),
        {"draft": "DRAFT"},
    )
    assert rej["approved"] is False
    assert rej["human_approved"] is False

    for bad_content in (None, {}, {"edits": "comment"}, {"approved": "yes"}):
        res = await elicit_review_decision(
            _ElicitSession(capable=True, action="accept", content=bad_content),
            {"draft": "DRAFT"},
        )
        assert res["approved"] is False
        assert res["human_approved"] is False
        assert res["approval_origin"] == "missing_decision"

    for action in ("cancel", "decline", "reject"):
        res = await elicit_review_decision(
            _ElicitSession(
                capable=True, action=action, content={"approved": True}
            ),
            {"draft": "DRAFT"},
        )
        assert res["approved"] is False
        assert res["human_approved"] is False

    no_cap = await elicit_review_decision(
        _ElicitSession(capable=False, action="accept"), {"draft": "DRAFT"}
    )
    assert no_cap["auto_approve"] is True
    assert no_cap["human_approved"] is False
    assert no_cap["approval_origin"] == "auto_approve"

    ok = await elicit_review_decision(
        _ElicitSession(
            capable=True, action="accept", content={"approved": True}
        ),
        {"draft": "DRAFT"},
    )
    assert ok["approved"] is True
    assert ok["human_approved"] is True
    assert ok["approval_origin"] == "human"
    await _assert_resume_gate_rejects_non_human(rej)


async def _assert_research_and_cited_cleanup(tmp_path: Path) -> None:
    legacy_types = [
        "ClaimEvidenceRelation",
        "ClaimVerificationOrigin",
        "ClaimVersionSource",
    ]
    legacy_consts = ["VALID_CLAIM_RELATIONS", "VALID_VERIFICATION_ORIGINS"]
    for symbol in set(cited_mod.__all__) | set(legacy_types + legacy_consts):
        assert not hasattr(research_doc_ev, symbol), symbol

    doc_file = tmp_path / "study.txt"
    doc_bytes = b"Methods section text."
    doc_file.write_bytes(doc_bytes)
    entry = research_inventory_entry(
        dataset_id="doc_001",
        lane="managed",
        exact_reference="obs://bucket/study.txt",
        safe_basename="study.txt",
        compound_suffix=".txt",
        media_hint="text/plain",
        purpose="document",
        size_bytes=len(doc_bytes),
        comparison_digest=_sha256(doc_bytes.decode("utf-8")),
        snapshot_digest=_sha256(doc_bytes.decode("utf-8")),
        lane_ordinal=0,
        source_span=None,
        user_hint="",
        state_version=1,
        completed_at="2026-08-08T00:00:00+00:00",
        etag="etag-1",
        version_id="v1",
    )

    class _Dl:
        """Fake downloader returning the synthetic local text file."""

        def observe(
            self, entry: ResearchInventoryEntry
        ) -> ManagedDocumentObservation:
            """Return unchanged entry snapshot."""
            return ManagedDocumentObservation(
                exact_reference=entry.exact_reference, snapshot=entry.snapshot
            )

        async def download(
            self, entry: ResearchInventoryEntry
        ) -> ManagedDocumentPayload:
            """Return path and size for the synthetic document."""
            del entry
            return ManagedDocumentPayload(
                path=str(doc_file), size_bytes=len(doc_bytes)
            )

    class _Conv:
        """Fake converter emitting one deterministic section."""

        def convert(
            self,
            entry: ResearchInventoryEntry,
            payload: ManagedDocumentPayload,
        ) -> tuple[ConvertedResearchSection, ...]:
            """Return one synthetic section."""
            del entry, payload
            return (
                ConvertedResearchSection(1, "p1", "Methods section text."),
            )

        def label(self) -> str:
            """Identify fake converter instance."""
            return "fake"

    extracted = await extract_research_evidence(
        ResearchEvidenceRequest(
            inventory=ResearchInputInventory(
                entries=(entry,),
                documents=(entry,),
                datasets=(),
                digest="inventory-digest",
            ),
            effective_query="reproduce study",
            effective_to_original=tuple(range(len("reproduce study"))),
        ),
        _Dl(),
        _Conv(),
    )
    assert extracted.document_digests
    assert "verification_status" not in evidence_persistence_metadata(
        extracted
    )
    det = extract_deterministic_claim_evidence(
        "OsSYN1 raises yield [1].",
        [{"doc_id": "d1", "content": "OsSYN1 raises yield."}],
    )
    assert det[0]["evidence"][0]["relation"] != "supports"

    async def _boom(_prompt: str) -> Any:
        raise RuntimeError("verifier down")

    assert (
        await verify_claim_evidence_post_hoc(
            answer_text="OsSYN1 raises yield [1].",
            doc_list=[{"doc_id": "d1", "content": "OsSYN1 raises yield."}],
            verifier_chat=_boom,
            verify_enabled=True,
        )
        == ()
    )


async def test_real_store_review_publisher_and_research_cleanup(
    tmp_path: Path,
) -> None:
    """Real store backs Review snapshots; Research drops legacy C3 exports."""
    db_path = tmp_path / "claim_store.sqlite"
    storage_root = tmp_path / "claim_storage"
    store = ClaimEvidenceStore(db_path, storage_root)
    access = AccessContext(owner_id="u1", tenant_id="tenant-a")
    pub = StoreBackedReviewPublisher(
        store, access, binding=PublishBinding(run_id="run-rvw-1")
    )
    run = make_non_v2_run(
        SyntheticRunSpec(
            verification_status="incomplete", incomplete_reason="timed_out"
        )
    )
    snap = pub.publish(run, draft_revision=1)
    assert snap.delivery_state == "reference"
    assert snap.claim_evidence_ref is not None
    pub_reload = StoreBackedReviewPublisher(store, access)
    assert pub_reload.get(snap.handle_id) is not None
    updated = pub_reload.record_approval(
        snap.handle_id, human_approved=True, approval_origin="human"
    )
    assert updated is not None and updated.incomplete_reason == "timed_out"
    assert updated.human_approved is True
    foreign_pub = StoreBackedReviewPublisher(
        store, AccessContext(owner_id="u2", tenant_id="tenant-a")
    )
    assert foreign_pub.get(snap.handle_id) is None

    clock_now = [datetime.now(UTC)]
    exp_store = ClaimEvidenceStore(
        db_path, storage_root, clock=lambda: clock_now[0]
    )
    exp_run = make_non_v2_run(
        SyntheticRunSpec(answer_id="ans-exp-1", verification_id="ver-exp-1")
    )
    assert exp_run.bundle is not None
    exp_ref = exp_store.publish(
        exp_run.bundle,
        access,
        binding=PublishBinding(run_id="run-exp-1", ttl_seconds=10),
    )
    clock_now[0] = clock_now[0] + timedelta(seconds=60)
    with pytest.raises(ClaimRecordExpiredError):
        list(exp_store.open_content(exp_ref, access))
    await _assert_research_and_cited_cleanup(tmp_path)
