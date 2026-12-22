# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression tests for C3 v2 channel wiring, redaction, and approval fixes."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import AsyncIterator
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from mcp.shared.exceptions import McpError
from pydantic import AnyUrl
from tests.server.test_c3_channels import (
    _DOC_ID_CON,
    SyntheticRunSpec,
    make_non_v2_run,
    make_pending_review_state,
)
from tests.server.test_c3_channels_edges import make_capturing_resource_server

from mcp_server_phytomni.agents.review.claim_review import (
    handle_review_resume,
)
from mcp_server_phytomni.agents.review.claim_review_publisher import (
    InMemoryReviewPublisher,
    current_review_publisher,
)
from mcp_server_phytomni.agents.shared.claim_verification import (
    _primary_hooks as _ph,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.api import a2ui_resume as a2ui_resume_mod
from mcp_server_phytomni.api import a2ui_runtime as a2ui_runtime_mod
from mcp_server_phytomni.api import agent_runs as agent_runs_mod
from mcp_server_phytomni.api import app as api_app_mod
from mcp_server_phytomni.api._c3_channel_hooks import (
    HttpC3ScopeConfig,
    attach_http_recorded_delivery,
    expert_c3_scope,
    http_c3_verification_scope,
    resolve_http_access_context,
    review_c3_runtime_scope,
)
from mcp_server_phytomni.api.agent_run_pipeline import AgentRunPreparation
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimEvidenceContractError,
    EvidenceRef,
    VerificationRequest,
)
from mcp_server_phytomni.mcp import app as mcp_app_mod
from mcp_server_phytomni.mcp._claim_resources import (
    DEFAULT_CLAIM_RESOURCE_REGISTRY,
    ClaimResourceRegistry,
    register_claim_resource_handlers,
)
from mcp_server_phytomni.mcp._claim_stream import (
    DeliveryAttachmentConfig,
    StreamClaimState,
    apply_stream_claim_evidence,
    attach_recorded_delivery,
    record_claim_evidence_event,
)
from mcp_server_phytomni.mcp.formatting._claim_delivery_codec import (
    delivery_canonical_digest,
    extract_v2_delivery_mapping,
    reconstruct_delivery_payload,
)
from mcp_server_phytomni.mcp.formatting.cited import (
    format_cited_message_result,
)
from mcp_server_phytomni.mcp.formatting.claim_delivery import encode_delivery
from mcp_server_phytomni.mcp.formatting.redaction import strip_agent_result
from mcp_server_phytomni.mcp.result_formatting import (
    build_tool_result_envelope,
)
from mcp_server_phytomni.mcp.schemas import BriefGeneAgent
from mcp_server_phytomni.runtime.claim_review_store_publisher import (
    StoreBackedReviewPublisher,
)
from mcp_server_phytomni.runtime.claim_store import (
    ClaimEvidenceStore,
    PublishBinding,
)
from mcp_server_phytomni.runtime.decision_events import latest_decision_event
from mcp_server_phytomni.runtime.run_registry import (
    RunRegistry,
    RunRequestInfo,
)

pytestmark = pytest.mark.server


async def test_inline_redaction_preserves_digest_or_fails_closed() -> None:
    """Clean inline v2 keeps exact SHA-256; secrets fail closed."""
    access = AccessContext(
        owner_id="u1",
        tenant_id="t1",
        material_permissions=frozenset({_DOC_ID_CON}),
    )
    clean_run = make_non_v2_run()
    clean_enc = encode_delivery(clean_run, limit_bytes=65_536, access=access)
    clean_out = strip_agent_result({"formatted": clean_enc})["formatted"]
    assert clean_out["delivery_state"] == "inline"
    assert delivery_canonical_digest(clean_out) == delivery_canonical_digest(
        clean_enc
    )
    assert reconstruct_delivery_payload(clean_out)["delivery_state"] == (
        "inline"
    )

    secret_enc = dict(clean_enc)
    tampered_rows = [dict(row) for row in clean_enc["claim_evidence"]]
    tampered_rows[0]["snippet"] = "token=Bearer sk-secret-value-12345"
    secret_enc["claim_evidence"] = tampered_rows
    redacted_out = strip_agent_result({"formatted": secret_enc})["formatted"]
    assert redacted_out["delivery_state"] == "unavailable"
    assert redacted_out["unavailable_reason"] == "restricted_content_redacted"
    assert "sk-secret-value" not in json.dumps(redacted_out)
    assert "transport_metadata" not in redacted_out
    assert "claim_evidence" not in redacted_out
    assert reconstruct_delivery_payload(redacted_out)["delivery_state"] == (
        "unavailable"
    )


async def test_handle_review_resume_rejects_action_and_false_human() -> None:
    """Reject cancel/decline/reject actions and human_approved=False."""
    pub = InMemoryReviewPublisher()
    state = make_pending_review_state(pub, make_non_v2_run())
    agent = SimpleNamespace(_c3_publisher=pub)
    for decision in (
        {"action": "cancel", "approved": True},
        {"action": "decline", "approved": True},
        {"action": "reject", "approved": True},
        {"approved": True, "human_approved": False},
    ):
        delta = await handle_review_resume(
            agent, state, decision, next_round=1
        )
        outcome = delta["c3_review_outcome"]
        assert outcome["approved"] is False
        assert outcome["human_approved"] is False


def _assert_other_tenant_update_blocked(
    store: ClaimEvidenceStore, db_path: str, handle_id: str
) -> None:
    other_tenant_pub = StoreBackedReviewPublisher(
        store, AccessContext(owner_id="u1", tenant_id="tenant-b")
    )
    assert (
        other_tenant_pub.record_approval(
            handle_id, human_approved=False, approval_origin="rejected"
        )
        is None
    )
    with closing(sqlite3.connect(db_path)) as conn:
        row = conn.execute(
            "SELECT human_approved, approval_origin "
            "FROM c3_review_draft_snapshots WHERE handle_id = ?",
            (handle_id,),
        ).fetchone()
    assert row == (1, "human")


async def test_store_publisher_reloads_run_and_guards_tenant(
    tmp_path: Path,
) -> None:
    """Fresh publisher reloads bundle+run and enforces tenant on UPDATE."""
    db_path = str(tmp_path / "rvw_reload.sqlite")
    store = ClaimEvidenceStore(db_path, tmp_path / "rvw_storage")
    access = AccessContext(owner_id="u1", tenant_id="tenant-a")
    pub_first = StoreBackedReviewPublisher(
        store, access, binding=PublishBinding(run_id="run-rvw-reload")
    )
    run = make_non_v2_run(
        SyntheticRunSpec(
            verification_status="incomplete", incomplete_reason="timed_out"
        )
    )
    state = make_pending_review_state(pub_first, run)
    handle_id = state["c3_pending_draft"]["handle_id"]
    pub_fresh = StoreBackedReviewPublisher(store, access)
    reloaded = pub_fresh.get(handle_id)
    assert reloaded is not None and reloaded.run is not None
    assert reloaded.bundle is not None
    delta = await handle_review_resume(
        SimpleNamespace(_c3_publisher=pub_fresh),
        state,
        {"approved": True},
        next_round=1,
    )
    assert delta["c3_review_outcome"]["human_approved"] is True
    assert delta["c3_review_outcome"]["incomplete_reason"] == "timed_out"
    assert delta["c3_review_outcome"]["delivery_status"] == "degraded"
    _assert_other_tenant_update_blocked(store, db_path, handle_id)


def test_chat_a2ui_resume_records_approve_for_accepted_true(
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """Chat A2UI resume uses ``accepted`` instead of misrecording reject."""
    monkeypatch.setattr(
        a2ui_resume_mod, "record_approval_steps", lambda *_a, **_k: ()
    )
    record_before = getattr(a2ui_resume_mod, "_record_resume_before")
    target = (tasks_db_path, None, "run-chat-acc-1", "chat", "op-chat-1")
    event = record_before(
        target,
        {"surface": "chat_confirm"},
        {"accepted": True},
        (),
    )
    assert event is not None
    assert event.action == "approve"
    stored = latest_decision_event(
        execution_id=None,
        run_id="run-chat-acc-1",
        stage="resume",
        db_path=tasks_db_path,
    )
    assert stored is not None
    assert stored.action == "approve"


def test_legacy_alias_paths_strict_format_and_empty_stream_tables() -> None:
    """Reject aliases pre-whitelist, validate v2 strictly, keep empty []."""
    with pytest.raises(ClaimEvidenceContractError) as ext_exc:
        extract_v2_delivery_mapping(
            {
                "schema_version": 2,
                "delivery_state": "inline",
                "claim_text": "bad",
            }
        )
    assert "claim_text" in ext_exc.value.field_path

    carrier = SimpleNamespace(claim_state=StreamClaimState())
    with pytest.raises(ClaimEvidenceContractError) as ev_exc:
        record_claim_evidence_event(
            carrier, {"items": [{"evidence_excerpt": "legacy"}]}
        )
    assert "evidence_excerpt" in ev_exc.value.field_path

    with pytest.raises(ClaimEvidenceContractError):
        format_cited_message_result(
            {
                "choices": [
                    {
                        "message": {
                            "content": "Answer",
                            "doc_list": [],
                            "claim_delivery": {
                                "schema_version": 2,
                                "delivery_state": "inline",
                            },
                        }
                    }
                ]
            }
        )

    record_claim_evidence_event(
        carrier, {"claim_inventory": [], "claim_evidence": []}
    )
    formatted: dict[str, Any] = {"answer": "ok"}
    result: dict[str, Any] = {"formatted": formatted}
    apply_stream_claim_evidence(carrier, formatted, result)
    assert formatted["claim_inventory"] == []
    assert formatted["claim_evidence"] == []


async def _assert_live_revocation(
    reg: ClaimResourceRegistry, sess: Any, uri: str, ver_id: str
) -> None:
    current_perms = {"perms": frozenset({_DOC_ID_CON})}
    resolver_calls: list[Any] = []
    handlers: dict[str, Any] = {}
    ctx_var: ContextVar[Any] = ContextVar("live_mcp_ctx")

    def _resolve(session: Any, base: AccessContext) -> AccessContext:
        resolver_calls.append(session)
        return AccessContext(
            owner_id=base.owner_id,
            tenant_id=base.tenant_id,
            material_permissions=current_perms["perms"],
        )

    register_claim_resource_handlers(
        make_capturing_resource_server(handlers),
        ctx_var,
        registry=reg,
        access_resolver=_resolve,
    )
    foreign_token = ctx_var.set(
        SimpleNamespace(session=SimpleNamespace(session_id="foreign-sess"))
    )
    try:
        with pytest.raises(McpError):
            await handlers["read"](AnyUrl(uri))
        assert not resolver_calls
    finally:
        ctx_var.reset(foreign_token)
    token = ctx_var.set(SimpleNamespace(session=sess))
    try:
        assert (
            json.loads(await handlers["read"](AnyUrl(uri)))["verification_id"]
            == ver_id
        )
        current_perms["perms"] = frozenset()
        with pytest.raises(McpError):
            await handlers["read"](AnyUrl(uri))
    finally:
        ctx_var.reset(token)


async def test_live_access_revocation_and_wired_production_paths(
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
    tmp_path: Path,
) -> None:
    """Verify wired encode_delivery, MCP resources, stdio, and HTTP plans."""
    store = ClaimEvidenceStore(tasks_db_path, tmp_path / "wired_storage")
    initial_access = AccessContext(
        owner_id="u1",
        tenant_id="tenant-a",
        material_permissions=frozenset({_DOC_ID_CON}),
    )
    run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-wired-1",
            verification_id="ver-wired-1",
            mode="restricted",
            pad_bytes=2048,
        )
    )
    reg = ClaimResourceRegistry()
    sess = SimpleNamespace(session_id="wired-sess")
    payload = {"choices": [{"message": {"content": "ok", "doc_list": []}}]}
    with _ph.primary_verification_scope(
        _ph.PrimaryVerificationContext(recorded_runs=[run])
    ):
        attached = attach_recorded_delivery(
            payload,
            config=DeliveryAttachmentConfig(
                store=store,
                access=initial_access,
                run_id="run-wired-1",
                session=sess,
                registry=reg,
                limit_bytes=128,
            ),
        )
    delivery = attached["choices"][0]["message"]["claim_delivery"]
    assert delivery["delivery_state"] == "reference"
    ref = EvidenceRef.model_validate(delivery["claim_evidence_ref"])
    listed = reg.list_for_session(sess)
    assert len(listed) == 1
    await _assert_live_revocation(
        reg, sess, str(listed[0].uri), ref.verification_id
    )
    await _assert_brief_gene_stdio_and_http_scopes(
        monkeypatch, tasks_db_path, run
    )


async def _assert_http_scope_bindings(
    tasks_db_path: str, run: Any, payload_msg: dict[str, Any]
) -> None:
    access = AccessContext(
        owner_id="u1",
        tenant_id="tenant-x",
        material_permissions=frozenset({_DOC_ID_CON}),
    )
    cfg = HttpC3ScopeConfig(
        db_path=tasks_db_path,
        owner="u1",
        run_id="run-http-nl",
        tenant_id="tenant-x",
        material_permissions=frozenset({_DOC_ID_CON}),
    )
    with http_c3_verification_scope("knowledge", "请核验", None, cfg) as ctx:
        assert ctx is not None and ctx.plan is not None
        assert ctx.plan.mode == "all"
        assert ctx.verify_kwargs.get("access_context") == access
        ctx.recorded_runs.append(run)
        env = build_tool_result_envelope("KnowledgeAgent", payload_msg)
        updated = attach_http_recorded_delivery(
            env, ctx, cfg, tool_name="KnowledgeAgent"
        )
        assert updated.formatted.claim_delivery is not None
    with expert_c3_scope(
        "KnowledgeAgent",
        "knowledge",
        SimpleNamespace(user_query="请核验", verification=None),
        {"user_query": "请核验"},
    ) as exp_plan:
        assert exp_plan is not None and exp_plan.locked_at_routing is True
        active = _ph.current_primary_verification()
        assert active is not None and active.plan is exp_plan
    persistence = SimpleNamespace(current_access_context=lambda _o: access)
    assert resolve_http_access_context("u1", persistence) == access
    with review_c3_runtime_scope(
        tasks_db_path, "u1", run_id="run-rvw-ten", access=access
    ) as rvw_pub:
        snap = rvw_pub.publish(run, draft_revision=1)
        wrong_tenant = StoreBackedReviewPublisher(
            ClaimEvidenceStore(tasks_db_path, Path(tasks_db_path).parent),
            AccessContext(owner_id="u1", tenant_id="other"),
        )
        assert wrong_tenant.get(snap.handle_id) is None


async def _assert_brief_gene_stdio_and_http_scopes(
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
    run: Any,
) -> None:
    req = VerificationRequest(
        request_kind="initial", mode="all", supplement=False
    )
    monkeypatch.setattr(
        mcp_app_mod,
        "brief_gene_stream_seed",
        lambda args: (object(), {"gene": args.user_query}),
    )
    _, bg_seed = getattr(mcp_app_mod, "_graph_stream_target")(
        "BriefGeneAgent",
        BriefGeneAgent(user_query="AT1G01010", verification=req),
    )
    assert bg_seed["verification_request"]["mode"] == "all"
    seen_pub: dict[str, Any] = {}
    payload_msg = {"choices": [{"message": {"content": "ok", "doc_list": []}}]}

    async def _fake_ticks(
        _app: Any, _state: Any, _run_id: str, sink: list[Any]
    ) -> AsyncIterator[dict[str, Any]]:
        seen_pub["publisher"] = current_review_publisher()
        sink.append({"final_response": payload_msg})
        empty_ticks: tuple[dict[str, Any], ...] = ()
        for item in empty_ticks:
            yield item

    monkeypatch.setattr(
        mcp_app_mod, "review_stream_target", lambda *_a, **_k: (object(), {})
    )
    monkeypatch.setattr(mcp_app_mod, "_astream_progress_ticks", _fake_ticks)
    monkeypatch.setattr(mcp_app_mod, "detect_interrupt", lambda *_a: None)
    monkeypatch.setattr(
        mcp_app_mod, "_maybe_enrich_cited", lambda *_a: _noop_async()
    )
    monkeypatch.setattr(
        mcp_app_mod, "resolve_tasks_db_path", lambda: tasks_db_path
    )
    await getattr(mcp_app_mod, "_drive_stdio_progress")(
        "ReviewAgent",
        {"user_query": "请核验", "obs_file_list": []},
        progress_token="tok",
        session=SimpleNamespace(),
        run_id="run-stdio-rvw",
    )
    assert isinstance(seen_pub["publisher"], StoreBackedReviewPublisher)
    await _assert_http_scope_bindings(tasks_db_path, run, payload_msg)


async def _noop_async() -> None:
    return None


async def test_stdio_progress_attaches_merged_delivery_and_registers_ref(
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """Stdio terminal payload merges first and registers ref resources."""
    large_run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-stdio-ref",
            verification_id="ver-stdio-ref",
            mode="normal",
            pad_bytes=70_000,
        )
    )
    small_run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-stdio-inl",
            verification_id="ver-stdio-inl",
            mode="normal",
            pad_bytes=0,
        )
    )
    payload_msg = {"choices": [{"message": {"content": "ok", "doc_list": []}}]}
    stdio_sess = SimpleNamespace(session_id="stdio-ref-sess")
    inline_sess = SimpleNamespace(session_id="stdio-inl-sess")
    run_box: dict[str, Any] = {"run": large_run, "key": "final_response"}

    async def _fake_ticks(
        _app: Any, _state: Any, _run_id: str, sink: list[Any]
    ) -> AsyncIterator[dict[str, Any]]:
        ctx = _ph.current_primary_verification()
        assert ctx is not None
        ctx.recorded_runs.append(run_box["run"])
        sink.append({run_box["key"]: payload_msg})
        empty_ticks: tuple[dict[str, Any], ...] = ()
        for item in empty_ticks:
            yield item

    monkeypatch.setattr(
        mcp_app_mod, "review_stream_target", lambda *_a, **_k: (object(), {})
    )
    monkeypatch.setattr(mcp_app_mod, "_astream_progress_ticks", _fake_ticks)
    monkeypatch.setattr(mcp_app_mod, "detect_interrupt", lambda *_a: None)
    monkeypatch.setattr(
        mcp_app_mod, "_maybe_enrich_cited", lambda *_a: _noop_async()
    )
    monkeypatch.setattr(
        mcp_app_mod, "resolve_tasks_db_path", lambda: tasks_db_path
    )
    ref_resp = await getattr(mcp_app_mod, "_drive_stdio_progress")(
        "ReviewAgent",
        {"user_query": "请核验", "obs_file_list": []},
        progress_token="tok-ref",
        session=stdio_sess,
        run_id="run-stdio-ref",
    )
    ref_body = json.loads(ref_resp[0].text)
    assert ref_body["formatted"]["schema_version"] == 2
    assert ref_body["formatted"]["delivery_state"] == "reference"
    assert "claim_evidence_ref" in ref_body["formatted"]
    assert (
        len(DEFAULT_CLAIM_RESOURCE_REGISTRY.list_for_session(stdio_sess)) == 1
    )
    run_box["run"] = small_run
    run_box["key"] = "main_response"
    inl_resp = await getattr(mcp_app_mod, "_drive_stdio_progress")(
        "ReviewAgent",
        {"user_query": "请核验", "obs_file_list": []},
        progress_token="tok-inl",
        session=inline_sess,
        run_id="run-stdio-inl",
    )
    inl_body = json.loads(inl_resp[0].text)
    assert inl_body["formatted"]["schema_version"] == 2
    assert inl_body["formatted"]["delivery_state"] == "inline"


def _build_mt_review_deps(
    tasks_db_path: str, mt_access: AccessContext
) -> SimpleNamespace:
    async def _fake_fmt(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return {"formatted": {"answer": "ok"}, "execution": {}}

    persistence = SimpleNamespace(
        registry_factory=RunRegistry,
        current_user=lambda: "u1",
        tasks_db_path=lambda: tasks_db_path,
        format_review_result=_fake_fmt,
        current_access_context=lambda _o: mt_access,
    )
    graphs = SimpleNamespace(
        validate_review=lambda raw: SimpleNamespace(
            user_query=raw["user_query"], verification=None
        ),
        review_graph=object,
        review_initial_state=lambda _args: {},
    )
    return SimpleNamespace(graphs=graphs, persistence=persistence)


async def test_native_http_review_preserves_tenant_and_permissions(
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """Native HTTP Review interrupt keeps persistence tenant and perms."""
    mt_access = AccessContext(
        owner_id="u1",
        tenant_id="tenant-mt",
        material_permissions=frozenset({_DOC_ID_CON}),
    )
    run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-http-mt",
            verification_id="ver-http-mt",
            mode="restricted",
        )
    )
    captured: dict[str, Any] = {}

    async def _fake_invoke_graph(
        _graph: Any, _state: Any, **_kwargs: Any
    ) -> dict[str, Any]:
        pub = current_review_publisher()
        assert isinstance(pub, StoreBackedReviewPublisher)
        snap = pub.publish(run, draft_revision=1)
        captured["handle_id"] = snap.handle_id
        ctx = _ph.current_primary_verification()
        captured["access"] = (
            ctx.verify_kwargs.get("access_context") if ctx else None
        )
        return {"choices": [{"message": {"content": "ok", "doc_list": []}}]}

    deps = _build_mt_review_deps(tasks_db_path, mt_access)
    monkeypatch.setattr(api_app_mod, "current_request_user", lambda: "u1")
    monkeypatch.setattr(
        api_app_mod, "_a2ui_runtime_dependencies", lambda: deps
    )
    monkeypatch.setattr(
        api_app_mod, "resolve_tasks_db_path", lambda: tasks_db_path
    )
    monkeypatch.setattr(a2ui_runtime_mod, "invoke_graph", _fake_invoke_graph)
    monkeypatch.setattr(a2ui_runtime_mod, "detect_interrupt", lambda *_a: None)
    prepared = AgentRunPreparation(
        tool_name="ReviewAgent",
        owner="u1",
        request_info=RunRequestInfo(
            dialogue_id="dlg-mt",
            query="请核验",
            tool_name="ReviewAgent",
            request_json="{}",
        ),
        resolve_meta={},
    )
    body, status = await getattr(agent_runs_mod, "_invoke_prepared_agent_run")(
        {
            "agent": "review",
            "arguments": {"user_query": "请核验", "obs_file_list": []},
            "debug": False,
        },
        prepared,
    )
    assert status == 200 and body["status"] == "succeeded"
    assert captured["access"] == mt_access
    store = ClaimEvidenceStore(tasks_db_path, Path(tasks_db_path).parent)
    same_tenant = StoreBackedReviewPublisher(store, mt_access)
    wrong_tenant = StoreBackedReviewPublisher(
        store, AccessContext(owner_id="u1", tenant_id="other")
    )
    assert same_tenant.get(captured["handle_id"]) is not None
    assert wrong_tenant.get(captured["handle_id"]) is None


def test_expert_scope_locks_with_access_and_http_scope_restores_kwargs(
    tasks_db_path: str,
) -> None:
    """expert_c3_scope binds access and http scope restores verify_kwargs."""
    scoped_access = AccessContext(
        owner_id="u1",
        tenant_id="tenant-e",
        supplement_authorized=True,
    )
    req = VerificationRequest(
        request_kind="initial", mode="all", supplement=True
    )
    with expert_c3_scope(
        "KnowledgeAgent",
        "knowledge",
        SimpleNamespace(user_query="请核验", verification=req),
        {"user_query": "请核验"},
        access=scoped_access,
    ) as plan:
        assert plan is not None and plan.locked_at_routing is True
        assert plan.scope.supplement_authorized is True
        active = _ph.current_primary_verification()
        assert active is not None
        assert active.verify_kwargs.get("access_context") == scoped_access
        cfg = HttpC3ScopeConfig(
            db_path=tasks_db_path,
            owner="u1",
            run_id="run-restore",
            tenant_id="tenant-e",
        )
        outer_ctx = _ph.PrimaryVerificationContext(
            plan=plan, verify_kwargs={"verification_id": "keep-id"}
        )
        with _ph.primary_verification_scope(outer_ctx):
            with http_c3_verification_scope("knowledge", "请核验", None, cfg):
                assert outer_ctx.verify_kwargs.get("access_context") == (
                    cfg.to_access()
                )
            assert outer_ctx.verify_kwargs == {"verification_id": "keep-id"}
            with (
                pytest.raises(RuntimeError),
                http_c3_verification_scope("knowledge", "请核验", None, cfg),
            ):
                raise RuntimeError("boom")
            assert outer_ctx.verify_kwargs == {"verification_id": "keep-id"}
