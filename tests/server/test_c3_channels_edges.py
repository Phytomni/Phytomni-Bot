# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Edge-case tests for C3 v2 HTTP/MCP auth, paging, and request plumbing."""

from __future__ import annotations

import json
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from fastapi import HTTPException
from mcp.shared.exceptions import McpError
from mcp.types import INVALID_PARAMS
from pydantic import AnyUrl
from tests.server.test_c3_channels import SyntheticRunSpec, make_non_v2_run
from tests.support.http_fakes import open_asgi_client

from mcp_server_phytomni.agents.shared.claim_verification.request import (
    ClarificationRequiredError,
)
from mcp_server_phytomni.agents.shared.claim_verification.types import (
    AccessContext,
)
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.api._c3_channel_hooks import (
    attach_and_lock_expert_verification,
    resolve_http_verification_plan,
    review_c3_runtime_scope,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    ClaimEvidenceContractError,
    VerificationRequest,
)
from mcp_server_phytomni.mcp._claim_resources import (
    ClaimResourceRegistry,
    register_claim_resource_handlers,
)
from mcp_server_phytomni.mcp._claim_stream import (
    StreamClaimState,
    build_claim_evidence_event_value,
    clarification_result,
    mcp_verification_scope,
    record_claim_evidence_event,
    resolve_mcp_verification_plan,
    seed_verification_state,
)
from mcp_server_phytomni.mcp.formatting._claim_delivery_codec import (
    delivery_canonical_digest,
    extract_v2_delivery_mapping,
    reconstruct_delivery_payload,
)
from mcp_server_phytomni.mcp.formatting.claim_delivery import (
    DeliveryEncodeOptions,
    encode_delivery,
)
from mcp_server_phytomni.mcp.formatting.models import FormattedToolResult
from mcp_server_phytomni.mcp.schemas import BriefGeneAgent
from mcp_server_phytomni.runtime.claim_store import (
    ClaimAccessDeniedError,
    ClaimCursorError,
    ClaimEvidenceStore,
    ClaimNotFoundError,
    ClaimRecordExpiredError,
    PublishBinding,
)

pytestmark = pytest.mark.server


def test_channel_request_plumbing_and_stream_helpers(
    tasks_db_path: str,
) -> None:
    """Validate NL/option conflicts, routing locks, and stream state."""
    all_req = VerificationRequest(
        request_kind="initial", mode="all", supplement=False
    )
    with pytest.raises(HTTPException) as unsup_exc:
        resolve_http_verification_plan("chat", "hello", all_req)
    assert unsup_exc.value.status_code == 400
    assert resolve_http_verification_plan("chat", "hello", None) is None

    with pytest.raises(HTTPException) as supp_conflict:
        resolve_http_verification_plan(
            "knowledge", "请核验并补充检索", all_req
        )
    assert supp_conflict.value.status_code == 400
    supp_detail = cast(dict[str, Any], supp_conflict.value.detail)
    assert isinstance(supp_detail, dict)
    assert supp_detail["code"] == "verification_clarification_required"
    assert supp_detail["reason_code"] == "conflicting_supplement"

    with pytest.raises(HTTPException) as scope_conflict:
        resolve_http_verification_plan(
            "knowledge", "请核验章节 results", all_req
        )
    scope_detail = cast(dict[str, Any], scope_conflict.value.detail)
    assert isinstance(scope_detail, dict)
    assert scope_detail["reason_code"] == "conflicting_scope"

    with pytest.raises(HTTPException) as bg_exc:
        resolve_http_verification_plan(
            "brief_gene", "AT1G01010--verify", all_req
        )
    assert bg_exc.value.status_code == 400

    expert_args: dict[str, Any] = {"user_query": "OsSYN1 drought"}
    attach_and_lock_expert_verification(
        "KnowledgeAgent", "knowledge", "OsSYN1 drought", expert_args, all_req
    )
    assert expert_args["verification"]["mode"] == "all"

    carrier = SimpleNamespace(claim_state=StreamClaimState())
    with pytest.raises(ClaimEvidenceContractError):
        record_claim_evidence_event(carrier, {"claims": []})
    ev_empty = build_claim_evidence_event_value(
        FormattedToolResult(answer="ok", claim_inventory=())
    )
    assert ev_empty == {"claim_inventory": [], "claim_evidence": []}
    plan = resolve_mcp_verification_plan(
        "brief_gene", "AT1G01010", all_req, {}
    )
    with mcp_verification_scope("review", plan, run_id="run-mcp-scope"):
        pass
    with review_c3_runtime_scope(tasks_db_path, "u1", run_id="run-http-scope"):
        pass
    seeded = seed_verification_state(
        {"user_query": "AT1G01010"},
        BriefGeneAgent(user_query="AT1G01010", verification=all_req),
        {"verification_plan": plan},
    )
    assert seeded["verification_request"]["mode"] == "all"
    assert seeded["verification_plan"] is plan
    assert (
        clarification_result(
            ClarificationRequiredError(
                "conflicting_scope", "Conflict detected."
            )
        )["clarification_required"]
        is True
    )


async def _assert_edge_http_responses(
    monkeypatch: pytest.MonkeyPatch,
    issued_api_key: str,
    store: ClaimEvidenceStore,
    refs: tuple[Any, Any],
    clock_now: list[datetime],
) -> None:
    ref, exp_ref = refs
    api_app = api_app_module.create_app()
    api_app.state.claim_evidence_store = store
    headers = {"Authorization": f"Bearer {issued_api_key}"}
    async with open_asgi_client(
        monkeypatch, api_app, base_url="http://api.test"
    ) as client:
        for query in (
            "claim_id=c1",
            "view=inventory&claim_id=c1",
            "view=detail",
            "view=renew&page_size=2",
        ):
            assert (
                await client.get(
                    f"/v1/claim-evidence/{ref.id}?{query}", headers=headers
                )
            ).status_code == 422
        assert (
            await client.get(
                f"/v1/claim-evidence/{ref.id}?view=inventory&cursor=bad",
                headers=headers,
            )
        ).status_code == 400
        assert (
            await client.get(
                "/v1/claim-evidence/missing-artifact-id", headers=headers
            )
        ).status_code == 404
        assert (
            await client.get(
                f"/v1/claim-evidence/{ref.id}?view=renew", headers=headers
            )
        ).status_code == 200
        clock_now[0] = clock_now[0] + timedelta(seconds=30)
        assert (
            await client.get(
                f"/v1/claim-evidence/{exp_ref.id}", headers=headers
            )
        ).status_code == 410
        api_app.state.claim_access_context = lambda _o, _r: AccessContext(
            owner_id="wrong", tenant_id=None
        )
        assert (
            await client.get(f"/v1/claim-evidence/{ref.id}", headers=headers)
        ).status_code == 404


def _assert_edge_mcp_resources(
    store: ClaimEvidenceStore,
    access: AccessContext,
    ref: Any,
    exp_ref: Any,
) -> None:
    reg = ClaimResourceRegistry()
    sess = SimpleNamespace(session_id="edge-sess")
    reg.register(session=sess, store=store, ref=ref, access=access)
    assert len(reg.list_for_session(sess)) == 1
    assert reg.list_for_session(SimpleNamespace(session_id="other")) == []
    inv_bytes = reg.read_resource(
        f"phytomni://claim-evidence/{ref.id}?view=inventory&page_size=1",
        session=sess,
    )
    assert len(json.loads(inv_bytes)["items"]) == 1
    det_bytes = reg.read_resource(
        f"phytomni://claim-evidence/{ref.id}?view=detail&claim_id=claim-1",
        session=sess,
    )
    assert len(json.loads(det_bytes)["items"]) == 2
    ren_bytes = reg.read_resource(
        f"phytomni://claim-evidence/{ref.id}?view=renew", session=sess
    )
    assert json.loads(ren_bytes)["verification_id"] == ref.verification_id
    with pytest.raises(ClaimRecordExpiredError):
        reg.register(session=sess, store=store, ref=exp_ref, access=access)
        reg.read_resource(
            f"phytomni://claim-evidence/{exp_ref.id}", session=sess
        )
    with pytest.raises(ClaimCursorError):
        reg.read_resource(
            f"phytomni://claim-evidence/{ref.id}?view=bogus", session=sess
        )
    with pytest.raises(ClaimNotFoundError):
        reg.read_resource("phytomni://claim-evidence/no-such", session=sess)
    with pytest.raises(ClaimAccessDeniedError):
        reg.read_resource(f"http://evil/{ref.id}", session=sess)


async def test_channel_edges_http_and_mcp_resources(
    monkeypatch: pytest.MonkeyPatch,
    issued_api_key: str,
    tasks_db_path: str,
    tmp_path: Path,
) -> None:
    """Exercise HTTP/MCP error codes, paging, renewal, and expiration."""
    clock_now = [datetime.now(UTC)]
    store = ClaimEvidenceStore(
        tasks_db_path, tmp_path / "edge_storage", clock=lambda: clock_now[0]
    )
    access = AccessContext(owner_id="u1", tenant_id=None)
    run = make_non_v2_run(
        SyntheticRunSpec(answer_id="ans-edge-1", verification_id="ver-edge-1")
    )
    exp_run = make_non_v2_run(
        SyntheticRunSpec(
            answer_id="ans-edge-exp", verification_id="ver-edge-exp"
        )
    )
    assert run.bundle is not None and exp_run.bundle is not None
    ref = store.publish(
        run.bundle, access, binding=PublishBinding(run_id="run-edge-1")
    )
    exp_ref = store.publish(
        exp_run.bundle,
        access,
        binding=PublishBinding(run_id="run-edge-exp", ttl_seconds=5),
    )
    await _assert_edge_http_responses(
        monkeypatch, issued_api_key, store, (ref, exp_ref), clock_now
    )
    _assert_edge_mcp_resources(store, access, ref, exp_ref)


def _assert_invalid_resource_uris(
    reg: ClaimResourceRegistry, artifact_id: str, sess: Any
) -> None:
    for bad_uri in (
        f"phytomni://claim-evidence/{artifact_id}/extra",
        "phytomni://claim-evidence/bad$id!",
    ):
        with pytest.raises(ClaimAccessDeniedError):
            reg.read_resource(bad_uri, session=sess)
    for bad_query in (
        "unknown=1",
        "view=inventory&view=detail",
        "view=inventory&page_size=abc",
        "view=inventory&page_size=999",
        "claim_id=c1",
        "view=inventory&claim_id=c1",
        "view=detail",
        "view=renew&cursor=tok",
    ):
        with pytest.raises(ClaimCursorError):
            reg.read_resource(
                f"phytomni://claim-evidence/{artifact_id}?{bad_query}",
                session=sess,
            )


def make_capturing_resource_server(handlers: dict[str, Any]) -> Any:
    """Return a minimal MCP server fake capturing resource callbacks."""

    class _FakeServer:
        """Minimal server recording MCP resource callbacks."""

        def list_resources(self) -> Any:
            """Capture list_resources handler."""

            def _bind(fn: Any) -> Any:
                handlers["list"] = fn
                return fn

            return _bind

        def read_resource(self) -> Any:
            """Capture read_resource handler."""

            def _bind(fn: Any) -> Any:
                handlers["read"] = fn
                return fn

            return _bind

    return _FakeServer()


async def _assert_broken_resource_handler(
    server_factory: Any,
    ctx_var: ContextVar[Any],
    anon_sess: Any,
    pair: tuple[Any, AccessContext],
    handlers: dict[str, Any],
) -> None:
    broken_reg = ClaimResourceRegistry()
    broken_store = SimpleNamespace(
        open_content=lambda _ref, _access, **_kw: (_ for _ in ()).throw(
            OSError("disk read failed")
        )
    )
    broken_uri = broken_reg.register(
        session=anon_sess,
        store=cast(Any, broken_store),
        ref=pair[0],
        access=pair[1],
    )
    token = ctx_var.set(SimpleNamespace(session=anon_sess))
    register_claim_resource_handlers(
        server_factory(), ctx_var, registry=broken_reg
    )
    try:
        with pytest.raises(McpError):
            await handlers["read"](AnyUrl(broken_uri))
    finally:
        ctx_var.reset(token)


async def test_claim_resource_handlers_and_uri_validation(
    tasks_db_path: str, tmp_path: Path
) -> None:
    """Cover MCP resource handler wiring, error mapping, and URI guards."""
    store = ClaimEvidenceStore(tasks_db_path, tmp_path / "res_storage")
    access = AccessContext(owner_id="u1", tenant_id=None)
    run = make_non_v2_run(
        SyntheticRunSpec(answer_id="ans-res-1", verification_id="ver-res-1")
    )
    assert run.bundle is not None
    ref = store.publish(
        run.bundle, access, binding=PublishBinding(run_id="run-res-1")
    )
    reg = ClaimResourceRegistry()
    with pytest.raises(ValueError, match="session"):
        reg.register(session=None, store=store, ref=ref, access=access)
    assert reg.list_for_session(None) == []
    anon_sess = SimpleNamespace()
    uri = reg.register(session=anon_sess, store=store, ref=ref, access=access)
    _assert_invalid_resource_uris(reg, ref.id, anon_sess)

    handlers: dict[str, Any] = {}
    ctx_var: ContextVar[Any] = ContextVar("fake_mcp_ctx")
    register_claim_resource_handlers(
        make_capturing_resource_server(handlers), ctx_var, registry=reg
    )
    assert await handlers["list"]() == []
    with pytest.raises(McpError) as no_sess_exc:
        await handlers["read"](AnyUrl(uri))
    assert no_sess_exc.value.error.code == INVALID_PARAMS

    token = ctx_var.set(SimpleNamespace(session=anon_sess))
    try:
        assert len(await handlers["list"]()) == 1
        assert (
            json.loads(await handlers["read"](AnyUrl(uri)))["verification_id"]
            == ref.verification_id
        )
        with pytest.raises(McpError):
            await handlers["read"](
                AnyUrl("phytomni://claim-evidence/missing-id")
            )
    finally:
        ctx_var.reset(token)
    await _assert_broken_resource_handler(
        lambda: make_capturing_resource_server(handlers),
        ctx_var,
        anon_sess,
        (ref, access),
        handlers,
    )


def _assert_bad_delivery_payloads() -> None:
    bad_payloads: tuple[Any, ...] = (
        "not-a-mapping",
        {"schema_version": 1, "delivery_state": "inline"},
        {"schema_version": 2, "delivery_state": "bogus"},
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "items": [{"claims": []}],
        },
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "unavailable_reason": "x",
        },
        {"schema_version": 2, "delivery_state": "inline"},
        {
            "schema_version": 2,
            "delivery_state": "inline",
            "claim_inventory": [],
            "claim_evidence": [],
        },
        {
            "schema_version": 2,
            "delivery_state": "reference",
            "claim_evidence": [],
        },
        {"schema_version": 2, "delivery_state": "reference"},
        {
            "schema_version": 2,
            "delivery_state": "unavailable",
            "claim_evidence": [],
        },
        {
            "schema_version": 2,
            "delivery_state": "unavailable",
            "unavailable_reason": "  ",
        },
    )
    for bad_payload in bad_payloads:
        with pytest.raises(ClaimEvidenceContractError):
            reconstruct_delivery_payload(bad_payload)


def test_claim_delivery_codec_and_encode_edges(
    tasks_db_path: str, tmp_path: Path
) -> None:
    """Cover tri-state envelope extraction, validation, and error paths."""
    access = AccessContext(owner_id="u1", tenant_id=None)
    store = ClaimEvidenceStore(tasks_db_path, tmp_path / "codec_storage")
    run = make_non_v2_run(
        SyntheticRunSpec(answer_id="ans-cod-1", verification_id="ver-cod-1")
    )
    assert run.bundle is not None
    ref = store.publish(
        run.bundle, access, binding=PublishBinding(run_id="run-cod-1")
    )
    ref_payload = {
        "schema_version": 2,
        "delivery_state": "reference",
        "verification_id": ref.verification_id,
        "claim_evidence_ref": ref.model_dump(mode="json"),
        "extra_ignored": "ok",
    }
    assert extract_v2_delivery_mapping({"unrelated": 1}) is None
    assert "extra_ignored" not in (
        extract_v2_delivery_mapping(ref_payload) or {}
    )
    assert delivery_canonical_digest(ref_payload) == ref.content_sha256

    unavail_payload = {
        "schema_version": 2,
        "delivery_state": "unavailable",
        "verification_id": ref.verification_id,
        "unavailable_reason": "store_unavailable",
        "extra_ignored": "ok",
    }
    extracted_unavail = extract_v2_delivery_mapping(unavail_payload)
    assert extracted_unavail is not None
    assert "extra_ignored" not in extracted_unavail
    assert (
        reconstruct_delivery_payload(extracted_unavail)["unavailable_reason"]
        == "store_unavailable"
    )
    with pytest.raises(ClaimEvidenceContractError):
        delivery_canonical_digest(extracted_unavail)
    _assert_bad_delivery_payloads()

    with pytest.raises(ValueError, match="limit_bytes"):
        encode_delivery(run, limit_bytes=-1, access=access)
    for bad_reason in ("http://secret/path", "x" * 200):
        sanitized = encode_delivery(
            run,
            limit_bytes=65_536,
            access=access,
            options=DeliveryEncodeOptions(unavailable_reason=bad_reason),
        )
        assert sanitized["unavailable_reason"] == "verification_unavailable"
    fail_store = SimpleNamespace(
        publish=lambda *_a, **_k: (_ for _ in ()).throw(OSError("disk full"))
    )
    failed_store = encode_delivery(
        run,
        limit_bytes=1,
        access=access,
        options=DeliveryEncodeOptions(store=cast(Any, fail_store)),
    )
    assert failed_store["delivery_state"] == "unavailable"
    assert failed_store["unavailable_reason"] == "store_publish_failed"
