# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pre-routing HTTP, V2, MCP, client, and CLI tests for C3 rechecks."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI
from mcp.shared.exceptions import McpError
from pydantic import ValidationError
from tests.server.test_api_app_compatibility import _REAL_ASYNC_REQUEST
from tests.server.test_c3_recheck import (
    _ANSWER_TEXT,
    _DOC_CON,
    _SOURCE_ID,
    FixtureSpec,
    RecheckFixture,
    _fake_verifier,
    _record_counts,
    _setup_fixture,
)
from tests.support.http_fakes import open_asgi_client

from mcp_client_phytomni import main as cli_main
from mcp_client_phytomni.client import PhytomniMcpClient
from mcp_client_phytomni.http_client import PhytomniHttpClient
from mcp_server_phytomni.agents.shared.claim_verification import (
    AccessContext,
    recheck,
)
from mcp_server_phytomni.agents.shared.claim_verification.recheck import (
    InMemoryRecheckRegistry,
    RecheckPrerequisiteError,
    RegisteredVerificationSource,
    SourceManifestState,
)
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.api.app_support import error_response
from mcp_server_phytomni.api.auth import ApiKeyStore
from mcp_server_phytomni.api.error_handlers import register_error_handlers
from mcp_server_phytomni.api.execution_dispatch import (
    ExecutionDispatchServices,
    build_execution_command_invoker,
)
from mcp_server_phytomni.api.routes.executions_v2 import (
    ExecutionV2RouteDependencies,
    register_execution_v2_routes,
)
from mcp_server_phytomni.api.schemas import (
    ChatCompletionRequest,
    ChatMessage,
    ExpertQueryRequest,
)
from mcp_server_phytomni.contracts.claim_evidence import VerificationRequest
from mcp_server_phytomni.mcp import app as mcp_app_mod
from mcp_server_phytomni.mcp import handlers as mcp_handlers
from mcp_server_phytomni.mcp.schemas import BriefGeneAgent
from mcp_server_phytomni.runtime._execution_c3_recheck import (
    RecheckAccessRequest,
    RecheckRuntime,
)
from mcp_server_phytomni.runtime.claim_recheck_store import (
    compute_segment_digests,
)
from mcp_server_phytomni.runtime.execution_entrypoint_v2 import (
    invoke_public_agent,
)
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    EXPERT_ROUTER_AGENT_SLUG,
)

pytestmark = pytest.mark.server


def _configure_http_app(
    fx: RecheckFixture,
    monkeypatch: pytest.MonkeyPatch,
    perms: dict[str, frozenset[str]] | None = None,
) -> tuple[FastAPI, dict[str, int]]:
    calls = {"routing": 0, "generation": 0}

    async def fail_route(*_args: Any, **_kwargs: Any) -> Any:
        calls["routing"] += 1
        raise AssertionError("Expert routing must not run for recheck")

    async def fail_tool(*_args: Any, **_kwargs: Any) -> Any:
        calls["generation"] += 1
        raise AssertionError("Generation tool must not run for recheck")

    def resolve_access(owner: str, _ctx: Any) -> AccessContext:
        allowed = perms["set"] if perms is not None else frozenset({_DOC_CON})
        return AccessContext(owner_id=owner, material_permissions=allowed)

    def resolve_recheck_access(req: RecheckAccessRequest) -> AccessContext:
        return resolve_access(req.owner_id, req.request)

    app = api_app_module.create_app()
    monkeypatch.setattr(api_app_module, "_select_expert_routing", fail_route)
    monkeypatch.setattr(api_app_module, "invoke_tool_enveloped", fail_tool)
    app.state.claim_evidence_store = fx.store
    app.state.claim_access_context = resolve_access
    app.state.c3_recheck_registry = fx.registry
    app.state.c3_material_access_factory = (
        lambda _access, _src: fx.material_access
    )
    app.state.c3_answer_loader = lambda _src, _access: _ANSWER_TEXT
    app.state.c3_recheck_verifier = _fake_verifier
    app.state.c3_recheck_access_resolver = resolve_recheck_access
    return app, calls


async def _assert_http_recheck_happy_paths(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    source_id: str,
) -> None:
    payload = {
        "verification": {"request_kind": "recheck", "recheck_of": source_id}
    }
    resp = await client.post(
        "/v1/agents/brief_gene/runs",
        headers={**headers, "Idempotency-Key": "http-recheck-1"},
        json=payload,
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["record_kind"] == "recheck"
    assert body["parent_verification_id"] == source_id
    assert body["verification_id"] != source_id
    assert body["d32_applied"] is False

    delivery = body["claim_delivery"]
    if delivery["delivery_state"] == "reference":
        ref_id = delivery["claim_evidence_ref"]["id"]
    else:
        assert delivery["record_kind"] == "recheck"
        renew = await client.get(
            f"/v1/claim-evidence/records/{body['verification_id']}/view",
            headers=headers,
        )
        assert renew.status_code == 200
        ref_id = renew.json()["claim_evidence_ref"]["id"]
    read_resp = await client.get(
        f"/v1/claim-evidence/{ref_id}", headers=headers
    )
    assert read_resp.status_code == 200
    reloaded = json.loads(read_resp.content)
    assert reloaded["record_kind"] == "recheck"
    assert reloaded["parent_verification_id"] == source_id

    route_resp = await client.post(
        "/v1/query/route", headers=headers, json=payload
    )
    assert route_resp.status_code == 200
    assert route_resp.json()["record_kind"] == "recheck"

    chat_resp = await client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "phyto-brief-gene", "messages": [], **payload},
    )
    assert chat_resp.status_code == 200
    assert chat_resp.json()["record_kind"] == "recheck"


async def _assert_http_recheck_rejections(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    foreign_key: str,
    source_id: str,
) -> None:
    ver = {"request_kind": "recheck", "recheck_of": source_id}
    mixed_resp = await client.post(
        "/v1/agents/brief_gene/runs",
        headers=headers,
        json={"arguments": {"user_query": "AT1G01010"}, "verification": ver},
    )
    assert mixed_resp.status_code == 400
    assert mixed_resp.json()["error"]["code"] == "recheck_mixed_request"

    foreign_resp = await client.post(
        "/v1/agents/brief_gene/runs",
        headers={"Authorization": f"Bearer {foreign_key}"},
        json={"verification": ver},
    )
    assert foreign_resp.status_code in {403, 404}

    forged_resp = await client.post(
        "/v1/agents/knowledge/runs",
        headers=headers,
        json={"verification": ver},
    )
    assert forged_resp.status_code == 403
    assert forged_resp.json()["error"]["code"] == "recheck_agent_mismatch"


async def test_http_prerouting_recheck_no_fake_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """HTTP /v1 routes branch to recheck before routing, resolver, or LLM."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(
            owner_id="user-http-1", tenant_id=None, agent="brief_gene"
        ),
    )
    monkeypatch.setattr(
        api_app_module, "resolve_tasks_db_path", lambda: str(fx.db_path)
    )
    app, calls = _configure_http_app(fx, monkeypatch)
    keys_db = str(tmp_path / "keys.sqlite")
    monkeypatch.setenv("PHYTOMNI_API_KEYS_DB", keys_db)
    store = ApiKeyStore(keys_db)
    key = store.create(user_id="user-http-1").api_key
    headers = {"Authorization": f"Bearer {key}"}
    foreign_key = store.create(user_id="user-http-other").api_key

    async with open_asgi_client(
        monkeypatch, app, base_url="http://api.test"
    ) as client:
        await _assert_http_recheck_happy_paths(client, headers, fx.source_id)
        await _assert_http_recheck_rejections(
            client, headers, foreign_key, fx.source_id
        )

    req = VerificationRequest(request_kind="recheck", recheck_of=fx.source_id)
    with pytest.raises(ValidationError):
        ExpertQueryRequest(user_query="new question", verification=req)
    with pytest.raises(ValidationError):
        ChatCompletionRequest(
            model="phyto-knowledge",
            messages=[ChatMessage(role="user", content="hi")],
            verification=req,
        )
    assert calls == {"routing": 0, "generation": 0}


def _configure_v2_app(fx: RecheckFixture) -> FastAPI:
    app = FastAPI()
    register_error_handlers(app, lambda _name: error_response)
    app.state.c3_recheck_registry = fx.registry
    app.state.c3_material_access_factory = (
        lambda _access, _src: fx.material_access
    )
    app.state.c3_answer_loader = lambda _src, _access: _ANSWER_TEXT
    app.state.c3_recheck_verifier = _fake_verifier
    app.state.c3_recheck_access_resolver = lambda req: AccessContext(
        owner_id=req.owner_id, material_permissions=frozenset({_DOC_CON})
    )
    register_execution_v2_routes(
        app,
        ExecutionV2RouteDependencies(
            require_service=lambda: None,
            tasks_db_path=lambda: str(fx.db_path),
        ),
    )
    return app


async def test_execution_v2_prerouting_recheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Execution V2 admission and dispatch isolate recheck before routing."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(owner_id="owner-v2", tenant_id=None, agent="knowledge"),
    )
    app = _configure_v2_app(fx)
    recheck_args = {
        "verification": {
            "request_kind": "recheck",
            "recheck_of": fx.source_id,
        }
    }
    base_body = {
        "schema_version": 2,
        "owner_ref": "owner-v2",
        "fingerprint_version": 1,
        "fingerprint": "a" * 64,
        "agent_slug": "knowledge",
    }
    async with open_asgi_client(
        monkeypatch, app, base_url="http://v2.test"
    ) as client:
        bad = await client.post(
            "/v2/executions",
            json={
                **base_body,
                "execution_id": "exec-recheck-bad",
                "arguments": {**recheck_args, "user_query": "fake"},
            },
        )
        assert bad.status_code == 400
        assert bad.json()["error"]["code"] == "recheck_mixed_request"
        ok = await client.post(
            "/v2/executions",
            json={
                **base_body,
                "execution_id": "exec-recheck-ok",
                "arguments": recheck_args,
            },
        )
        assert ok.status_code == 202

    def fail_attr(name: str) -> Any:
        raise AssertionError(f"must not access {name} during recheck")

    invoker = build_execution_command_invoker(
        ExecutionDispatchServices(
            app=app,
            app_attr=fail_attr,
            current_user=lambda: "owner-v2",
            tasks_db_path=lambda: str(fx.db_path),
            routed_reservation_binder=fail_attr,
        )
    )
    dispatched = await invoker(
        "ExpertRouter",
        recheck_args,
        agent_slug=EXPERT_ROUTER_AGENT_SLUG,
        execution_id="exec-recheck-router",
    )
    assert dispatched["record_kind"] == "recheck"
    assert dispatched["parent_verification_id"] == fx.source_id

    called = {"count": 0}

    async def fail_call() -> Any:
        called["count"] += 1
        return {}

    with pytest.raises(RecheckPrerequisiteError) as exc_entry:
        await invoke_public_agent(
            db_path=str(fx.db_path),
            owner="owner-v2",
            execution_id="exec-entry-bad",
            agent_slug="knowledge",
            arguments={**recheck_args, "user_query": "fake"},
            transport="authenticated_http",
            call=fail_call,
        )
    assert exc_entry.value.reason_code == "recheck_mixed_request"
    assert called["count"] == 0


async def _assert_client_and_cli_recheck(
    source_id: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_http: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_http.append(
            {
                "path": request.url.path,
                "body": json.loads(request.content),
            }
        )
        return httpx.Response(
            200,
            json={
                "object": "claim_evidence.recheck",
                "verification_id": "rechk-cli-1",
                "record_kind": "recheck",
                "parent_verification_id": source_id,
                "status": "succeeded",
            },
        )

    monkeypatch.setattr(httpx.AsyncClient, "request", _REAL_ASYNC_REQUEST)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler)
    ) as http_raw:
        http_client = PhytomniHttpClient(
            "http://bot.test", "test-key", client=http_raw
        )
        out = await http_client.recheck(source_id, agent="brief_gene")
        assert out["record_kind"] == "recheck"
        assert seen_http[0]["path"] == "/v1/agents/brief_gene/runs"
        assert seen_http[0]["body"] == {
            "arguments": {},
            "verification": {
                "request_kind": "recheck",
                "recheck_of": source_id,
            },
        }
        with pytest.raises(ValueError):
            await http_client.submit(
                "brief_gene",
                {"user_query": "AT1G01010"},
                verification={
                    "request_kind": "recheck",
                    "recheck_of": source_id,
                },
            )

    seen_mcp: list[tuple[str, dict[str, Any]]] = []

    class FakeSession:
        """Minimal async MCP session double recording outgoing calls."""

        async def list_tools(self) -> Any:
            """Return an empty synthetic tool list."""
            return SimpleNamespace(tools=[])

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            **_kwargs: Any,
        ) -> Any:
            """Record call args and return synthetic recheck payload."""
            seen_mcp.append((name, arguments))
            return SimpleNamespace(
                isError=False,
                content=[
                    SimpleNamespace(
                        text=json.dumps(
                            {
                                "record_kind": "recheck",
                                "parent_verification_id": source_id,
                                "verification_id": "rechk-mcp-1",
                            }
                        )
                    )
                ],
            )

    mcp_client = PhytomniMcpClient()
    mcp_client.session = cast(Any, FakeSession())
    await mcp_client.recheck_claim_evidence("BriefGeneAgent", source_id)
    assert seen_mcp == [
        (
            "BriefGeneAgent",
            {
                "verification": {
                    "request_kind": "recheck",
                    "recheck_of": source_id,
                }
            },
        )
    ]
    with pytest.raises(ValueError):
        await mcp_client.call_tool(
            "BriefGeneAgent",
            {"user_query": "AT1G01010"},
            verification={"request_kind": "recheck", "recheck_of": source_id},
        )

    build_parser = getattr(cli_main, "_build_parser")
    build_req = getattr(cli_main, "_build_verification_request")
    sub_args = build_parser().parse_args(
        ["submit", "brief_gene", "--verification-recheck-of", source_id]
    )
    assert build_req(sub_args, {}) == {
        "request_kind": "recheck",
        "recheck_of": source_id,
    }
    with pytest.raises(ValueError):
        build_req(sub_args, {"user_query": "AT1G01010"})


async def test_mcp_and_client_cli_recheck_without_fake_query(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MCP, official HTTP/MCP clients, and CLI never send fake queries."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(owner_id="mcp-local", tenant_id=None, agent="brief_gene"),
    )
    monkeypatch.setenv("PHYTOMNI_TASKS_DB_PATH", str(fx.db_path))
    monkeypatch.setattr(
        "mcp_server_phytomni.mcp._claim_recheck.default_recheck_runtime",
        lambda: RecheckRuntime(
            registry=fx.registry,
            material_access_factory=lambda _a, _s: fx.material_access,
            answer_loader=lambda _s, _a: _ANSWER_TEXT,
            verifier=_fake_verifier,
            access_resolver=lambda req: AccessContext(
                owner_id=req.owner_id,
                material_permissions=frozenset({_DOC_CON}),
            ),
        ),
    )
    gen_calls = {"count": 0}

    async def fail_brief(*_args: Any, **_kwargs: Any) -> Any:
        gen_calls["count"] += 1
        raise AssertionError("brief_gene_function must not run for recheck")

    monkeypatch.setattr(mcp_handlers, "brief_gene_function", fail_brief)
    res = await mcp_app_mod.dispatch_tool(
        "BriefGeneAgent",
        {
            "verification": {
                "request_kind": "recheck",
                "recheck_of": fx.source_id,
            }
        },
    )
    payload = json.loads(res[0].text)
    assert payload["record_kind"] == "recheck"
    assert payload["parent_verification_id"] == fx.source_id
    assert payload["d32_applied"] is False
    assert gen_calls["count"] == 0

    with pytest.raises(McpError):
        await mcp_app_mod.dispatch_tool(
            "BriefGeneAgent",
            {
                "user_query": "AT1G01010",
                "verification": {
                    "request_kind": "recheck",
                    "recheck_of": fx.source_id,
                },
            },
        )
    await _assert_client_and_cli_recheck(fx.source_id, monkeypatch)


async def test_inmemory_registry_and_handler_edges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover InMemoryRecheckRegistry, conflicts, handlers, and errors."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(owner_id="mcp-local", tenant_id=None, agent="brief_gene"),
    )
    mem = InMemoryRecheckRegistry()
    manifest = SourceManifestState(
        corpus=fx.corpus,
        segment_digests=compute_segment_digests(fx.corpus, fx.material_access),
    )
    mem.register(
        RegisteredVerificationSource(
            source_id=fx.source_id,
            owner_id="mcp-local",
            tenant_id=None,
            agent="brief_gene",
            bundle=fx.bundle,
            manifest=manifest,
        )
    )
    acc = AccessContext(
        owner_id="mcp-local",
        material_permissions=frozenset({_DOC_CON}),
    )
    run1 = await recheck(
        fx.source_id,
        acc,
        source_registry=mem,
        material_access=fx.material_access,
        answer_text=_ANSWER_TEXT,
        idempotency_key="mem-key-1",
        verifier=_fake_verifier,
    )
    replay = await recheck(
        fx.source_id,
        acc,
        source_registry=mem,
        material_access=fx.material_access,
        answer_text=_ANSWER_TEXT,
        idempotency_key="mem-key-1",
        verifier=_fake_verifier,
    )
    assert replay.verification_id == run1.verification_id

    mem.register(
        RegisteredVerificationSource(
            source_id="ver-other-mem",
            owner_id="mcp-local",
            tenant_id=None,
            agent="brief_gene",
            bundle=fx.bundle,
            manifest=manifest,
        )
    )
    with pytest.raises(RecheckPrerequisiteError) as exc_conf:
        await recheck(
            "ver-other-mem",
            acc,
            source_registry=mem,
            material_access=fx.material_access,
            answer_text=_ANSWER_TEXT,
            idempotency_key="mem-key-1",
            verifier=_fake_verifier,
        )
    assert exc_conf.value.reason_code == "recheck_idempotency_conflict"

    monkeypatch.setattr(
        "mcp_server_phytomni.mcp._claim_recheck.default_recheck_runtime",
        lambda: RecheckRuntime(
            registry=fx.registry,
            material_access_factory=lambda _a, _s: fx.material_access,
            answer_loader=lambda _s, _a: _ANSWER_TEXT,
            verifier=_fake_verifier,
        ),
    )
    revoked_out = await mcp_handlers.handle_brief_gene_agent(
        BriefGeneAgent(
            user_query="",
            verification=VerificationRequest(
                request_kind="recheck", recheck_of=fx.source_id
            ),
        )
    )
    assert revoked_out["recheck_failed"] is True
    assert revoked_out["d32_applied"] is False
    assert revoked_out["reason_code"] == "recheck_access_revoked"
    mixed_out = await mcp_handlers.handle_brief_gene_agent(
        BriefGeneAgent(
            user_query="AT1G01010",
            verification=VerificationRequest(
                request_kind="recheck", recheck_of=fx.source_id
            ),
        )
    )
    assert mixed_out["recheck_failed"] is True
    assert mixed_out["reason_code"] == "recheck_mixed_request"


def _auth_header(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, user_id: str
) -> dict[str, str]:
    keys_db = str(tmp_path / "keys.sqlite")
    monkeypatch.setenv("PHYTOMNI_API_KEYS_DB", keys_db)
    token = ApiKeyStore(keys_db).create(user_id=user_id).api_key
    return {"Authorization": f"Bearer {token}"}


async def _assert_http_replay_and_revocation(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    ver_body: dict[str, Any],
    perms: dict[str, frozenset[str]],
) -> None:
    idem_headers = {**headers, "Idempotency-Key": "http-idem-9"}
    first = await client.post(
        "/v1/agents/brief_gene/runs", headers=idem_headers, json=ver_body
    )
    assert first.status_code == 200
    second = await client.post(
        "/v1/agents/brief_gene/runs", headers=idem_headers, json=ver_body
    )
    assert second.status_code == 200
    assert second.json()["verification_id"] == first.json()["verification_id"]
    assert second.json()["idempotent_replay"] is True
    assert second.json()["claim_delivery"]["delivery_state"] in {
        "inline",
        "reference",
    }
    perms["set"] = frozenset()
    revoked = await client.post(
        "/v1/agents/brief_gene/runs", headers=idem_headers, json=ver_body
    )
    assert revoked.status_code == 403
    assert revoked.json()["error"]["code"] == "recheck_access_revoked"


async def test_http_recheck_revoked_and_mixed_branches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover HTTP revoked access, idempotent replay, and unsupported agents."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(
            owner_id="user-http-2", tenant_id=None, agent="brief_gene"
        ),
    )
    monkeypatch.setattr(
        api_app_module, "resolve_tasks_db_path", lambda: str(fx.db_path)
    )
    headers = _auth_header(tmp_path, monkeypatch, "user-http-2")
    perms = {"set": frozenset({_DOC_CON})}
    app, _ = _configure_http_app(fx, monkeypatch, perms=perms)
    ver_body = {
        "verification": {
            "request_kind": "recheck",
            "recheck_of": fx.source_id,
        }
    }
    async with open_asgi_client(
        monkeypatch, app, base_url="http://api.test"
    ) as client:
        for path, body, status, code in (
            ("/v1/agents/data/runs", ver_body, 403, "recheck_agent_mismatch"),
            (
                "/v1/agents/brief_gene/runs",
                {"owner_subject": "other-user", **ver_body},
                404,
                None,
            ),
        ):
            bad_resp = await client.post(path, headers=headers, json=body)
            assert bad_resp.status_code == status
            if code is not None:
                assert bad_resp.json()["error"]["code"] == code
        await _assert_http_replay_and_revocation(
            client, headers, ver_body, perms
        )
        assert _record_counts(fx.db_path) == (1, 1)


async def test_cli_submit_recheck_without_arguments(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI submit --verification-recheck-of calls client.recheck directly."""
    monkeypatch.setenv("PHYTOMNI_API_URL", "http://bot.test")
    monkeypatch.setenv("PHYTOMNI_API_KEY", "test-key")
    monkeypatch.setattr(httpx.AsyncClient, "request", _REAL_ASYNC_REQUEST)
    seen: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "object": "claim_evidence.recheck",
                "verification_id": "rechk-cli-ok",
                "record_kind": "recheck",
                "parent_verification_id": _SOURCE_ID,
                "status": "succeeded",
            },
        )

    orig_init = PhytomniHttpClient.__init__

    def fake_init(
        self: PhytomniHttpClient, base_url: str, api_key: str, **kw: Any
    ) -> None:
        kw["client"] = httpx.AsyncClient(
            transport=httpx.MockTransport(handler)
        )
        orig_init(self, base_url, api_key, **kw)

    monkeypatch.setattr(PhytomniHttpClient, "__init__", fake_init)
    run_main = getattr(cli_main, "_main")
    rc = await run_main(
        ["submit", "brief_gene", "--verification-recheck-of", _SOURCE_ID]
    )
    assert rc == 0
    assert seen == [
        {
            "arguments": {},
            "verification": {
                "request_kind": "recheck",
                "recheck_of": _SOURCE_ID,
            },
        }
    ]
    out = json.loads(capsys.readouterr().out)
    assert out["record_kind"] == "recheck"
    assert out["parent_verification_id"] == _SOURCE_ID


async def test_http_recheck_hooks_mixed_and_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover mixed expert/chat/native HTTP rechecks and disallowed tools."""
    fx = _setup_fixture(
        tmp_path,
        FixtureSpec(
            owner_id="user-http-3", tenant_id=None, agent="brief_gene"
        ),
    )
    monkeypatch.setattr(
        api_app_module, "resolve_tasks_db_path", lambda: str(fx.db_path)
    )
    headers = _auth_header(tmp_path, monkeypatch, "user-http-3")
    app, calls = _configure_http_app(fx, monkeypatch)
    app.state.c3_recheck_access_resolver = None
    app.state.claim_access_context = None
    ver = {"request_kind": "recheck", "recheck_of": fx.source_id}
    async with open_asgi_client(
        monkeypatch, app, base_url="http://api.test"
    ) as client:
        for path, body, status, code in (
            (
                "/v1/query/route",
                {
                    "allowed_tools": ["DataAgent"],
                    "forced_tool": "DataAgent",
                    "verification": ver,
                },
                403,
                "recheck_agent_mismatch",
            ),
            (
                "/v1/chat/completions",
                {"model": "phyto-chat", "messages": [], "verification": ver},
                403,
                "recheck_agent_mismatch",
            ),
            (
                "/v1/agents/brief_gene/runs",
                {
                    "arguments": {
                        "verification": {
                            "request_kind": "recheck",
                            "recheck_of": "ver-other-999",
                        }
                    },
                    "verification": ver,
                },
                400,
                "recheck_mixed_request",
            ),
            (
                "/v1/agents/brief_gene/runs",
                {"verification": ver},
                403,
                "recheck_access_revoked",
            ),
        ):
            resp = await client.post(path, headers=headers, json=body)
            assert resp.status_code == status
            assert resp.json()["error"]["code"] == code
    assert calls == {"routing": 0, "generation": 0}
