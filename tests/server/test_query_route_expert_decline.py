# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unforced Expert decline falls back to ChatAgent when chat is allowed."""

from __future__ import annotations

from tests.server.test_query_route import (
    Any,
    RunRegistry,
    _conversation_envelope,
    _post_query_route,
    _router_completion,
    _wait_for_run_children,
    httpx,
    pytest,
    server,
)
from tests.support.chat_fakes import install_chat_handler
from tests.support.expert_router_fakes import patch_expert_router

import mcp_server_phytomni.api.app as api_app
from mcp_server_phytomni.agents.expert import router as expert_router
from mcp_server_phytomni.agents.expert.router import (
    ExpertRoutingOptions,
    clarification_message_for_decision,
    intent_decision_summary_key,
    select_expert_intent,
)
from mcp_server_phytomni.api import execution_dispatch
from mcp_server_phytomni.api.lifecycle_contract import empty_agent_result
from mcp_server_phytomni.contracts.conversation_context import (
    ContextStageMetadata,
)
from mcp_server_phytomni.runtime.execution_entrypoint_v2 import (
    bind_routed_reservation_identity,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import (
    ExecutionContextStageV2,
)
from mcp_server_phytomni.runtime.submit_recorder import records_submission

pytestmark = pytest.mark.server


async def test_route_strict_decline_dispatches_chat_when_allowed(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """An unforced decline becomes a ChatAgent dispatch when chat is allowed.

    The real router raises ``ExpertRoutingDeclinedError`` when the provider
    returns no tool call. That is plain chat, not a contract fault, so the
    route dispatches ChatAgent with the original query and records a run.
    """
    captured: dict[str, Any] = {}
    install_chat_handler(monkeypatch, captured, content="declined to chat")
    patch_expert_router(
        monkeypatch, expert_router, _router_completion(empty_choices=True)
    )

    query = "what is photosynthesis"
    response = await _post_query_route(
        api_client,
        issued_api_key,
        {"user_query": query, "allowed_tools": ["ChatAgent", "DataAgent"]},
    )

    assert captured["user_query"] == query
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["agent"] == "chat"
    assert body["object"] == "agent.run"
    record = RunRegistry(tasks_db_path).list_runs(owner="u1")[0]
    assert record.spec.agent == "chat"


async def test_route_strong_network_hint_preempts_router_chat_selection(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """A strong domain-owned TO hint wins even if the model selects Chat."""
    captured: dict[str, Any] = {}
    install_chat_handler(monkeypatch, {}, content="must not use chat")

    async def fake_network(args: Any) -> dict[str, Any]:
        captured["species_code"] = args.species_code
        captured["to_id"] = args.to_id
        return {
            "network_task": {
                "task_id": "expert-network-hint",
                "output_dir": "/obs/network",
            }
        }

    monkeypatch.setitem(
        server.TOOL_HANDLERS,
        server.PhytomniAgents.GENE_NETWORK_AGENT.value,
        records_submission("network")(fake_network),
    )
    patch_expert_router(
        monkeypatch,
        expert_router,
        _router_completion(
            (
                "ChatAgent",
                '{"user_query":"Please help me to analysis the hormone '
                'regulatory network in the traits of TO:0000011"}',
            )
        ),
    )

    response = await _post_query_route(
        api_client,
        issued_api_key,
        {
            "user_query": (
                "Please help me to analysis the hormone regulatory network "
                "in the traits of TO:0000011"
            ),
            "allowed_tools": ["ChatAgent", "GeneNetworkAgent"],
        },
    )

    assert response.status_code == 202
    assert response.json()["agent"] == "network"
    assert captured == {"species_code": "osa", "to_id": "TO:0000011"}
    record = RunRegistry(tasks_db_path).list_runs(owner="u1")[0]
    assert record.spec.agent == "network"


async def test_route_strict_decline_without_chat_returns_502(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """A decline stays a sanitized 502 when ChatAgent is not allowed."""
    captured: dict[str, Any] = {}
    install_chat_handler(monkeypatch, captured, content="declined to chat")
    patch_expert_router(
        monkeypatch, expert_router, _router_completion(empty_choices=True)
    )

    response = await _post_query_route(
        api_client,
        issued_api_key,
        {
            "allowed_tools": ["KnowledgeAgent", "DataAgent"],
            "user_query": "explain chlorophyll",
        },
    )

    assert response.status_code == 502
    assert response.json()["error"]["code"] == ("routing_contract_violation")
    assert response.json()["error"]["stage"] == "routing"
    assert response.json()["error"]["retryable"] is False
    assert not captured
    assert not RunRegistry(tasks_db_path).list_runs(owner="u1")


async def test_consultation_advice_restricted_allowlist_fallback_and_refusal(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """Advice falls back to KnowledgeAgent or declines when restricted."""
    counts = {"knowledge": 0, "design": 0}

    async def _knowledge_tool(arguments: Any) -> Any:
        counts["knowledge"] += 1
        result = empty_agent_result()
        result["formatted"]["answer"] = f"kb:{arguments.user_query}"
        return result

    async def _design_tool(_arguments: dict[str, Any]) -> Any:
        counts["design"] += 1
        return empty_agent_result()

    monkeypatch.setitem(
        server.TOOL_HANDLERS,
        server.PhytomniAgents.KNOWLEDGE_AGENT.value,
        _knowledge_tool,
    )
    monkeypatch.setitem(
        server.TOOL_HANDLERS,
        server.PhytomniAgents.DIGITAL_DESIGN_AGENT.value,
        _design_tool,
    )
    patch_expert_router(
        monkeypatch,
        expert_router,
        _router_completion(
            (
                "DigitalDesignAgent",
                '{"species_code":"osa","gene_id":"Os03g0100100"}',
            )
        ),
    )

    fallback = await _post_query_route(
        api_client,
        issued_api_key,
        {
            "user_query": "How should I design a promoter study?",
            "allowed_tools": ["KnowledgeAgent", "DigitalDesignAgent"],
        },
    )
    assert fallback.status_code == 200
    assert fallback.json()["agent"] == "knowledge"
    assert fallback.json()["status"] == "succeeded"
    assert fallback.json()["task_ids"] == []
    assert counts == {"knowledge": 1, "design": 0}

    refusal = await api_client.post(
        "/v1/query/route",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "X-Phyto-Execution-Id": "exec-restricted-refusal",
        },
        json={
            "user_query": "How should I design a promoter study?",
            "allowed_tools": ["DigitalDesignAgent"],
        },
    )
    assert refusal.status_code == 200
    refusal_body = refusal.json()
    assert refusal_body["agent"] == "design"
    assert refusal_body["status"] == "failed"
    assert refusal_body["task_ids"] == []
    assert "declined" in refusal_body["result"]["formatted"]["answer"].lower()
    page = SQLiteExecutionJournal(tasks_db_path).list_events(
        "exec-restricted-refusal", owner="u1"
    )
    assert page is not None
    assert any(
        event.type == "decision.note"
        and event.summary.key == "expert.intent.advice_restricted_refusal"
        for event in page.items
    )
    assert counts == {"knowledge": 1, "design": 0}
    runs = RunRegistry(tasks_db_path).list_runs(owner="u1")
    assert len(runs) == 2
    assert {run.spec.agent: run.status for run in runs} == {
        "knowledge": "succeeded",
        "design": "failed",
    }
    assert all(run.task_ids == () for run in runs)


async def test_detached_execution_dispatch_respects_intent_routing(
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
) -> None:
    """Detached ExpertRouter commands settle clarify and refusal in V2."""
    design_calls = 0

    async def _design(_args: Any) -> dict[str, Any]:
        nonlocal design_calls
        design_calls += 1
        return empty_agent_result()

    monkeypatch.setitem(
        server.TOOL_HANDLERS,
        server.PhytomniAgents.DIGITAL_DESIGN_AGENT.value,
        _design,
    )
    patch_expert_router(
        monkeypatch,
        expert_router,
        _router_completion(
            ("DigitalDesignAgent", '{"user_query":"Run design please"}')
        ),
    )
    services = execution_dispatch.ExecutionDispatchServices(
        app=api_app.create_app(),
        app_attr=lambda name: getattr(api_app, name),
        current_user=lambda: "u1",
        tasks_db_path=lambda: tasks_db_path,
        routed_reservation_binder=bind_routed_reservation_identity,
    )
    invoker = execution_dispatch.build_execution_command_invoker(services)
    body, code = await invoker(
        "ExpertRouter",
        {
            "__query": "Run design please",
            "__allowed_tools": ["ChatAgent", "DigitalDesignAgent"],
            "__attachment_owner": "u1",
        },
        execution_id="exec-detached-clarify",
    )
    assert (code, body["status"], body["task_ids"], design_calls) == (
        200,
        "succeeded",
        [],
        0,
    )
    page = SQLiteExecutionJournal(tasks_db_path).list_events(
        "exec-detached-clarify", owner="u1"
    )
    assert page is not None
    assert any(
        ev.type == "decision.note"
        and ev.summary.key == "expert.intent.clarify"
        for ev in page.items
    )


_D_ARGS = '{"species_code":"osa","gene_id":"Os03g0100100"}'
_CD = ["ChatAgent", "DigitalDesignAgent"]
_KD = ["KnowledgeAgent", "DigitalDesignAgent"]
_Q_ADV = "How can I design an experiment to fine-tune gene expression?"
_Q_PLN = "How should I plan a promoter editing study?"
_Q_EXE = "Design 5 prime editing gRNAs for OsNAC2 in rice"
INTENT_DISPATCH_CASES: list[dict[str, Any]] = [
    {
        "cid": "advice",
        "query": _Q_ADV,
        "allowed": _CD,
        "args": _D_ARGS,
        "slug": "chat",
        "v2_agent": "ChatAgent",
        "status": "succeeded",
        "reason": "INTENT_ADVICE",
        "note": "expert.intent.advice",
        "calls": 0,
    },
    {
        "cid": "clarify",
        "query": "Run promoter design for me",
        "allowed": _CD,
        "args": '{"user_query":"Run promoter design for me"}',
        "slug": "chat",
        "v2_agent": "ChatAgent",
        "status": "succeeded",
        "reason": "INTENT_CLARIFY",
        "note": "expert.intent.clarify",
        "calls": 0,
    },
    {
        "cid": "advice_restricted_fallback",
        "query": _Q_PLN,
        "allowed": _KD,
        "args": _D_ARGS,
        "slug": "knowledge",
        "v2_agent": "KnowledgeAgent",
        "status": "succeeded",
        "reason": "INTENT_ADVICE",
        "note": "expert.intent.advice_fallback",
        "calls": 0,
    },
    {
        "cid": "advice_restricted_refusal",
        "query": _Q_PLN,
        "allowed": ["DigitalDesignAgent"],
        "args": _D_ARGS,
        "slug": "design",
        "v2_agent": "DigitalDesignAgent",
        "status": "failed",
        "reason": "INTENT_ADVICE_RESTRICTED",
        "note": "expert.intent.advice_restricted_refusal",
        "calls": 0,
    },
    {
        "cid": "execute",
        "query": _Q_EXE,
        "allowed": _CD,
        "args": _D_ARGS,
        "slug": "design",
        "v2_agent": "DigitalDesignAgent",
        "status": "running",
        "reason": "INTENT_EXECUTE",
        "note": "expert.intent.execute",
        "calls": 1,
    },
]


def _install_intent_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Stub Chat, Knowledge, and DigitalDesign handlers and count calls."""
    counts = {"chat": 0, "knowledge": 0, "design": 0}

    async def _sync(key: str, args: Any) -> dict[str, Any]:
        counts[key] += 1
        res = empty_agent_result()
        res["formatted"]["answer"] = f"{key}:{args.user_query}"
        return res

    async def _design(_args: Any) -> dict[str, Any]:
        counts["design"] += 1
        tid = f"expert-launch-design-{counts['design']}"
        return {"design_task_result": [{"task_id": tid, "output_dir": "/obs"}]}

    handlers = server.TOOL_HANDLERS
    monkeypatch.setitem(
        handlers,
        server.PhytomniAgents.CHAT_AGENT.value,
        lambda a: _sync("chat", a),
    )
    monkeypatch.setitem(
        handlers,
        server.PhytomniAgents.KNOWLEDGE_AGENT.value,
        lambda a: _sync("knowledge", a),
    )
    monkeypatch.setitem(
        handlers,
        server.PhytomniAgents.DIGITAL_DESIGN_AGENT.value,
        records_submission("design")(_design),
    )
    return counts


def _journal_note_keys(db_path: Any, execution_id: str) -> list[str]:
    """Return decision.note summary keys recorded for an execution."""
    page = SQLiteExecutionJournal(str(db_path)).list_events(
        execution_id, owner="u1"
    )
    assert page is not None
    return [ev.summary.key for ev in page.items if ev.type == "decision.note"]


def _verify_v2_stage(
    v2_body: dict[str, Any], reason: str, v2_agent: str
) -> None:
    """Validate ContextStageMetadata and ExecutionContextStageV2."""
    raw = v2_body["conversation_context"]
    ExecutionContextStageV2.model_validate(
        {
            "schema_version": 1,
            "turn_id": "1",
            **{k: v for k, v in raw.items() if k != "context_degraded"},
        }
    )
    stage = ContextStageMetadata.from_public(raw)
    assert (stage.route_reason_code, stage.selected_agent_id) == (
        reason,
        v2_agent,
    )


async def _post_and_check_intent(
    api_client: httpx.AsyncClient,
    headers: dict[str, str],
    tasks_db_path: Any,
    case: dict[str, Any],
    *,
    v2_env: dict[str, Any] | None = None,
) -> None:
    """Post one V0 or V2 intent route request and check run/journal state."""
    prefix = "v2" if v2_env is not None else "v0"
    exec_id = f"{prefix}-{case['cid']}"
    payload: dict[str, Any] = {
        "user_query": case["query"],
        "allowed_tools": case["allowed"],
    }
    if v2_env is not None:
        payload["conversation"] = v2_env
    res = await api_client.post(
        "/v1/query/route",
        headers={**headers, "X-Phyto-Execution-Id": exec_id},
        json=payload,
    )
    body = res.json()
    http_code = 202 if case["status"] == "running" else 200
    assert (res.status_code, body["agent"], body["status"]) == (
        http_code,
        case["slug"],
        case["status"],
    )
    if case["calls"] == 0:
        assert body["task_ids"] == []
    else:
        suffix = 2 if v2_env is not None else 1
        await _wait_for_run_children(
            tasks_db_path, body["run_id"], {f"expert-launch-design-{suffix}"}
        )
    if v2_env is not None:
        _verify_v2_stage(body, case["reason"], case["v2_agent"])
    assert case["note"] in _journal_note_keys(tasks_db_path, exec_id)


async def run_v0_v2_intent_case(
    api_client: httpx.AsyncClient,
    headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: Any,
    case: dict[str, Any],
) -> None:
    """Verify one intent contract case across V0 and V2 /v1/query/route."""
    counts = _install_intent_stubs(monkeypatch)
    patch_expert_router(
        monkeypatch,
        expert_router,
        _router_completion(("DigitalDesignAgent", case["args"])),
    )
    await _post_and_check_intent(api_client, headers, tasks_db_path, case)
    assert counts["design"] == case["calls"]
    env = _conversation_envelope(allowed_agent_ids=case["allowed"])
    env["current_message"]["content"] = env["history_delta"][0]["content"] = (
        case["query"]
    )
    await _post_and_check_intent(
        api_client, headers, tasks_db_path, case, v2_env=env
    )
    assert counts["design"] == case["calls"] * 2


@pytest.mark.parametrize(
    ("tool_name", "raw_args", "expected_missing"),
    [
        ("DigitalDesignAgent", "{}", ("species_code", "gene_id")),
        ("DeepGenomeAgent", '{"species_code": "osa"}', ("gene_id",)),
        ("GeneNetworkAgent", "{}", ("species_code", "to_id")),
        ("AnalystAgent", '{"goal_description": ""}', ("goal_description",)),
        ("InSilicoResearchAgent", '{"user_query": ""}', ("user_query",)),
    ],
)
async def test_incomplete_execute_classifies_as_clarify(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    raw_args: str,
    expected_missing: tuple[str, ...],
) -> None:
    """Missing required parameters return INTENT_CLARIFY without running."""
    patch_expert_router(
        monkeypatch, expert_router, _router_completion((tool_name, raw_args))
    )
    dec = await select_expert_intent(
        user_query=f"Please run {tool_name}",
        options=ExpertRoutingOptions(("ChatAgent", tool_name), None, "en-US"),
    )
    assert (
        dec.intent,
        dec.reason_code,
        dec.missing_inputs,
        dec.selected_tool,
    ) == (
        "clarify",
        "INTENT_CLARIFY",
        expected_missing,
        "ChatAgent",
    )
    assert (
        not dec.restricted_refusal
        and intent_decision_summary_key(dec) == "expert.intent.clarify"
    )
    assert expected_missing[0] in clarification_message_for_decision(
        dec, locale="zh-CN"
    )


async def test_complete_execute_and_forced_intent_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Complete execution parameters produce INTENT_EXECUTE."""
    patch_expert_router(
        monkeypatch,
        expert_router,
        _router_completion(("DigitalDesignAgent", _D_ARGS)),
    )
    dec = await select_expert_intent(
        user_query="Please execute promoter design for Os03g0100100 in osa",
        options=ExpertRoutingOptions(
            ("ChatAgent", "DigitalDesignAgent"), None, "en-US"
        ),
    )
    assert (dec.intent, dec.reason_code, dec.selected_tool, dec.arguments) == (
        "execute",
        "INTENT_EXECUTE",
        "DigitalDesignAgent",
        {"species_code": "osa", "gene_id": "Os03g0100100"},
    )
    assert intent_decision_summary_key(dec) == "expert.intent.execute"
    forced = await select_expert_intent(
        user_query="How to design an experiment?",
        options=ExpertRoutingOptions(
            ("ChatAgent", "DigitalDesignAgent"), "DigitalDesignAgent", "en-US"
        ),
    )
    assert (forced.intent, forced.selected_tool) == (
        "execute",
        "DigitalDesignAgent",
    )


@pytest.mark.parametrize(
    "case",
    [
        ("请帮我做基因网络分析", ("species_code", "to_id")),
        ("帮我跑一个分析", ("goal_description",)),
        ("Please run an analysis", ("goal_description",)),
    ],
)
async def test_declined_incomplete_execution_classifies_as_clarify(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
    tasks_db_path: str,
    case: tuple[str, tuple[str, ...]],
) -> None:
    """Declined incomplete execution queries return INTENT_CLARIFY in V0/V2."""
    query, expected_missing = case
    patch_expert_router(
        monkeypatch, expert_router, _router_completion(empty_choices=True)
    )
    dec = await select_expert_intent(
        user_query=query,
        options=ExpertRoutingOptions(
            ("ChatAgent", "GeneNetworkAgent", "AnalystAgent"),
            None,
            "zh-CN",
        ),
    )
    assert (dec.intent, dec.reason_code, dec.missing_inputs) == (
        "clarify",
        "INTENT_CLARIFY",
        expected_missing,
    )

    exec_id = f"turn-declined-clarify-{abs(hash(query)) % 100000}"
    res = await api_client.post(
        "/v1/query/route",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "X-Phyto-Execution-Id": exec_id,
        },
        json={
            "user_query": query,
            "allowed_tools": [
                "ChatAgent",
                "GeneNetworkAgent",
                "AnalystAgent",
            ],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "succeeded"
    assert body["task_ids"] == []
    assert "expert.intent.clarify" in _journal_note_keys(
        tasks_db_path, exec_id
    )

    env = _conversation_envelope(
        allowed_agent_ids=["ChatAgent", "GeneNetworkAgent", "AnalystAgent"]
    )
    env["current_message"]["content"] = env["history_delta"][0]["content"] = (
        query
    )
    v2_res = await _post_query_route(
        api_client,
        issued_api_key,
        {
            "user_query": query,
            "allowed_tools": [
                "ChatAgent",
                "GeneNetworkAgent",
                "AnalystAgent",
            ],
            "conversation": env,
        },
    )
    assert v2_res.status_code == 200
    v2_body = v2_res.json()
    assert (
        v2_body["conversation_context"]["route_reason_code"]
        == "INTENT_CLARIFY"
    )
    assert v2_body["task_ids"] == []
