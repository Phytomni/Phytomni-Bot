# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for ``KnowledgeAgent`` chat-subgraph invocations.

The ``generate`` and ``follow_up`` chat calls route through prep +
post pairs surrounding a single shared chat node registered via
``mount_chat_node`` from the ``agents/shared/chat_subgraph`` factory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from mcp_server_phytomni.agents.knowledge.agent import KnowledgeAgent
from mcp_server_phytomni.agents.knowledge.state import (
    KnowledgeInput,
    KnowledgeState,
)
from mcp_server_phytomni.agents.shared import rice_gene_ids
from mcp_server_phytomni.agents.shared.profiles import evaluation_profile_scope
from mcp_server_phytomni.config.defaults import KnowledgeConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.graphs import SubgraphRegistry, SubgraphSpec
from mcp_server_phytomni.mcp.app import _terminal_graph_events
from mcp_server_phytomni.mcp.result_formatting import (
    build_tool_result_envelope,
)
from mcp_server_phytomni.runtime.agent_registry import (
    agent_fingerprint_values,
    agent_workflow_signature,
    clear_agent_registry,
    get_cached_agent,
)
from mcp_server_phytomni.runtime.execution_public_projection_v2 import (
    public_result_with_private,
)
from tests.support.contract_fixtures import load_contract_json
from tests.support.subgraph_fakes import (
    KNOWLEDGE_CHAT_MOUNT_TOPOLOGY,
    assert_chat_mount_topology,
)

from ._subgraph_branch_fakes import install_chat_subgraph_mocks

pytestmark = pytest.mark.agent

_KNOWLEDGE_MODULE = "mcp_server_phytomni.agents.knowledge.agent"

_CHAT_COMPLETION_RESPONSE = {
    "choices": [{"message": {"content": "synthesised answer"}}],
    "usage": {"total_tokens": 42},
}


def _build_agent() -> KnowledgeAgent:
    """Construct a ``KnowledgeAgent`` for the chat-subgraph path.

    Mirrors the ``build_branch_agent`` shape used by the
    analyst-subgraph tests; the chat subgraph is always mounted.
    """
    return KnowledgeAgent(
        knowledge_config=KnowledgeConfig(),
        sensitive_config=SensitiveConfig.load(),
    )


def _minimal_generate_state() -> KnowledgeState:
    """Return the minimal state ``generate_node`` reads.

    ``generate_node`` reads ``user_query`` / ``retrieve_context`` /
    ``upload_context`` (defaults to ``""`` when absent) and the
    ``retrieved_docs`` list it embeds into ``doc_list_payload``. No
    other keys are read at this node, so the dict stays minimal.
    """
    return cast(
        KnowledgeState,
        {
            "user_query": "What is photosynthesis?",
            "retrieve_context": "doc1 ... doc2 ...",
            "upload_context": "",
            "retrieved_docs": [{"title": "Plant Biology.pdf"}],
        },
    )


_FOLLOW_UP_CHAT_RESPONSE = {
    "choices": [
        {"message": {"content": '["next question one", "next question two"]'}}
    ],
}


def _minimal_follow_up_state() -> KnowledgeState:
    """Return the minimal state ``follow_up_node`` reads.

    ``follow_up_node`` reads ``user_query`` and ``main_response``; the
    latter must expose ``choices[0].message.content`` so
    ``message_content`` can extract the prior assistant turn and so
    the downstream ``update({"follow_up_questions": ...})`` patch
    finds a writable message dict.
    """
    return cast(
        KnowledgeState,
        {
            "user_query": "What is photosynthesis?",
            "main_response": {
                "choices": [{"message": {"content": "primary answer body"}}]
            },
        },
    )


def test_compiled_graph_preserves_chat_mount_topology() -> None:
    """Pin Knowledge's schema, routes, xray, and checkpointer contract."""
    agent = _build_agent()
    assert_chat_mount_topology(
        agent.app,
        agent.checkpointer,
        KNOWLEDGE_CHAT_MOUNT_TOPOLOGY,
    )

    assert (
        agent.route_start(
            cast(KnowledgeState, {"obs_file_list": ["obs://file"]})
        )
        == "process_files_node"
    )
    assert agent.route_start(cast(KnowledgeState, {"obs_file_list": []})) == (
        "retrieve_node"
    )
    assert (
        agent.route_after_retrieve(cast(KnowledgeState, {"is_generate": True}))
        == "generate_node"
    )
    assert (
        agent.route_after_retrieve(
            cast(KnowledgeState, {"is_generate": False})
        )
        == "__end__"
    )
    assert (
        agent.route_after_generate(
            cast(KnowledgeState, {"is_follow_up": True})
        )
        == "follow_up_node"
    )
    assert (
        agent.route_after_generate(
            cast(KnowledgeState, {"is_follow_up": False})
        )
        == "__end__"
    )


async def test_generate_prep_node_builds_chat_payload_and_pending_post() -> (
    None
):
    """Prep node stages ``chat_payload`` plus the post-node sentinel.

    The prep node owns the prompt-stitching half of the legacy
    ``generate_node`` and emits exactly two state-delta keys: the
    ``ChatInput`` payload destined for the shared chat node, and the
    ``pending_post`` sentinel the after-chat router reads to branch
    back to ``generate_post_node``. No chat call happens here.
    """
    agent = _build_agent()
    result = await agent.generate_prep_node(_minimal_generate_state())

    assert result["pending_post"] == "generate_post_node"
    chat_payload = result["chat_payload"]
    assert "doc1" in chat_payload["user_query"]
    assert "What is photosynthesis?" in chat_payload["user_query"]
    assert isinstance(chat_payload["chat_kwargs"], dict)
    assert len(chat_payload["chat_kwargs"]) == 19
    assert chat_payload["chat_kwargs"]["with_follow_up"] is False
    assert chat_payload["chat_kwargs"]["relay_timeout_profile"] == (
        "phyto-knowledge"
    )
    assert "obs_file_list" not in chat_payload


async def test_generate_post_node_merges_doc_list_into_chat_response() -> None:
    """Post node merges retrieved docs into the chat-subgraph response.

    The post node mirrors the doc-list-merge half of the legacy
    ``generate_node`` but reads the chat response from
    ``state['chat_response']`` (written by the shared chat node)
    instead of awaiting a fresh ``phyto_chat`` call. Both
    ``main_response`` and ``final_response`` are populated so a
    follow-up node can read ``main_response`` and a terminal seam
    can read ``final_response``.
    """
    agent = _build_agent()
    state = cast(
        KnowledgeState,
        {
            "retrieved_docs": [{"title": "Plant Biology.pdf"}],
            "chat_response": dict(_CHAT_COMPLETION_RESPONSE),
        },
    )
    result = await agent.generate_post_node(state)

    assert result["main_response"] is result["final_response"]
    message = result["main_response"]["choices"][0]["message"]
    assert message["content"] == "synthesised answer"
    assert message["doc_list"] == [{"title": "Plant Biology.pdf"}]
    assert message["total"] == 1


async def test_follow_up_prep_node_builds_chat_payload_and_pending_post() -> (
    None
):
    """Prep node stages the follow-up payload + post-node sentinel.

    The prep node owns the follow-up prompt assembly and emits the
    ``ChatInput`` plus a ``pending_post`` of ``follow_up_post_node``
    so the after-chat router returns to the follow-up parser instead
    of the generate post node.
    """
    agent = _build_agent()
    result = await agent.follow_up_prep_node(_minimal_follow_up_state())

    assert result["pending_post"] == "follow_up_post_node"
    chat_payload = result["chat_payload"]
    assert "What is photosynthesis?" in chat_payload["user_query"]
    assert "primary answer body" in chat_payload["user_query"]
    assert isinstance(chat_payload["chat_kwargs"], dict)
    assert len(chat_payload["chat_kwargs"]) == 19
    assert chat_payload["chat_kwargs"]["with_follow_up"] is False
    assert chat_payload["chat_kwargs"]["relay_timeout_profile"] == (
        "phyto-knowledge"
    )
    assert "obs_file_list" not in chat_payload


async def test_follow_up_post_node_parses_and_merges_follow_up_questions() -> (
    None
):
    """Post node parses and merges the follow-up questions list.

    The post node mirrors the parse + mutate half of the legacy
    ``follow_up_node`` and reads ``state['chat_response']`` instead
    of awaiting a fresh chat call. The parsed list lands on both the
    top-level ``follow_up_questions`` delta and the in-place mutated
    primary-message dict so downstream readers see a consistent view.
    """
    agent = _build_agent()
    primary_response = {
        "choices": [{"message": {"content": "primary answer body"}}]
    }
    state = cast(
        KnowledgeState,
        {
            "main_response": primary_response,
            "chat_response": dict(_FOLLOW_UP_CHAT_RESPONSE),
        },
    )
    result = await agent.follow_up_post_node(state)

    assert result["follow_up_questions"] == [
        "next question one",
        "next question two",
    ]
    message = result["final_response"]["choices"][0]["message"]
    assert message["follow_up_questions"] == [
        "next question one",
        "next question two",
    ]


async def test_compiled_graph_flag_on_routes_through_shared_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compiled graph awaits the shared chat subgraph twice.

    End-to-end exercise of the prep + chat + post split: the
    compiled graph routes both the generate and follow-up chat calls
    through the single registered ``chat`` node so the patched shared
    ``CHAT_APP.ainvoke`` mock is awaited twice — once with the
    generate payload, once with the follow-up payload — while the
    legacy ``phyto_chat`` binding stays untouched. Confirms both the
    ``pending_post`` after-chat router and the back-edge from
    ``follow_up_prep_node`` to ``chat`` fire correctly.
    """
    legacy_mock, fake_chat_app = install_chat_subgraph_mocks(
        monkeypatch,
        module_path=_KNOWLEDGE_MODULE,
        legacy_response=None,
        subgraph_response=_CHAT_COMPLETION_RESPONSE,
    )

    async def fake_retrieve_node(
        _self: KnowledgeAgent, _state: KnowledgeState
    ) -> dict:
        """Stub ``retrieve_node`` so the test never hits the live backend.

        Returns the same fixed doc-list + retrieve-context fixture
        the unit tests above use so the prep node's prompt stitching
        observes a deterministic ``retrieve_context``.
        """
        return {
            "retrieved_docs": [{"title": "Plant Biology.pdf"}],
            "retrieval_outcome": "complete",
            "retrieve_context": "doc1 ... doc2 ...",
        }

    # Patch the class method BEFORE constructing the agent so the
    # original ``_build_graph`` call captures the stub instead of
    # the real backend-hitting bound method.
    monkeypatch.setattr(KnowledgeAgent, "retrieve_node", fake_retrieve_node)
    agent = _build_agent()
    initial_input = cast(
        KnowledgeInput,
        {
            "user_query": "What is photosynthesis?",
            "is_generate": True,
            "is_follow_up": True,
        },
    )
    final_state = await agent.app.ainvoke(
        initial_input,
        config={"configurable": {"thread_id": "test-thread"}},
    )

    legacy_mock.assert_not_awaited()
    assert fake_chat_app.ainvoke.await_count == 2
    payloads = [call.args[0] for call in fake_chat_app.ainvoke.await_args_list]
    assert payloads[0]["chat_kwargs"]["with_follow_up"] is False
    assert payloads[1]["chat_kwargs"]["with_follow_up"] is False
    assert "doc1" in payloads[0]["user_query"]
    # Second call is the follow-up prompt; it carries the primary
    # answer text the post node merged into ``main_response``.
    assert "What is photosynthesis?" in payloads[1]["user_query"]
    assert "synthesised answer" in payloads[1]["user_query"]
    message = final_state["final_response"]["choices"][0]["message"]
    assert message["doc_list"] == [{"title": "Plant Biology.pdf"}]


def test_compiled_graph_flag_on_xray_expands_chat_subgraph() -> None:
    """Flag-on graph exposes the shared chat subgraph to ``xray``.

    Structural check: ``StateGraph.get_graph(xray=True)`` walks the
    compiled graph and inlines any node whose body closes over a
    ``CompiledStateGraph``. Mounting chat via
    ``make_chat_node_wrapper(...)`` keeps the compiled subgraph at
    the wrapper's module-level globals, so ``find_subgraph_pregel``
    discovers it and the xray render carries node keys prefixed with
    ``chat:`` (the parent node name plus the subgraph node names).
    A flat ``chat`` key with no child prefix would mean the wrapper
    hid the subgraph behind another closure and the render reverted
    to an opaque box.
    """
    agent = _build_agent()
    node_keys = agent.app.get_graph(xray=True).nodes.keys()
    assert any(key.startswith("chat:") for key in node_keys), sorted(node_keys)


async def _assert_dual_id_surface_parity(
    docs: list[dict[str, Any]],
    final_response: dict[str, Any],
) -> None:
    """Assert blocking, V2 projection, and streaming emit identical results."""
    blocking = build_tool_result_envelope("KnowledgeAgent", final_response)
    v2_proj = public_result_with_private(
        {"formatted": vars(blocking.formatted)},
        agent_slug="knowledge",
    )
    events = [
        event
        async for event in _terminal_graph_events(
            "KnowledgeAgent",
            {"retrieved_docs": docs, "final_response": final_response},
        )
    ]
    stream_answer = "".join(
        event.data["delta"]
        for event in events
        if event.type == "TextMessageContent"
    )
    stream_refs = next(
        event.data["value"]["doc_list"]
        for event in events
        if event.type == "Custom" and event.data["name"] == "phyto.references"
    )
    assert blocking.formatted.answer == stream_answer
    assert v2_proj.answer == blocking.formatted.answer
    assert stream_answer.count("| RAP-DB ID |") == 1
    assert "<sup>1</sup>" in stream_answer
    assert "<sup>2</sup>" in stream_answer
    expected_ids = ["doc-rice-syn-1", "doc-rice-syn-2"]
    assert [
        r["file_id"] for r in blocking.formatted.references
    ] == expected_ids
    assert [r["file_id"] for r in stream_refs] == expected_ids
    assert [r["title"] for r in v2_proj.references] == [
        r["title"] for r in blocking.formatted.references
    ]


async def test_cited_gene_list_keeps_refs_and_ids(
    citation_db_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rice gene list maps only answer entities and matches all surfaces."""
    del citation_db_path
    contract = load_contract_json("rice-gene-ids", "knowledge_cited_list.json")
    queries: list[str] = []

    async def fake_bi_query(sql: str, *, retry: Any) -> dict[str, Any]:
        del retry
        queries.append(sql)
        return {
            "message": "ok",
            "data": [
                {
                    "gene_id": "Os01g0100100",
                    "msu_gene_id": "LOC_Os01g01010",
                    "mapping_version": contract["mapping_version"],
                },
                {
                    "gene_id": "Os02g0100200",
                    "msu_gene_id": "LOC_Os02g01020",
                    "mapping_version": contract["mapping_version"],
                },
            ],
        }

    monkeypatch.setattr(rice_gene_ids, "bi_query", fake_bi_query)
    agent = _build_agent()
    docs = [
        {
            "file_id": "doc-rice-syn-1",
            "title": (
                "Synthetic cell division study mentioning "
                "OsREFONLY99 in title"
            ),
        },
        {
            "file_id": "doc-rice-syn-2",
            "title": "Synthetic internode growth study",
        },
        {
            "file_id": "doc-rice-uncited",
            "title": "Uncited study mentioning Os09g0999900",
        },
    ]
    raw_answer = (
        "Two synthetic rice genes participate in shoot elongation: "
        "OsSYN1 (Os01g0100100) regulates cell division [1], and "
        "OsSYN2 (Os02g0100200) modulates internode growth [2]."
    )
    post_result = await agent.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": docs,
                "chat_response": {
                    "choices": [{"message": {"content": raw_answer}}]
                },
            },
        )
    )
    assert len(queries) == 1
    assert "Os09g0999900" not in queries[0]
    main_content = post_result["main_response"]["choices"][0]["message"][
        "content"
    ]
    assert main_content.count("| RAP-DB ID |") == 1
    assert "| OsSYN1 | Os01g0100100 | LOC_Os01g01010 | matched |" in (
        main_content
    )
    assert "| OsSYN2 | Os02g0100200 | LOC_Os02g01020 | matched |" in (
        main_content
    )
    for excluded in contract["citation_only_excluded_ids"]:
        assert excluded not in main_content

    prep_result = await agent.follow_up_prep_node(
        cast(
            KnowledgeState,
            {
                "user_query": "List rice elongation genes.",
                "main_response": post_result["main_response"],
            },
        )
    )
    assert "| RAP-DB ID |" in prep_result["chat_payload"]["user_query"]
    follow_result = await agent.follow_up_post_node(
        cast(
            KnowledgeState,
            {
                "main_response": post_result["main_response"],
                "chat_response": dict(_FOLLOW_UP_CHAT_RESPONSE),
            },
        )
    )
    final_response = follow_result["final_response"]
    assert final_response["choices"][0]["message"]["content"] == main_content
    await _assert_dual_id_surface_parity(docs, final_response)


async def test_existing_dual_id_table_is_reused_without_duplication(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An existing dual-ID table covering answer genes skips extra tables."""

    async def fail_if_called(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        raise AssertionError("bi_query must not run when table already exists")

    monkeypatch.setattr(rice_gene_ids, "bi_query", fail_if_called)
    contract = load_contract_json("rice-gene-ids", "knowledge_cited_list.json")
    agent = _build_agent()
    existing_answer = (
        "Os01g0100100 and Os02g0100200 are documented [1][2].\n\n"
        "| Symbol | RAP-DB ID | RGAP/MSU ID | Mapping Status |\n"
        "| --- | --- | --- | --- |\n"
        "| OsSYN1 | Os01g0100100 | LOC_Os01g01010 | matched |\n"
        "| OsSYN2 | Os02g0100200 | LOC_Os02g01020 | matched |\n"
    )
    result = await agent.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": [],
                "chat_response": {
                    "choices": [{"message": {"content": existing_answer}}]
                },
            },
        )
    )
    content = result["main_response"]["choices"][0]["message"]["content"]
    assert content == existing_answer
    assert content.count("| RAP-DB ID |") == 1
    assert contract["mapping_version"]


async def test_partial_existing_dual_id_table_appends_only_missing_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A partial dual-ID table receives only the missing gene rows."""
    seen_sql: list[str] = []

    async def fake_bi_query(sql: str, *, retry: Any) -> dict[str, Any]:
        del retry
        seen_sql.append(sql)
        return {
            "message": "ok",
            "data": [
                {
                    "gene_id": "Os02g0100200",
                    "msu_gene_id": "LOC_Os02g01020",
                    "mapping_version": "rice-id-map-2026.01",
                }
            ],
        }

    monkeypatch.setattr(rice_gene_ids, "bi_query", fake_bi_query)
    agent = _build_agent()
    partial_answer = (
        "Genes Os01g0100100 and Os02g0100200 (OsSYN2) act in growth [1].\n\n"
        "| Symbol | RAP-DB ID | RGAP/MSU ID | Mapping Status |\n"
        "| --- | --- | --- | --- |\n"
        "| OsSYN1 | Os01g0100100 | LOC_Os01g01010 | matched |\n"
    )
    result = await agent.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": [],
                "chat_response": {
                    "choices": [{"message": {"content": partial_answer}}]
                },
            },
        )
    )
    content = result["main_response"]["choices"][0]["message"]["content"]
    assert len(seen_sql) == 1
    assert "Os01g0100100" not in seen_sql[0]
    assert "Os02g0100200" in seen_sql[0]
    assert content.count("| RAP-DB ID |") == 1
    assert "| OsSYN2 | Os02g0100200 | LOC_Os02g01020 | matched |" in content


async def test_non_rice_or_non_id_qa_does_not_guess_mappings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Answers without reliable rice gene IDs are left untouched."""

    async def fail_if_called(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        raise AssertionError("bi_query must not run without rice gene IDs")

    monkeypatch.setattr(rice_gene_ids, "bi_query", fail_if_called)
    agent = _build_agent()
    for text in (
        "AT1G01010 regulates flowering in Arabidopsis [1].",
        "Unknown species gene OsSYN1 may modulate growth [1].",
    ):
        result = await agent.generate_post_node(
            cast(
                KnowledgeState,
                {
                    "retrieved_docs": [
                        {"title": "Study on Os09g0999900 in rice"}
                    ],
                    "chat_response": {
                        "choices": [{"message": {"content": text}}]
                    },
                },
            )
        )
        content = result["main_response"]["choices"][0]["message"]["content"]
        assert content == text
        assert "| RAP-DB ID |" not in content


async def test_dual_id_marks_unmapped_ambiguous_and_service_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous, unmapped, and service_error rows never guess IDs."""

    async def fake_bi_query(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        return {
            "message": "ok",
            "data": [
                {
                    "gene_id": "Os01g0100100",
                    "msu_gene_id": "LOC_Os01g01010",
                },
                {
                    "gene_id": "Os04g0100400",
                    "msu_gene_id": "LOC_Os04g01040",
                },
                {
                    "gene_id": "Os04g0100400",
                    "msu_gene_id": "LOC_Os04g01045",
                },
            ],
        }

    monkeypatch.setattr(rice_gene_ids, "bi_query", fake_bi_query)
    agent = _build_agent()
    body = (
        "<think>Ignore Os09g0999900 inside reasoning.</think>"
        "Genes OsSYN1 (Os01g0100100 / LOC_Os01g01010), "
        "Os04g0100400, and Os03g0999900 appear in rice [1].\n\n"
        "## References\n"
        "[1] Study mentioning Os08g0888800\n"
    )
    result = await agent.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": [],
                "chat_response": {"choices": [{"message": {"content": body}}]},
            },
        )
    )
    content = result["main_response"]["choices"][0]["message"]["content"]
    assert "Os09g0999900" not in content
    assert "| OsSYN1 | Os01g0100100 | LOC_Os01g01010 | matched |" in content
    assert (
        "| - | Os04g0100400 | LOC_Os04g01040; LOC_Os04g01045 | ambiguous |"
        in content
    )
    assert "| - | Os03g0999900 | - | unmapped |" in content
    assert content.index("| Symbol | RAP-DB ID |") < content.index(
        "## References"
    )

    async def failing_bi_query(sql: str, *, retry: Any) -> dict[str, Any]:
        del sql, retry
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="BI unavailable")
        )

    monkeypatch.setattr(rice_gene_ids, "bi_query", failing_bi_query)
    err_result = await agent.generate_post_node(
        cast(
            KnowledgeState,
            {
                "retrieved_docs": [],
                "chat_response": {
                    "choices": [
                        {
                            "message": {
                                "content": (
                                    "Os01g0100100 (OsSYN1) acts in rice."
                                )
                            }
                        }
                    ]
                },
            },
        )
    )
    err_content = err_result["main_response"]["choices"][0]["message"][
        "content"
    ]
    assert "| OsSYN1 | Os01g0100100 | - | service_error |" in err_content


def _probe_profile_pair(
    subgraph_registry: SubgraphRegistry,
    cfg: KnowledgeConfig,
    sensitive: SensitiveConfig,
    model_profile: str,
    workflow_profile: str,
) -> tuple[str, str, object, object]:
    with evaluation_profile_scope(
        model_profile=model_profile,
        workflow_profile=workflow_profile,
    ):
        sub_sig = subgraph_registry.workflow_signature("knowledge")
        agent_sig = agent_workflow_signature("KnowledgeAgent")
        graph = subgraph_registry.get_or_compile(
            "knowledge",
            fingerprint_values={
                "model_profile": model_profile,
                "workflow_profile": workflow_profile,
            },
        )
        agent = get_cached_agent(
            "KnowledgeAgent",
            object,
            agent_fingerprint_values(
                knowledge_config=cfg,
                sensitive_config=sensitive,
            ),
        )
    return sub_sig, agent_sig, graph, agent


def test_workflow_signature_ignores_model_profile_and_switches_workflow() -> (
    None
):
    """Changing only model_profile preserves compiled subgraph & signature."""
    subgraph_registry = SubgraphRegistry()
    subgraph_counts: dict[str, int] = {"knowledge": 0}

    def build_knowledge_subgraph() -> object:
        subgraph_counts["knowledge"] += 1
        return object()

    subgraph_registry.register(
        SubgraphSpec(id="knowledge", factory=build_knowledge_subgraph)
    )
    clear_agent_registry()
    cfg = KnowledgeConfig()
    sensitive = SensitiveConfig.load()
    try:
        first = _probe_profile_pair(
            subgraph_registry,
            cfg,
            sensitive,
            "model-profile-a",
            "knowledge-hybrid-v1",
        )
        second = _probe_profile_pair(
            subgraph_registry,
            cfg,
            sensitive,
            "model-profile-b",
            "knowledge-hybrid-v1",
        )
        assert first[0] == second[0]
        assert first[1] == second[1]
        assert first[2] is second[2]
        assert first[3] is second[3]
        assert subgraph_counts["knowledge"] == 1

        switched = _probe_profile_pair(
            subgraph_registry,
            cfg,
            sensitive,
            "model-profile-b",
            "chat-direct-v1",
        )
        assert switched[0] != first[0]
        assert switched[1] != first[1]
        assert switched[2] is not first[2]
        assert switched[3] is not first[3]
        assert subgraph_counts["knowledge"] == 2
    finally:
        clear_agent_registry()
