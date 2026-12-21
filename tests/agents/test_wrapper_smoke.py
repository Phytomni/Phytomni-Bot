# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline smoke tests for the public wrappers exported by domain agents.

Covers multi_retrieve_generate, retrieve_generate, review_agent_function,
brief_gene_function, gene_function, and retrieve_plan_submit. Each test
replaces the agent class and the cached-agent helper with fakes so the
wrapper can be exercised without external services.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from mcp_server_phytomni.agents.analyst import agent as analyst_agent
from mcp_server_phytomni.agents.analyst import submission as analyst_submission
from mcp_server_phytomni.agents.brief_gene import agent as brief_gene_agent
from mcp_server_phytomni.agents.deep_genome import agent as deep_genome_agent
from mcp_server_phytomni.agents.knowledge import agent as knowledge_agent
from mcp_server_phytomni.agents.review import agent as review_agent

pytestmark = pytest.mark.agent


def _no_cache(
    name: str,
    factory: Callable[[], Any],
    fingerprint_values: Any = None,
) -> Any:
    """Bypass the agent registry and invoke the factory directly.

    Args:
        name: Cache key supplied by the wrapper.
        factory: Zero-argument factory that constructs the agent.
        fingerprint_values: Cache fingerprint values (ignored in tests).

    Returns:
        The agent instance built by ``factory``.
    """
    assert name
    _ = fingerprint_values
    return factory()


class _FakeAgent:
    """Generic fake agent that records arun arguments and returns a stub.

    Attributes:
        captured: Dictionary populated with constructor and arun kwargs.
    """

    def __init__(self, captured: dict[str, Any], **kwargs: Any):
        """Record constructor kwargs into the shared captured dict.

        Args:
            captured: Dictionary shared with the calling test.
            **kwargs: Constructor keyword arguments forwarded by the
                wrapper's agent factory.
        """
        self.captured = captured
        captured.setdefault("init", []).append(kwargs)

    async def arun(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """Record run arguments and return a deterministic payload.

        Args:
            *args: Positional arguments forwarded by the wrapper.
            **kwargs: Keyword arguments forwarded by the wrapper.

        Returns:
            Static payload that lets the wrapper return type be asserted.
        """
        self.captured["arun"] = {"args": args, "kwargs": kwargs}
        return {"ok": True}

    def init_calls(self) -> list[dict[str, Any]]:
        """Return the recorded constructor invocations.

        Returns:
            List of init kwargs dictionaries captured so far.
        """
        return self.captured.get("init", [])


def _bind_fake_agent(
    monkeypatch: pytest.MonkeyPatch,
    module: Any,
    attr_name: str,
    captured: dict[str, Any],
) -> None:
    """Replace ``attr_name`` on ``module`` with a _FakeAgent factory.

    Args:
        monkeypatch: Pytest monkeypatch fixture restoring ``attr_name``
            after the test finishes.
        module: Agent module whose attribute should be replaced.
        attr_name: Name of the agent class attribute on the module.
        captured: Shared dict that receives constructor and arun records.
    """

    def factory(**kwargs: Any) -> _FakeAgent:
        """Construct a _FakeAgent that shares the captured dict.

        Args:
            **kwargs: Constructor keyword arguments forwarded by the
                wrapper's agent factory.

        Returns:
            A _FakeAgent instance writing into the shared captured dict.
        """
        return _FakeAgent(captured, **kwargs)

    monkeypatch.setattr(module, attr_name, factory)


async def test_multi_retrieve_generate_runs_wrapper(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify multi_retrieve_generate constructs and runs KnowledgeAgent.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after wrapper return and arun forwarding assertions pass.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(knowledge_agent, "get_cached_agent", _no_cache)
    _bind_fake_agent(monkeypatch, knowledge_agent, "KnowledgeAgent", captured)

    result = await knowledge_agent.multi_retrieve_generate(
        user_query="What is photosynthesis?",
        role="general",
        limit=5,
        is_generate=True,
        is_follow_up=False,
    )

    assert result == {"ok": True}
    arun = captured["arun"]["kwargs"]
    assert arun["user_query"] == "What is photosynthesis?"
    assert arun["role"] == "general"
    assert arun["limit"] == 5
    assert arun["is_generate"] is True
    assert arun["is_follow_up"] is False


async def test_retrieve_generate_delegates_to_multi_retrieve_generate(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify retrieve_generate forwards to multi_retrieve_generate.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after delegation assertion passes.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(knowledge_agent, "get_cached_agent", _no_cache)
    _bind_fake_agent(monkeypatch, knowledge_agent, "KnowledgeAgent", captured)

    result = await knowledge_agent.retrieve_generate(
        user_query="What is C3 photosynthesis?",
        role="data",
        limit=3,
    )

    assert result == {"ok": True}
    arun = captured["arun"]["kwargs"]
    assert arun["user_query"] == "What is C3 photosynthesis?"
    assert arun["role"] == "data"
    assert arun["limit"] == 3


async def test_review_agent_function_runs_review_workflow(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify review_agent_function builds DeepResearchAgent and runs it.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after wrapper return assertion passes.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(review_agent, "get_cached_agent", _no_cache)
    _bind_fake_agent(monkeypatch, review_agent, "DeepResearchAgent", captured)

    result = await review_agent.review_agent_function(
        user_query="Drought tolerance review",
        obs_file_list=["obs://papers/p1.pdf"],
    )

    assert result == {"ok": True}
    arun = captured["arun"]["kwargs"]
    assert arun["user_query"] == "Drought tolerance review"
    assert arun["obs_file_list"] == ["obs://papers/p1.pdf"]


async def test_brief_gene_function_runs_brief_workflow(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify brief_gene_function constructs BriefGeneAgent and runs it.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after wrapper return assertion passes.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(brief_gene_agent, "get_cached_agent", _no_cache)
    _bind_fake_agent(monkeypatch, brief_gene_agent, "BriefGeneAgent", captured)

    result = await brief_gene_agent.brief_gene_function(
        user_query="AtPHYB function",
        thread_id="thread-brief-1",
    )

    assert result == {"ok": True}
    arun = captured["arun"]["kwargs"]
    assert arun["user_query"] == "AtPHYB function"
    assert arun["thread_id"] == "thread-brief-1"


async def test_gene_function_runs_deep_genome_workflow(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify gene_function constructs DeepGenomeAgents and runs it.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after wrapper return assertion passes.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(deep_genome_agent, "get_cached_agent", _no_cache)
    _bind_fake_agent(
        monkeypatch, deep_genome_agent, "DeepGenomeAgents", captured
    )

    result = await deep_genome_agent.gene_function(
        species_code="osa",
        gene_id="AtPHYB",
        user_id="test-user",
    )

    assert result == {"ok": True}
    arun = captured["arun"]["kwargs"]
    assert arun["species_code"] == "osa"
    assert arun["gene_id"] == "AtPHYB"


async def test_retrieve_plan_submit_runs_analyst_workflow(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify retrieve_plan_submit constructs AnalystAgent and runs it.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after wrapper return and meta_meta passthrough assertions.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(analyst_submission, "get_cached_agent", _no_cache)
    _bind_fake_agent(monkeypatch, analyst_submission, "AnalystAgent", captured)

    result = await analyst_agent.retrieve_plan_submit(
        goal_description="Map QTLs in rice",
        data_list={"input": "obs://rice/data.csv"},
        obs_file_list=["obs://papers/rice.pdf"],
        meta_meta="extra-meta",
    )

    assert result["ok"] is True
    assert result["meta_meta"] == "extra-meta"
    arun = captured["arun"]["kwargs"]
    assert arun["goal_description"] == "Map QTLs in rice"
    assert arun["preset_data_list"] == {"input": "obs://rice/data.csv"}
    assert arun["obs_file_list"] == ["obs://papers/rice.pdf"]


async def test_submit_wrappers_accept_user_and_compute_resource_kwargs(
    monkeypatch: pytest.MonkeyPatch,
):
    """Verify submit wrappers accept overlapping config kwargs.

    Regression for ``_analyst_config_with_overrides() got multiple values
    for keyword argument 'user_id'/'compute_resource'``: passing these as
    kwargs, exactly as the human testers did, must not raise ``TypeError``
    and must still forward ``compute_resource`` to the agent run.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to swap agent class.

    Returns:
        None after both wrappers run without a duplicate-kwarg TypeError.
    """
    captured: dict[str, Any] = {}
    monkeypatch.setattr(analyst_submission, "get_cached_agent", _no_cache)
    _bind_fake_agent(monkeypatch, analyst_submission, "AnalystAgent", captured)

    submit_result = await analyst_agent.submit(
        goal_description="Cluster single-cell data",
        data_list={"matrix": "obs://sc/mtx.gz"},
        user_id="tester",
        compute_resource="large",
    )
    assert submit_result["ok"] is True
    assert captured["arun"]["kwargs"]["compute_resource"] == "large"

    plan_result = await analyst_agent.retrieve_plan_submit(
        goal_description="Run peak calling",
        data_list={"reads": "obs://atac/r1.fq.gz"},
        user_id="tester",
        compute_resource="large",
    )
    assert plan_result["ok"] is True
    assert captured["arun"]["kwargs"]["compute_resource"] == "large"
