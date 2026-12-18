# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server tests for OpenAI generation parameter forwarding on Chat routes."""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tests.support.http_fakes import build_instant_chat_context_envelope
from tests.support.outbound_fakes import patch_openai_runtime

from mcp_server_phytomni import server
from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.agents.shared.profiles import (
    ModelGenerationConfig,
    ModelProfile,
    WorkflowGraphOptions,
    WorkflowProfile,
    evaluation_profile_scope,
)
from mcp_server_phytomni.config.defaults import ChatConfig
from mcp_server_phytomni.config.settings import get_sensitive_config
from mcp_server_phytomni.mcp import handlers as mcp_handlers
from mcp_server_phytomni.mcp.schemas import ChatAgent

pytestmark = pytest.mark.server


def _completion_dict(marker: str) -> dict[str, Any]:
    """Build a minimal normalized OpenAI completion dict."""
    return {
        "id": f"chatcmpl-{marker}",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": marker},
                "finish_reason": "stop",
            }
        ],
    }


def _install_recording_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    """Patch chat_service outbound OpenAI client for sync and stream calls."""
    sent_params: list[dict[str, Any]] = []
    counter = {"n": 0}

    async def fake_create(**kwargs: Any) -> Any:
        sent_params.append(dict(kwargs))
        counter["n"] += 1
        marker = f"ans-{counter['n']}"
        if kwargs.get("stream"):

            async def _chunks() -> AsyncIterator[Any]:
                chunk = {
                    "id": f"chatcmpl-{marker}",
                    "model": kwargs["model"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": marker},
                            "finish_reason": "stop",
                        }
                    ],
                }
                yield SimpleNamespace(model_dump=lambda data=chunk: data)

            return _chunks()
        return SimpleNamespace(model_dump=lambda: _completion_dict(marker))

    monkeypatch.setattr(
        chat_service, "get_prompt", lambda *_args: "system prompt"
    )
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    patch_openai_runtime(monkeypatch, chat_service, client)
    return sent_params


async def test_chat_completions_isolates_cache_across_temperatures(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Different temperatures miss cache while identical params hit cache."""
    chat_service.clear_chat_cache()
    sent_params = _install_recording_openai(monkeypatch)
    query = "Explain C3 vs C4 photosynthesis."

    first = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        content=query,
        temperature=0.1,
    )
    second = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        content=query,
        temperature=0.9,
    )
    repeat_first = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        content=query,
        temperature=0.1,
    )

    assert first.status_code == 200
    assert second.status_code == 200
    assert repeat_first.status_code == 200

    first_text = first.json()["choices"][0]["message"]["content"]
    second_text = second.json()["choices"][0]["message"]["content"]
    repeat_text = repeat_first.json()["choices"][0]["message"]["content"]
    assert first_text != second_text
    assert repeat_text == first_text

    # Two distinct primary calls + two follow-up calls (cached on third).
    primary_temps = [p["temperature"] for p in sent_params[::2]]
    assert primary_temps == [0.1, 0.9]
    assert len(sent_params) == 4


async def test_chat_completions_forwards_generation_params_safe_followup(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """All 8 OpenAI params reach primary call; follow-up keeps defaults."""
    chat_service.clear_chat_cache()
    sent_params = _install_recording_openai(monkeypatch)
    monkeypatch.setenv("MODEL_ID", "phyto-reasoner-test")
    get_sensitive_config.cache_clear()

    response = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        content="Return JSON summary.",
        temperature=0.2,
        top_p=0.85,
        frequency_penalty=0.3,
        presence_penalty=-0.2,
        n=2,
        max_tokens=32,
        reasoning_effort="high",
        response_format={"type": "json_object"},
        unknown_extension="kept-ignored",
    )

    assert response.status_code == 200
    assert len(sent_params) == 2
    primary = sent_params[0]
    followup = sent_params[1]
    assert primary["temperature"] == 0.2
    assert primary["top_p"] == 0.85
    assert primary["frequency_penalty"] == 0.3
    assert primary["presence_penalty"] == -0.2
    assert primary["n"] == 2
    assert primary["max_tokens"] == 32
    assert primary["reasoning_effort"] == "high"
    assert primary["response_format"] == {"type": "json_object"}

    defaults = ChatConfig()
    assert followup["response_format"] == defaults.RESPONSE_FORMAT
    assert followup["n"] == defaults.N
    assert followup.get("max_tokens") == defaults.MAX_TOKENS


async def test_chat_streaming_forwards_generation_params(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary SSE streaming forwards OpenAI generation parameters."""
    sent_params = _install_recording_openai(monkeypatch)

    response = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        content="Stream rice drought response.",
        stream=True,
        temperature=0.35,
        top_p=0.75,
        max_tokens=48,
        frequency_penalty=0.1,
        presence_penalty=0.2,
    )

    assert response.status_code == 200
    assert "data: [DONE]" in response.text
    assert len(sent_params) == 1
    assert sent_params[0]["stream"] is True
    assert sent_params[0]["temperature"] == 0.35
    assert sent_params[0]["top_p"] == 0.75
    assert sent_params[0]["max_tokens"] == 48
    assert sent_params[0]["frequency_penalty"] == 0.1
    assert sent_params[0]["presence_penalty"] == 0.2


async def test_instant_context_chat_forwards_generation_params(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Instant context blocking and streaming forward generation params."""
    chat_service.clear_chat_cache()
    sent_params = _install_recording_openai(monkeypatch)

    blocking = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        conversation=build_instant_chat_context_envelope("101"),
        temperature=0.15,
        max_tokens=64,
    )
    assert blocking.status_code == 200
    assert sent_params[0]["temperature"] == 0.15
    assert sent_params[0]["max_tokens"] == 64

    before_stream = len(sent_params)
    streaming = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        conversation=build_instant_chat_context_envelope(
            "102", ledger_cursor=2
        ),
        stream=True,
        temperature=0.85,
        max_tokens=96,
    )
    assert streaming.status_code == 200
    assert "data: [DONE]" in streaming.text
    assert len(sent_params) == before_stream + 1
    assert sent_params[-1]["stream"] is True
    assert sent_params[-1]["temperature"] == 0.85
    assert sent_params[-1]["max_tokens"] == 96


@pytest.mark.parametrize(
    "bad_params",
    [
        {"temperature": 2.5},
        {"temperature": -0.1},
        {"top_p": 1.5},
        {"top_p": -0.01},
        {"frequency_penalty": 2.5},
        {"presence_penalty": -2.5},
        {"n": 0},
        {"max_tokens": 0},
        {"reasoning_effort": "   "},
        {"response_format": {}},
    ],
)
async def test_chat_completions_rejects_invalid_generation_params(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    bad_params: dict[str, Any],
) -> None:
    """Out-of-range generation parameters fail fast with HTTP 422."""
    response = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-chat",
        content="hello",
        **bad_params,
    )

    assert response.status_code == 422


async def test_evaluation_profile_overrides_request_and_schema_stays_clean(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Server evaluation profile wins over HTTP params; MCP stays clean."""
    assert set(ChatAgent.model_json_schema()["properties"]) == {
        "user_query",
        "obs_file_list",
        "locale",
    }
    chat_service.clear_chat_cache()
    sent_params = _install_recording_openai(monkeypatch)
    model_profile = ModelProfile(
        name="eval-model",
        model_id="server-pinned-model",
        model_version="v1",
        generation=ModelGenerationConfig(temperature=0.0, max_tokens=128),
    )
    workflow_profile = WorkflowProfile(
        name="eval-wf",
        workflow_version="v1",
        graph=WorkflowGraphOptions(
            agent_name="ChatAgent",
            evidence_mode="none",
        ),
    )

    with evaluation_profile_scope(
        model_profile=model_profile,
        workflow_profile=workflow_profile,
    ):
        response = await chat_completion(
            api_client,
            issued_api_key,
            model="phyto-chat",
            content="Pinned profile check.",
            temperature=0.95,
            max_tokens=12,
            bypass_cache=True,
            model_profile="attacker",
        )

    assert response.status_code == 200
    assert sent_params[0]["model"] == "server-pinned-model"
    assert sent_params[0]["temperature"] == 0.0
    assert sent_params[0]["max_tokens"] == 128


async def test_non_chat_model_ignores_generation_overrides(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    chat_completion: Callable[..., Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-ChatAgent models accept sampling params without forwarding."""
    captured: dict[str, Any] = {}

    async def fake_knowledge(_args: Any) -> dict[str, Any]:
        captured["private_state"] = dict(mcp_handlers.private_agent_state())
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "ok",
                        "doc_list": [],
                    }
                }
            ]
        }

    monkeypatch.setitem(
        server.TOOL_HANDLERS,
        server.PhytomniAgents.KNOWLEDGE_AGENT.value,
        fake_knowledge,
    )

    response = await chat_completion(
        api_client,
        issued_api_key,
        model="phyto-knowledge",
        content="rice drought",
        temperature=0.9,
        max_tokens=32,
    )

    assert response.status_code == 200
    assert "chat_generation_overrides" not in captured["private_state"]
