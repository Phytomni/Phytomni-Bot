# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Identity isolation tests for non-streaming chat completion caching."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple, cast

import pytest
from tests.support.outbound_fakes import patch_openai_runtime

from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.func_cache import LONG_TTL_SECONDS
from mcp_server_phytomni.func_cache.key_builder import KeyBuilder
from mcp_server_phytomni.func_cache.lifecycle import default_cache_db_path
from mcp_server_phytomni.func_cache.serializer import dumps
from mcp_server_phytomni.func_cache.storage import Storage

pytestmark = pytest.mark.unit

_GENERATION_MUTATIONS: tuple[tuple[str, Any], ...] = (
    ("model", "M-B"),
    ("deployment_version", "dep-v2"),
    ("temperature", 0.8),
    ("top_p", 0.9),
    ("frequency_penalty", 0.5),
    ("presence_penalty", 0.5),
    ("n", 2),
    ("max_tokens", 512),
    ("reasoning_effort", "high"),
)


def _completion_payload(marker: str) -> dict[str, Any]:
    """Return a minimal normalized Chat Completions payload."""
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": marker,
                }
            }
        ]
    }


def _base_call() -> chat_service.ChatCacheCall:
    """Build a baseline non-streaming chat cache call payload."""
    return chat_service.ChatCacheCall(
        messages=[{"role": "user", "content": "rice growth fixture"}],
        response_format={"type": "json_object"},
        locale="en-US",
        model="M-A",
        deployment_version="dep-v1",
        max_tokens=256,
        reasoning_effort="medium",
        temperature=0.25,
        top_p=0.95,
        n=1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        user="offline-a",
        timeout=30.0,
        stream=False,
    )


def _chat_key_builder() -> KeyBuilder:
    """Build a real KeyBuilder against the wrapped chat completion function."""
    cached_fn = getattr(chat_service, "_run_chat_completion_cached")
    wrapped = getattr(cached_fn, "__wrapped__", cached_fn)
    return KeyBuilder(wrapped, key_params=["cache_key"])


def _chat_cache_digest(call: chat_service.ChatCacheCall) -> str:
    """Compute the real KeyBuilder digest for one chat cache call."""
    build_inputs = getattr(chat_service, "_build_chat_cache_inputs")
    key, request = build_inputs(call)
    return _chat_key_builder().build_key(
        (), {"cache_key": key, "request": request}
    )


def _install_recording_openai(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, int], list[dict[str, Any]]]:
    """Patch the outbound OpenAI client to record calls and kwargs."""
    calls = {"create": 0}
    sent_params: list[dict[str, Any]] = []

    async def fake_create(**kwargs: Any) -> SimpleNamespace:
        calls["create"] += 1
        sent_params.append(dict(kwargs))
        marker = f"answer-{calls['create']}"
        return SimpleNamespace(model_dump=lambda: _completion_payload(marker))

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=fake_create),
        )
    )
    patch_openai_runtime(monkeypatch, chat_service, fake_client)
    return calls, sent_params


async def test_generation_changes_do_not_share_chat_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Isolate cache keys across model, deployment, and generation knobs."""
    chat_service.clear_chat_cache()
    calls, _ = _install_recording_openai(monkeypatch)
    base = _base_call()

    first = await chat_service.run_phyto_chat_cached(**base)
    assert await chat_service.run_phyto_chat_cached(**base) == first
    assert calls["create"] == 1

    transport_only = cast(
        chat_service.ChatCacheCall,
        {**base, "timeout": 90.0, "user": "offline-b"},
    )
    assert await chat_service.run_phyto_chat_cached(**transport_only) == first
    assert calls["create"] == 1

    base_digest = _chat_cache_digest(base)
    expected_calls = 1
    for field, value in _GENERATION_MUTATIONS:
        mutated = cast(chat_service.ChatCacheCall, {**base, field: value})
        assert _chat_cache_digest(mutated) != base_digest
        result = await chat_service.run_phyto_chat_cached(**mutated)
        expected_calls += 1
        assert calls["create"] == expected_calls
        assert (
            result["choices"][0]["message"]["content"]
            == f"answer-{expected_calls}"
        )


async def test_explicit_zero_and_none_stay_distinct_in_key_and_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep explicit numeric zero distinct from None and non-zero values."""
    chat_service.clear_chat_cache()
    _, sent_params = _install_recording_openai(monkeypatch)
    base = _base_call()

    res_zero = await chat_service.run_phyto_chat_cached(
        **cast(chat_service.ChatCacheCall, {**base, "max_tokens": 0})
    )
    res_none = await chat_service.run_phyto_chat_cached(
        **cast(chat_service.ChatCacheCall, {**base, "max_tokens": None})
    )
    assert res_zero != res_none
    assert sent_params[0]["max_tokens"] == 0
    assert "max_tokens" not in sent_params[1]

    for field, nonzero, zero in (
        ("temperature", 0.4, 0.0),
        ("frequency_penalty", 0.5, 0.0),
        ("presence_penalty", 0.5, 0.0),
    ):
        chat_service.clear_chat_cache()
        before = len(sent_params)
        await chat_service.run_phyto_chat_cached(
            **cast(chat_service.ChatCacheCall, {**base, field: nonzero})
        )
        await chat_service.run_phyto_chat_cached(
            **cast(chat_service.ChatCacheCall, {**base, field: zero})
        )
        assert len(sent_params) == before + 2
        assert sent_params[-2][field] == nonzero
        assert sent_params[-1][field] == zero


async def test_reasoner_model_forwards_reasoning_effort_and_isolates_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward reasoning_effort on reasoner models and isolate each setting."""
    chat_service.clear_chat_cache()
    calls, sent_params = _install_recording_openai(monkeypatch)
    reasoner_base = cast(
        chat_service.ChatCacheCall, {**_base_call(), "model": "phyto-reasoner"}
    )

    first = await chat_service.run_phyto_chat_cached(
        **cast(
            chat_service.ChatCacheCall,
            {**reasoner_base, "reasoning_effort": "medium"},
        )
    )
    second = await chat_service.run_phyto_chat_cached(
        **cast(
            chat_service.ChatCacheCall,
            {**reasoner_base, "reasoning_effort": "high"},
        )
    )
    third = await chat_service.run_phyto_chat_cached(
        **cast(
            chat_service.ChatCacheCall,
            {**reasoner_base, "reasoning_effort": None},
        )
    )

    assert calls["create"] == 3
    assert (
        len(
            {
                first["choices"][0]["message"]["content"],
                second["choices"][0]["message"]["content"],
                third["choices"][0]["message"]["content"],
            }
        )
        == 3
    )
    assert sent_params[0]["reasoning_effort"] == "medium"
    assert sent_params[1]["reasoning_effort"] == "high"
    assert "reasoning_effort" not in sent_params[2]


async def test_legacy_three_field_cache_entry_does_not_hit_v2_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject byte-identical legacy 3-field _ChatCacheKey entries under v2."""
    chat_service.clear_chat_cache()
    calls, _ = _install_recording_openai(monkeypatch)
    base = _base_call()

    builder = _chat_key_builder()
    build_inputs = getattr(chat_service, "_build_chat_cache_inputs")
    _, req = build_inputs(base)

    class _ChatCacheKey(NamedTuple):
        messages: list[dict[str, str]]
        response_format: dict[str, Any]
        locale: str

    _ChatCacheKey.__module__ = chat_service.__name__
    _ChatCacheKey.__qualname__ = "_ChatCacheKey"
    with monkeypatch.context() as scoped:
        scoped.setattr(chat_service, "_ChatCacheKey", _ChatCacheKey)
        legacy_key = _ChatCacheKey(
            messages=base["messages"],
            response_format=base["response_format"],
            locale=base.get("locale", "en-US"),
        )
        legacy_hash = builder.build_key(
            (), {"cache_key": legacy_key, "request": req}
        )

    assert legacy_hash != _chat_cache_digest(base)
    stale_payload = _completion_payload("legacy-stale")
    storage = Storage(default_cache_db_path())
    try:
        storage.set(
            builder.func_id,
            legacy_hash,
            dumps(stale_payload, compress=False),
            ttl=LONG_TTL_SECONDS,
        )
    finally:
        storage.close()

    result = await chat_service.run_phyto_chat_cached(**base)
    assert result["choices"][0]["message"]["content"] != "legacy-stale"
    assert calls["create"] == 1


async def test_bypass_cache_skips_read_and_write_for_unverified_upstream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skip both cold-cache writes and warm-cache reads on bypass_cache."""
    chat_service.clear_chat_cache()
    calls, _ = _install_recording_openai(monkeypatch)
    base = _base_call()
    bypass_call = cast(
        chat_service.ChatCacheCall, {**base, "bypass_cache": True}
    )

    # Cold cache: bypass does not write entries for later cached calls.
    cold_first = await chat_service.run_phyto_chat_cached(**bypass_call)
    cold_second = await chat_service.run_phyto_chat_cached(**bypass_call)
    assert cold_first != cold_second
    assert calls["create"] == 2

    # Populate cache via a normal call, then prove bypass skips reading it
    # AND does not overwrite the stored entry.
    cached = await chat_service.run_phyto_chat_cached(**base)
    assert calls["create"] == 3
    bypassed_warm = await chat_service.run_phyto_chat_cached(**bypass_call)
    assert bypassed_warm != cached
    assert calls["create"] == 4
    re_read = await chat_service.run_phyto_chat_cached(**base)
    assert re_read == cached
    assert calls["create"] == 4


async def test_phyto_chat_forwards_deployment_version_and_bypass_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Forward deployment_version and bypass_cache through phyto_chat."""
    chat_service.clear_chat_cache()
    calls, _ = _install_recording_openai(monkeypatch)

    first = await chat_service.phyto_chat(
        "rice growth public entrypoint",
        model="M-A",
        deployment_version="dep-v1",
        with_follow_up=False,
    )
    second = await chat_service.phyto_chat(
        "rice growth public entrypoint",
        model="M-A",
        deployment_version="dep-v2",
        with_follow_up=False,
    )
    bypassed = await chat_service.phyto_chat(
        "rice growth public entrypoint",
        model="M-A",
        deployment_version="dep-v1",
        bypass_cache=True,
        with_follow_up=False,
    )

    assert calls["create"] == 3
    first_text = first["choices"][0]["message"]["content"]
    second_text = second["choices"][0]["message"]["content"]
    bypassed_text = bypassed["choices"][0]["message"]["content"]
    assert first_text != second_text
    assert bypassed_text != first_text
