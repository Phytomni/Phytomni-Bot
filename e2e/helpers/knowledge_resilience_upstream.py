# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Loopback-only scripted upstream for Knowledge HTTP integration tests."""

from __future__ import annotations

import asyncio
import os
import socket
import subprocess
import sys
import time
from collections.abc import AsyncIterator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal, NamedTuple, cast

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .loopback_process import (
    BoundedLogTail,
    LoopbackProcessConfig,
    boot_loopback_process,
)

KnowledgeScenarioMode = Literal[
    "complete",
    "partial_then_complete",
    "all_failed",
    "malformed",
]

_VALID_MODES = frozenset(
    {"complete", "partial_then_complete", "all_failed", "malformed"}
)
_SCENARIO_ENV = "PHYTOMNI_KNOWLEDGE_SCENARIO"
_INTEGRATION_ENV = "PHYTOMNI_RUN_INTEGRATION"
_CURRENT_QUERY = "synthetic protein design question"
_CANCELLATION_QUERY = "synthetic cancellation question"
_CONCURRENT_CANCELLATION_QUERY = "synthetic concurrent cancellation question"
_NO_MATCH_QUERY = "synthetic no-match question"
_EARLIER_QUERY = "earlier question"
_EARLIER_ANSWER = "earlier answer"
_SECRET_MARKER = "synthetic-provider-secret"
_SYNTHETIC_USAGE = (
    ("prompt_tokens", 1),
    ("completion_tokens", 1),
    ("total_tokens", 2),
)
_STARTUP_DEADLINE = 30.0
_PROCESS = LoopbackProcessConfig(
    log_tail_lines=200,
    termination_timeout_seconds=10,
)


class KnowledgeUpstream(NamedTuple):
    """Connection details for one isolated scripted upstream."""

    base_url: str
    log_tail: BoundedLogTail


class _ProviderObservations:
    """Sanitized provider-call observations for one scenario."""

    def __init__(self) -> None:
        self.role_sequences: list[list[str]] = []
        self.history_markers: list[dict[str, bool]] = []

    def record(self, roles: list[str], markers: dict[str, bool]) -> None:
        """Record one sanitized provider call."""
        self.role_sequences.append(roles)
        self.history_markers.append(markers)

    def snapshot(self) -> dict[str, Any]:
        """Return detached provider observations."""
        return {
            "calls": len(self.role_sequences),
            "role_sequences": [list(roles) for roles in self.role_sequences],
            "history_markers": [
                dict(markers) for markers in self.history_markers
            ],
        }


class _RetrieveObservations:
    """Sanitized retrieval-call observations for one scenario."""

    def __init__(self) -> None:
        self.calls: dict[str, int] = {}
        self.contents: list[str] = []

    def record(self, repo_id: str, content: str) -> int:
        """Record one retrieve call and return its per-repository count."""
        call_number = self.calls.get(repo_id, 0) + 1
        self.calls[repo_id] = call_number
        self.contents.append(content)
        return call_number

    def snapshot(self) -> dict[str, Any]:
        """Return detached retrieval observations."""
        return {
            "calls": dict(sorted(self.calls.items())),
            "contents": list(self.contents),
        }


class _RerankObservations:
    """Sanitized rerank-call observations for one scenario."""

    def __init__(self) -> None:
        self.calls = 0
        self.ids: list[list[str]] = []

    def record(self, ids: list[str]) -> None:
        """Record one rerank call without retaining document bodies."""
        self.calls += 1
        self.ids.append(ids)

    def snapshot(self) -> dict[str, Any]:
        """Return detached rerank observations."""
        return {
            "calls": self.calls,
            "ids": [list(ids) for ids in self.ids],
        }


class _ScenarioState:
    """In-memory counters and sanitized observations for one process."""

    def __init__(self, mode: KnowledgeScenarioMode) -> None:
        self.mode = mode
        self.lock = asyncio.Lock()
        self.retrieve = _RetrieveObservations()
        self.rerank = _RerankObservations()
        self.provider = _ProviderObservations()
        self.cancellation = {
            "started": 0,
            "active": 0,
            "cancelled": 0,
            "completed": 0,
        }

    def snapshot(self) -> dict[str, Any]:
        """Return synthetic observations without headers or bodies."""
        return {
            "mode": self.mode,
            "retrieve": self.retrieve.snapshot(),
            "rerank": self.rerank.snapshot(),
            "provider": self.provider.snapshot(),
            "cancellation": dict(self.cancellation),
        }

    async def cancellation_stream(self) -> AsyncIterator[bytes]:
        """Yield a partial response until the Bot closes this iterator."""
        async with self.lock:
            self.cancellation["started"] += 1
            self.cancellation["active"] += 1
        try:
            yield b'{"results":['
            await asyncio.Future()
        finally:
            async with self.lock:
                self.cancellation["active"] -= 1
                self.cancellation["cancelled"] += 1


def _validate_mode(mode: str) -> KnowledgeScenarioMode:
    """Validate one scenario name without accepting arbitrary child input."""
    if mode not in _VALID_MODES:
        raise ValueError(f"unsupported Knowledge scenario: {mode!r}")
    return cast(KnowledgeScenarioMode, mode)


def _require_child_environment(mode: str) -> KnowledgeScenarioMode:
    """Require the explicit integration gate before serving any request."""
    if os.environ.get(_INTEGRATION_ENV) != "1":
        raise RuntimeError("Knowledge upstream requires integration opt-in")
    configured = os.environ.get(_SCENARIO_ENV, mode)
    if configured != mode:
        raise RuntimeError("Knowledge upstream scenario mismatch")
    return _validate_mode(configured)


def _valid_document(kb_id: str) -> dict[str, Any]:
    """Build one deterministic CSS search document."""
    source_number = {"synthetic-kb": 1}.get(kb_id, 1)
    return {
        "chunk_id": f"synthetic-chunk-{source_number}",
        "doc_id": f"synthetic-doc-{source_number}",
        "chunk_source": f"Synthetic evidence {source_number}",
        "chunk_text": "Synthetic evidence supports the protein design answer.",
        "score": 0.91,
    }


def _is_follow_up_prompt(messages: list[dict[str, Any]]) -> bool:
    """Identify the agent's fixed follow-up prompt without storing it."""
    return any(
        "follow-up" in str(message.get("content", "")).lower()
        or "follow up" in str(message.get("content", "")).lower()
        for message in messages
    )


def _contains_prompt_marker(
    messages: list[dict[str, Any]], marker: str
) -> bool:
    """Return whether a synthetic marker appears in provider input."""
    return any(
        marker in str(message.get("content", "")) for message in messages
    )


def _retrieve_response(
    state: _ScenarioState,
    kb_key: str,
    query: str,
) -> JSONResponse | StreamingResponse | dict[str, Any]:
    """Resolve one deterministic CSS search response after validation."""
    if query in {_CANCELLATION_QUERY, _CONCURRENT_CANCELLATION_QUERY}:
        response: JSONResponse | StreamingResponse | dict[str, Any] = (
            StreamingResponse(
                state.cancellation_stream(), media_type="application/json"
            )
        )
    elif query == _NO_MATCH_QUERY:
        response = {"results": []}
    elif state.mode == "all_failed":
        response = JSONResponse({"error": _SECRET_MARKER}, status_code=503)
    elif state.mode == "malformed" and "malformed-retrieve" in query:
        response = {
            "results": [
                {
                    "chunk_id": f"{kb_key}-malformed",
                    "doc_id": "synthetic-doc-malformed",
                    "chunk_source": "broken",
                    "chunk_text": "broken body",
                    "score": "not-a-number",
                }
            ]
        }
    else:
        response = {"results": [_valid_document(kb_key)]}
    return response


def create_app(mode: str | None = None) -> FastAPI:
    """Create one scripted upstream app with isolated process state."""
    configured_mode = _validate_mode(
        mode or os.environ.get(_SCENARIO_ENV, "complete")
    )
    state = _ScenarioState(configured_mode)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        _require_child_environment(configured_mode)
        yield

    application = FastAPI(
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @application.get("/healthz")
    async def healthz() -> dict[str, str]:
        """Report readiness without exposing scenario state."""
        return {"status": "ok"}

    @application.get("/snapshot")
    async def snapshot() -> dict[str, Any]:
        """Return only bounded synthetic observations for the test."""
        async with state.lock:
            return state.snapshot()

    @application.post("/knowledgebases/search", response_model=None)
    async def search_knowledgebases(
        request: Request,
    ) -> JSONResponse | StreamingResponse | dict[str, Any]:
        """Serve deterministic Huawei CSS SearchKnowledgeBases outcomes."""
        payload = await request.json()
        kb_ids = payload.get("kb_id")
        query = payload.get("query")
        if (
            not isinstance(kb_ids, list)
            or not kb_ids
            or not all(isinstance(item, str) and item for item in kb_ids)
            or not isinstance(query, str)
        ):
            return JSONResponse({"error": _SECRET_MARKER}, status_code=400)
        kb_key = ",".join(kb_ids)
        async with state.lock:
            state.retrieve.record(kb_key, query)
        return _retrieve_response(state, kb_key, query)

    @application.post("/v1/score", response_model=None)
    async def score_documents(
        request: Request,
    ) -> JSONResponse | dict[str, Any]:
        """Return valid OpenAI-style /v1/score data or deterministic fault."""
        payload = await request.json()
        query = payload.get("text_1")
        docs = payload.get("text_2")
        if (
            not isinstance(payload.get("model"), str)
            or not isinstance(query, str)
            or not isinstance(docs, list)
        ):
            return JSONResponse({"error": _SECRET_MARKER}, status_code=400)
        ids = [f"doc-{index}" for index in range(len(docs))]
        async with state.lock:
            state.rerank.record(ids)
            call_count = state.rerank.calls
        if state.mode == "partial_then_complete" and call_count == 1:
            return JSONResponse({"error": _SECRET_MARKER}, status_code=503)
        if state.mode == "malformed" and "malformed-rerank" in query:
            return {
                "data": [{"index": 99, "score": 0.91}],
                "error": _SECRET_MARKER,
            }
        return {
            "data": [
                {"index": index, "score": 0.91 - index * 0.01}
                for index in range(len(docs))
            ]
        }

    @application.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> dict[str, Any]:
        """Return one canonical non-streaming synthetic completion."""
        payload = await request.json()
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return {"error": _SECRET_MARKER}
        normalized_messages = [
            message for message in messages if isinstance(message, dict)
        ]
        roles = [
            role
            for message in normalized_messages
            if isinstance((role := message.get("role")), str)
        ]
        markers = {
            "current_query": any(
                _CURRENT_QUERY in str(message.get("content", ""))
                for message in normalized_messages
            ),
            "earlier_query": any(
                message.get("content") == _EARLIER_QUERY
                for message in normalized_messages
            ),
            "earlier_answer": any(
                message.get("content") == _EARLIER_ANSWER
                for message in normalized_messages
            ),
        }
        async with state.lock:
            state.provider.record(roles, markers)
        if _is_follow_up_prompt(normalized_messages):
            content = "[]"
        elif _contains_prompt_marker(normalized_messages, _NO_MATCH_QUERY):
            content = "No synthetic evidence was found."
        else:
            content = "Synthetic protein design answer [1]"
        return {
            "id": "chatcmpl-synthetic-knowledge",
            "object": "chat.completion",
            "created": 0,
            "model": payload.get("model", "knowledge-resilience-model"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": dict(_SYNTHETIC_USAGE),
        }

    return application


app = create_app()


def _free_port() -> int:
    """Return an available loopback port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _await_healthy(
    proc: subprocess.Popen[str], base_url: str, logs: BoundedLogTail
) -> None:
    """Wait for loopback health or fail with bounded startup logs."""
    deadline = time.monotonic() + _STARTUP_DEADLINE
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Knowledge upstream exited with code {proc.returncode}; "
                f"captured_log_lines={len(logs.snapshot())}"
            )
        try:
            response = httpx.get(f"{base_url}/healthz", timeout=2.0)
            if response.status_code == 200 and response.json() == {
                "status": "ok"
            }:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError(
        "Knowledge upstream did not become healthy; "
        f"captured_log_lines={len(logs.snapshot())}"
    )


def _require_parent_environment(mode: KnowledgeScenarioMode) -> None:
    """Reject accidental live or non-integration use of this helper."""
    if os.environ.get(_INTEGRATION_ENV) != "1":
        raise RuntimeError("Knowledge upstream requires integration opt-in")
    _validate_mode(mode)


@contextmanager
def boot_knowledge_resilience_upstream(
    mode: KnowledgeScenarioMode,
) -> Generator[KnowledgeUpstream, None, None]:
    """Boot a fresh loopback upstream and terminate it on every exit."""
    _require_parent_environment(mode)
    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env[_INTEGRATION_ENV] = "1"
    env[_SCENARIO_ENV] = mode
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        f"{__name__}:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--log-level",
        "warning",
    ]
    with boot_loopback_process(
        cmd, env, base_url, _await_healthy, _PROCESS
    ) as log_tail:
        yield KnowledgeUpstream(base_url, log_tail)


__all__ = [
    "KnowledgeScenarioMode",
    "KnowledgeUpstream",
    "app",
    "boot_knowledge_resilience_upstream",
    "create_app",
]
