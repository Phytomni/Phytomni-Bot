# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""OpenAI-compatible chat mapping helpers.

Defines model lookup, chat-turn splitting, completion envelope shaping,
and SSE chunk shaping. The shapers keep OpenAI canonical fields in
place while attaching Phytomni formatted and raw payloads where the API
contract expects them.
"""

from __future__ import annotations

import json
import time
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Callable,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from typing import Any, Literal, cast

from ..mcp.result_formatting import AguiEvent
from ..public_agent_catalog import PUBLIC_AGENT_CATALOG, model_to_tool
from ..runtime.conversation_context.models import (
    MAX_CONTEXT_ITEMS,
    MAX_CONTEXT_TEXT_CHARS,
)
from ..storage.path_policy import IdFactory
from .agent_capabilities import (
    get_agent_slug_for_tool,
    get_attachment_capability,
)

__all__ = [
    "ChatTurnInput",
    "ClassifiedStreamFrame",
    "MODEL_TO_TOOL",
    "StreamFrameKind",
    "classify_agui_event",
    "classify_sse_frame",
    "split_chat_messages",
    "to_chat_completion",
    "to_chat_completion_chunks",
    "tool_accepts_obs",
    "tool_accepts_resolve_gene_id",
    "tool_accepts_resolve_to_id",
    "tool_accepts_stream",
    "tool_for_model",
]

StreamFrameKind = Literal[
    "heartbeat",
    "control",
    "meaningful_text",
    "terminal_success",
    "terminal_error",
    "done",
]

_HEARTBEAT_EVENT_NAMES = frozenset({"Heartbeat", "KeepAlive"})
_HEARTBEAT_CUSTOM_NAMES = frozenset(
    {"heartbeat", "keepalive", "phyto.heartbeat"}
)


@dataclass(frozen=True, slots=True)
class ClassifiedStreamFrame:
    """Protocol-level classification of one streamed SSE or AG-UI frame."""

    kind: StreamFrameKind
    event_name: str | None = None
    content: str = ""
    reasoning_content: str = ""
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ChatTurnInput:
    """Current user query plus bounded private generation history."""

    current_query: str
    conversation_messages: tuple[dict[str, str], ...]


# Chat-like agents exposed through /v1/chat/completions.
MODEL_TO_TOOL = model_to_tool()

# Tools that support HTTP-side resolve_gene_id LLM preprocessing.
# DeepGenome / DigitalDesign share BriefGene's canonical gene id
# namespace and therefore reuse the same resolver-flag wiring.
_RESOLVE_GENE_ID_CAPABLE_TOOLS = {
    "BriefGeneAgent",
    "DeepGenomeAgent",
    "DigitalDesignAgent",
}

# Tools that support HTTP-side resolve_to_id LLM preprocessing.
# GeneNetwork takes a Trait Ontology id (e.g. ``TO:0000207``) whose
# closed-set catalog ships at ``config/to_ontology.json``; the
# resolver injects that catalog into the LLM prompt and validates
# the proposed id against it before returning.
_RESOLVE_TO_ID_CAPABLE_TOOLS = {"GeneNetworkAgent"}

# Tools that support SSE streaming via ``invoke_tool_streamed``.
# ChatAgent token-streams provider deltas; KnowledgeAgent / ReviewAgent
# / BriefGeneAgent drive their compiled graphs through the
# ``_stream_graph_agent`` primitive, emitting stage ``StepStarted``
# frames then a one-shot terminal answer + citations. DataAgent stays
# out of this set: it carries no chat-completions model alias and thus
# no SSE entry point. Keep this set aligned with the seam's
# implemented branches — adding a model here without also wiring its
# streaming primitive in ``invoke_tool_streamed`` would surface as a
# 500 (``NotImplementedError``) at request time.
_STREAM_CAPABLE_TOOLS = {
    item.tool for item in PUBLIC_AGENT_CATALOG if "streaming" in item.modes
}


def tool_for_model(model: str) -> str | None:
    """Return the MCP tool name for an OpenAI-style model id."""
    return MODEL_TO_TOOL.get(model)


def tool_accepts_obs(tool_name: str) -> bool:
    """Return True when the tool's schema accepts obs_file_list."""
    slug = get_agent_slug_for_tool(tool_name)
    if slug is None:
        return False
    return get_attachment_capability(slug).document_context is not None


def tool_accepts_resolve_gene_id(tool_name: str) -> bool:
    """Return True when the tool supports resolve_gene_id preprocessing."""
    return tool_name in _RESOLVE_GENE_ID_CAPABLE_TOOLS


def tool_accepts_resolve_to_id(tool_name: str) -> bool:
    """Return True when the tool supports resolve_to_id preprocessing."""
    return tool_name in _RESOLVE_TO_ID_CAPABLE_TOOLS


def tool_accepts_stream(tool_name: str) -> bool:
    """Return True when the tool supports SSE streaming.

    Used by the ``/v1/chat/completions`` route to gate ``stream=true``
    before calling :func:`invoke_tool_streamed`; a False return yields
    a clean per-model 400 instead of relying on the seam's
    ``NotImplementedError`` to surface deep in the stack.
    """
    return tool_name in _STREAM_CAPABLE_TOOLS


def split_chat_messages(messages: Sequence[Any]) -> ChatTurnInput:
    """Split the final user query from bounded generation history."""
    msgs = list(messages)
    if not msgs:
        raise ValueError("messages must end with a non-blank user message")
    final = msgs[-1]
    current_query = getattr(final, "content", None)
    if (
        getattr(final, "role", None) != "user"
        or not isinstance(current_query, str)
        or not current_query.strip()
    ):
        raise ValueError("messages must end with a non-blank user message")

    history = []
    for message in msgs[:-1]:
        role = getattr(message, "role", None)
        content = getattr(message, "content", None)
        if (
            role not in {"user", "assistant"}
            or not isinstance(content, str)
            or not content.strip()
        ):
            continue
        history.append(
            {"role": role, "content": content[:MAX_CONTEXT_TEXT_CHARS]}
        )
    return ChatTurnInput(
        current_query=current_query,
        conversation_messages=tuple(history[-MAX_CONTEXT_ITEMS:]),
    )


def to_chat_completion(
    formatted: Mapping[str, Any],
    raw: Any,
    model: str,
    execution: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Shape an envelope into an OpenAI ChatCompletion + envelope dict.

    When ``raw`` already looks like a ChatCompletion (has ``choices``),
    its provider-returned fields (``usage`` / ``system_fingerprint`` /
    ``finish_reason`` / per-choice ``reasoning_content`` /
    ``tool_calls`` / ``refusal`` / unknown extensions) survive at the
    top level. Otherwise a single assistant message is synthesized from
    ``formatted["answer"]``. Both branches attach the full
    ``formatted`` and ``raw`` blocks at the top level so clients can
    pick the display view or the full sanitized payload. When supplied,
    the canonical ``execution`` projection is attached beside them.

    Args:
        formatted: ``asdict(FormattedToolResult)`` carrying the
            normalized display fields.
        raw: Sanitized handler payload returned by the agent path.
        model: The requested model id, echoed back.
        execution: Optional canonical operational projection.

    Returns:
        A JSON-serializable ChatCompletion-shaped dict with top-level
        ``formatted`` and ``raw`` envelope blocks.
    """
    base: dict[str, Any] = {
        "id": IdFactory().new_id("chatcmpl"),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
    }
    if isinstance(raw, dict) and raw.get("choices"):
        completion = {**raw, **base, "model": model}
        if raw.get("id"):
            completion["id"] = raw["id"]
    else:
        content = ""
        if isinstance(formatted, Mapping):
            content = str(formatted.get("answer") or "")
        completion = {
            **base,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
        }
    completion["formatted"] = (
        dict(formatted) if isinstance(formatted, Mapping) else formatted
    )
    if execution is not None:
        completion["execution"] = dict(execution)
    completion["raw"] = raw
    return completion


def _classify_custom_agui_event(
    event_type: str, data: Mapping[str, Any]
) -> ClassifiedStreamFrame:
    """Classify a ``Custom`` AG-UI frame."""
    custom_name = data.get("name")
    is_heartbeat = (
        isinstance(custom_name, str)
        and custom_name.strip().lower() in _HEARTBEAT_CUSTOM_NAMES
    )
    return ClassifiedStreamFrame(
        kind="heartbeat" if is_heartbeat else "control",
        event_name=event_type,
    )


def classify_agui_event(event: AguiEvent) -> ClassifiedStreamFrame:
    """Classify an AG-UI event into heartbeat, control, text, or terminal."""
    event_type = event.type
    data = event.data
    if event_type in _HEARTBEAT_EVENT_NAMES:
        return ClassifiedStreamFrame(kind="heartbeat", event_name=event_type)
    if event_type == "Custom":
        return _classify_custom_agui_event(event_type, data)
    if event_type == "TextMessageContent":
        delta = data.get("delta")
        text = delta if isinstance(delta, str) else ""
        return ClassifiedStreamFrame(
            kind="meaningful_text" if text.strip() else "heartbeat",
            event_name=event_type,
            content=text if text.strip() else "",
        )
    if event_type == "RunFinished":
        return ClassifiedStreamFrame(
            kind="terminal_success", event_name=event_type
        )
    if event_type == "RunError":
        detail = data.get("message") or data.get("code") or "run_error"
        return ClassifiedStreamFrame(
            kind="terminal_error", event_name=event_type, error=str(detail)
        )
    return ClassifiedStreamFrame(kind="control", event_name=event_type)


def _classify_openai_choices(
    event_name: str | None,
    payload: Mapping[str, Any],
) -> ClassifiedStreamFrame:
    """Classify an OpenAI-shaped SSE payload with a ``choices`` field."""
    choices = payload.get("choices")
    if choices is None or choices == []:
        if (
            payload.get("heartbeat") is True
            or payload.get("keepalive") is True
        ):
            return ClassifiedStreamFrame(
                kind="heartbeat", event_name=event_name
            )
        return ClassifiedStreamFrame(kind="control", event_name=event_name)
    if not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise ValueError("SSE choices must contain an object")
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        raise ValueError("SSE choice delta must be an object")
    raw_reasoning = delta.get("reasoning_content")
    raw_content = delta.get("content")
    reasoning = raw_reasoning if isinstance(raw_reasoning, str) else ""
    content = raw_content if isinstance(raw_content, str) else ""
    if reasoning.strip() or content.strip():
        return ClassifiedStreamFrame(
            kind="meaningful_text",
            event_name=event_name,
            content=content,
            reasoning_content=reasoning,
        )
    if delta.get("heartbeat") is True or delta.get("keepalive") is True:
        return ClassifiedStreamFrame(kind="heartbeat", event_name=event_name)
    if not delta:
        return ClassifiedStreamFrame(kind="heartbeat", event_name=event_name)
    return ClassifiedStreamFrame(
        kind="control",
        event_name=event_name,
        content=content,
        reasoning_content=reasoning,
    )


def classify_sse_frame(
    event_name: str | None,
    data: str,
) -> ClassifiedStreamFrame:
    """Classify one SSE frame across OpenAI and AG-UI wire protocols.

    Protocol control frames (``RunStarted``, ``StepStarted``,
    ``TextMessageStart``, ``TextMessageEnd``, usage-only frames, role-only
    headers) and keepalive heartbeats never produce ``meaningful_text``.

    Args:
        event_name: Optional SSE ``event:`` header name.
        data: Joined SSE ``data:`` payload string.

    Returns:
        A :class:`ClassifiedStreamFrame` separating heartbeats, control
        frames, meaningful text, and terminal frames.

    Raises:
        ValueError: When ``data`` is malformed JSON or violates OpenAI choice
            or delta object structure.
    """
    if data.strip() == "[DONE]":
        return ClassifiedStreamFrame(kind="done", event_name=event_name)
    if event_name is None and data.lstrip().startswith(":"):
        return ClassifiedStreamFrame(kind="heartbeat", event_name="comment")
    try:
        payload = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ValueError("malformed SSE JSON") from exc
    if not isinstance(payload, dict):
        raise ValueError("SSE JSON must be an object")
    raw_type = payload.get("type")
    resolved_type = (
        event_name
        if event_name is not None
        else (raw_type if isinstance(raw_type, str) else None)
    )
    if "choices" in payload:
        return _classify_openai_choices(event_name, payload)
    if resolved_type is not None:
        return classify_agui_event(AguiEvent(type=resolved_type, data=payload))
    if payload.get("heartbeat") is True or payload.get("keepalive") is True:
        return ClassifiedStreamFrame(kind="heartbeat", event_name=event_name)
    return ClassifiedStreamFrame(kind="control", event_name=event_name)


async def to_chat_completion_chunks(
    stream: AsyncIterator[AguiEvent], model: str
) -> AsyncIterator[str]:
    """Shape an ``AguiEvent`` stream into AG-UI SSE frames.

    Each upstream event becomes one ``event: <Type>\\n`` line followed
    by a ``data: {...}\\n\\n`` line carrying the event's JSON payload.
    After the upstream iterator drains, a final ``data: [DONE]\\n\\n``
    signals stream end so clients close their EventSource without
    timing out.

    AG-UI frames do not carry an OpenAI ``model`` field — the
    requested model id is not echoed onto any frame, per spec §3.2.
    ``model`` stays a parameter because callers pass it uniformly
    alongside the non-streaming shaper, but this shaper does not
    project it anywhere.

    The event's ``data`` mapping already embeds a redundant ``"type"``
    key (see :class:`AguiEvent`), so clients can parse the event kind
    without relying on the ``event:`` line.

    Args:
        stream: Async iterator of ``AguiEvent`` produced by
            ``invoke_tool_streamed``.
        model: The requested model id; unused by AG-UI framing but
            kept in the signature for parity with ``to_chat_completion``.

    Yields:
        One ``event: <Type>\\ndata: {...}\\n\\n`` frame per upstream
        event, then a terminal ``data: [DONE]\\n\\n``.
    """
    del model
    try:
        async for event in stream:
            payload = _serialize_agui_payload(event)
            yield (
                f"event: {event.type}\n"
                f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            )
    finally:
        await _close_async_iterator(stream)
    yield "data: [DONE]\n\n"


def _serialize_agui_payload(event: AguiEvent) -> dict[str, Any]:
    """Copy one AG-UI payload without filtering unknown custom events."""
    return dict(event.data)


async def _close_async_iterator(stream: AsyncIterator[AguiEvent]) -> None:
    """Propagate consumer shutdown into upstream async generators."""
    closer = getattr(stream, "aclose", None)
    if callable(closer):
        await cast(Callable[[], Awaitable[None]], closer)()
