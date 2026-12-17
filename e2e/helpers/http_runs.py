# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Native HTTP submission and report checks for live smoke tests."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import httpx

from .api_server import ApiServer, auth_header, format_sanitized_log_tail
from .assertions import markdown_body
from .polling import (
    HttpRunTerminal,
    TaskState,
    poll_http_run_to_terminal,
    task_state_from_mapping,
)


def deep_genome_http_state(run: HttpRunTerminal, *, task_id: str) -> TaskState:
    """Check the HTTP report and project it for shared terminal assertions."""
    formatted = run.result["formatted"]
    info = formatted["metadata"]["deep_genome"]
    answer = formatted["answer"]
    report = run.result["execution"]["report"]
    return task_state_from_mapping(
        {
            "status": run.status,
            "report_stage": info["stage"],
            "report_completeness": info["completeness"],
            "report_revision": info["revision"],
            "report_updated_at": info["updated_at"],
            "progress": info["progress"],
            "degraded": report["degraded"],
            "final_report": answer if report["state"] == "final" else None,
            "intermediate_report": (
                answer if report["state"] == "intermediate" else None
            ),
        },
        task_id=task_id,
    )


async def post_agent_run(
    client: httpx.AsyncClient,
    server: ApiServer,
    slug: str,
    arguments: Mapping[str, Any],
) -> str:
    """Submit a native run and return its completed formatted answer.

    Used for tools that are not OpenAI-compatible models, currently
    DataAgent (``slug="data"``). Poll accepted runs within this branch
    while the other agents continue concurrently.

    Args:
        client: Bound async HTTP client.
        server: Running API details (for auth).
        slug: Agent slug from ``_AGENT_SLUG_TO_TOOL``.
        arguments: Tool-specific kwargs forwarded as ``{"arguments": ...}``.

    Returns:
        The ``result.formatted.answer`` string from the completed run.

    Raises:
        AssertionError: For an unsuccessful run or malformed envelope.
        TimeoutError: If polling exceeds its deadline.
    """
    headers = auth_header(server)
    response = await client.post(
        f"/v1/agents/{slug}/runs",
        json={"arguments": dict(arguments)},
        headers=headers,
    )
    assert response.status_code in (200, 202), (
        f"run submission returned HTTP {response.status_code}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    body = response.json()
    assert isinstance(body, dict), "run submission was not an object"
    if response.status_code == 202:
        run_id = body.get("run_id")
        assert (
            isinstance(run_id, str)
            and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_id)
            and body.get("id", run_id) == run_id
        ), "invalid run_id in accepted run"
        assert body.get("status") == "running", "invalid accepted run status"
        terminal = await poll_http_run_to_terminal(
            client, run_id, headers=headers
        )
        assert terminal.status == "succeeded", (
            f"run ended: {terminal.status}\n"
            f"server logs:\n{format_sanitized_log_tail(server)}"
        )
        result: object = terminal.result
    else:
        assert body.get("status") == "succeeded", (
            "sync run did not succeed\n"
            f"server logs:\n{format_sanitized_log_tail(server)}"
        )
        result = body.get("result")
    assert isinstance(result, dict), "missing run result"
    formatted = result.get("formatted")
    assert isinstance(formatted, dict), "missing formatted run result"
    answer = formatted.get("answer")
    assert isinstance(answer, str) and answer.strip(), "invalid run answer"
    return answer


_SAFE_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _extract_choices_markdown(body: Mapping[str, Any], *, model: str) -> str:
    """Validate and unwrap ``choices[0].message.content`` as markdown."""
    choices = body.get("choices")
    assert (
        isinstance(choices, list) and choices
    ), f"chat-completions {model} returned empty choices"
    message = choices[0].get("message")
    assert isinstance(
        message, dict
    ), f"chat-completions {model} missing message object"
    content = message.get("content")
    assert (
        isinstance(content, str) and content.strip()
    ), f"chat-completions {model} returned empty content"
    return markdown_body(content)


async def _resume_review_completion(
    client: httpx.AsyncClient,
    server: ApiServer,
    body: Mapping[str, Any],
    headers: dict[str, str],
) -> str:
    """Resume one paused ``phyto-review`` run and return its final answer."""
    interrupt = body.get("interrupt")
    interrupt_thread = (
        interrupt.get("thread_id") if isinstance(interrupt, dict) else None
    )
    thread_id = body.get("run_id") or interrupt_thread
    assert isinstance(thread_id, str) and _SAFE_RUN_ID.fullmatch(
        thread_id
    ), f"phyto-review pause returned invalid thread_id: {thread_id!r}"
    resumed = await client.post(
        f"/v1/runs/{thread_id}/resume",
        json={"approved": True, "edits": ""},
        headers=headers,
    )
    assert resumed.status_code == 200, (
        f"phyto-review resume returned {resumed.status_code}: "
        f"{resumed.text}\nserver logs:\n"
        f"{format_sanitized_log_tail(server)}"
    )
    resumed_body = resumed.json()
    assert isinstance(
        resumed_body, dict
    ), "phyto-review resume returned non-object payload"
    status = resumed_body.get("status")
    assert status in (None, "succeeded"), (
        f"phyto-review resume ended with status={status!r}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    result = resumed_body.get("result")
    assert isinstance(result, dict), "phyto-review resume missing result"
    formatted = result.get("formatted")
    assert isinstance(
        formatted, dict
    ), "phyto-review resume missing formatted payload"
    answer = formatted.get("answer")
    assert (
        isinstance(answer, str) and answer.strip()
    ), "phyto-review resume returned empty answer"
    return markdown_body(answer)


async def complete_chat_completion(
    client: httpx.AsyncClient,
    server: ApiServer,
    *,
    model: str,
    user_query: str,
    allow_review_resume: bool = False,
) -> str:
    """POST ``/v1/chat/completions`` and unwrap the completed markdown body.

    When ``allow_review_resume`` is true and ``model == "phyto-review"``, an
    ``input_required`` approval interrupt is resumed through
    ``POST /v1/runs/{thread_id}/resume``. Non-review models always require an
    immediate ``choices`` payload.
    """
    headers = auth_header(server)
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": model,
            "messages": [{"role": "user", "content": user_query}],
        },
        headers=headers,
    )
    assert response.status_code == 200, (
        f"chat-completions {model} returned {response.status_code}: "
        f"{response.text}\nserver logs:\n{format_sanitized_log_tail(server)}"
    )
    body = response.json()
    assert isinstance(
        body, dict
    ), f"chat-completions {model} returned non-object payload"
    if "choices" in body:
        return _extract_choices_markdown(body, model=model)
    if (
        allow_review_resume
        and model == "phyto-review"
        and body.get("status") == "input_required"
    ):
        return await _resume_review_completion(client, server, body, headers)
    raise AssertionError(
        f"chat-completions {model} missing choices payload; "
        f"status={body.get('status')!r}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
