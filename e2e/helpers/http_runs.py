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

from .api_server import ApiServer, auth_header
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
    assert response.status_code in (
        200,
        202,
    ), f"run submission returned HTTP {response.status_code}"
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
        assert terminal.status == "succeeded", f"run ended: {terminal.status}"
        result: object = terminal.result
    else:
        assert body.get("status") == "succeeded", "sync run did not succeed"
        result = body.get("result")
    assert isinstance(result, dict), "missing run result"
    formatted = result.get("formatted")
    assert isinstance(formatted, dict), "missing formatted run result"
    answer = formatted.get("answer")
    assert isinstance(answer, str) and answer.strip(), "invalid run answer"
    return answer
