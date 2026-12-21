# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Review must never echo delegated asset references across approval."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from tests.support.asyncio_helpers import wait_until
from tests.support.http_fakes import open_asgi_client
from tests.support.resumable_asset_fakes import (
    AssetHttpTestContext,
    install_dataset_and_document_assets,
)

from mcp_server_phytomni.agents.review.state import (
    DeepResearchInput,
    DeepResearchOutput,
    DeepResearchState,
)
from mcp_server_phytomni.api import app
from mcp_server_phytomni.api.auth import ApiKeyStore
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.server


def _install_review(monkeypatch: pytest.MonkeyPatch, pause: bool) -> None:
    """Echo private inputs through the real Review graph output schema."""

    async def report(state: DeepResearchState) -> dict[str, Any]:
        text = "Review: " + " | ".join(state["obs_file_list"])
        if pause:
            decision = interrupt({"draft": text})
            if not decision["approved"]:
                interrupt({"draft": "Revision: " + text})
        message = {"content": text, "doc_list": [], "follow_up_questions": []}
        return {"final_response": {"choices": [{"message": message}]}}

    graph = StateGraph(
        DeepResearchState,
        input_schema=DeepResearchInput,
        output_schema=DeepResearchOutput,
    )
    graph.add_node("report", report)
    graph.add_edge(START, "report")
    graph.add_edge("report", END)
    compiled = graph.compile(checkpointer=MemorySaver())
    monkeypatch.setattr(app, "_review_stream_app", lambda: compiled)
    monkeypatch.setattr(
        app,
        "_review_initial_state",
        lambda args: {"obs_file_list": args.obs_file_list},
    )


def _interrupt_of(body: dict[str, Any]) -> dict[str, Any]:
    """Read the Review interrupt from direct or polled /v1/runs payloads."""
    interrupt_value = body.get("interrupt")
    if isinstance(interrupt_value, dict):
        return interrupt_value
    return body["result"]["interrupt"]


async def _resume(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    body: dict[str, Any],
    route: str,
    approved: bool,
) -> httpx.Response:
    """Submit the same decision through either public approval route."""
    run_id = body["run_id"]
    payload: dict[str, Any] = {"approved": approved}
    if route == "a2ui-actions":
        surface = _interrupt_of(body)["draft"]["a2ui"]
        payload = {
            "run_id": run_id,
            "surface_id": surface["surface_id"],
            "widget": "confirm",
            "action_id": "act-1",
            "payload": {"accepted": approved},
        }
    return await client.post(
        f"/v1/runs/{run_id}/{route}", headers=headers, json=payload
    )


@dataclass(frozen=True)
class _DelegatedReview:
    """Gateway caller and synthetic owner-scoped files for one request."""

    client: httpx.AsyncClient
    headers: dict[str, str]
    attachments: list[dict[str, str]]
    references: list[str]


@pytest.fixture(name="review_client")
async def _review_client(
    asset_http_context: AssetHttpTestContext,
    outbound_runtime: Any,
) -> AsyncIterator[_DelegatedReview]:
    """Bind the synthetic resolver before the app captures it."""
    del outbound_runtime
    ctx = asset_http_context
    resolver, dataset, document = install_dataset_and_document_assets(ctx)
    attachments = [{"asset_id": dataset}, {"asset_id": document}]
    bundle = resolver.resolve_bundle(attachments, "u1")
    key = ApiKeyStore(str(ctx.tmp_path / "keys.sqlite")).create(
        user_id="gateway", scopes=["agents", "files:delegate"]
    )
    async with open_asgi_client(
        asset_http_context.monkeypatch,
        app.create_app(),
        base_url="http://api.review.test",
    ) as client:
        yield _DelegatedReview(
            client=client,
            headers={"Authorization": f"Bearer {key.api_key}"},
            attachments=attachments,
            references=[asset.reference for asset in bundle.assets],
        )


async def _start(
    client: httpx.AsyncClient,
    ctx: AssetHttpTestContext,
    headers: dict[str, str],
    attachments: list[dict[str, str]],
    route: str,
) -> httpx.Response:
    """Send delegated files to Review and wait for background settlement."""
    params: dict[str, Any] = {
        "attachments": attachments,
        "owner_subject": "u1",
    }
    if route == "expert":
        path = "/v1/query/route"
        params.update(
            user_query="Review.",
            forced_tool="ReviewAgent",
            allowed_tools=["ReviewAgent"],
        )
    else:
        path = "/v1/agents/review/runs"
        params.update(arguments={"user_query": "Review."}, debug=True)
    response = await client.post(path, headers=headers, json=params)
    if response.status_code == 202:
        run_id = response.json()["run_id"]

        def settled() -> bool:
            record = RunRegistry(ctx.db_path).get_run(run_id, owner="gateway")
            return record is not None and record.status != "running"

        await wait_until(settled)
        response = await client.get(f"/v1/runs/{run_id}", headers=headers)
    assert response.status_code == 200, response.text
    return response


async def _assert_storage(
    client: httpx.AsyncClient,
    ctx: AssetHttpTestContext,
    headers: dict[str, str],
    response: httpx.Response,
    references: list[str],
) -> None:
    """Check owner-scoped persistence and the public read projection."""
    body = response.json()
    run_id = body["run_id"]
    registry = RunRegistry(ctx.db_path)
    record = registry.get_run(run_id, owner="gateway")
    assert record is not None
    assert registry.get_run(run_id, owner="u1") is None
    url = f"/v1/runs/{run_id}"
    stored = await client.get(url, headers=headers)
    assert stored.status_code == 200
    assert stored.json()["status"] == body["status"]
    if body["status"] == "input_required":
        assert stored.json()["result"]["interrupt"] == _interrupt_of(body)
    for reference in references:
        assert reference not in response.text
        assert reference not in json.dumps(record.result)
        assert reference not in stored.text
    denied = await client.get(
        url, headers={"Authorization": f"Bearer {ctx.api_key}"}
    )
    assert denied.status_code == 404


@pytest.mark.parametrize(
    ("route", "approved"),
    [
        ("native", False),
        ("native", True),
        ("expert", False),
        ("expert", True),
        ("resume", False),
        ("resume", True),
        ("a2ui-actions", False),
        ("a2ui-actions", True),
    ],
)
async def test_delegated_review_redacts_private_references(
    review_client: _DelegatedReview,
    asset_http_context: AssetHttpTestContext,
    route: str,
    approved: bool,
) -> None:
    """Redact drafts, revised drafts and answers without changing owners."""
    client = review_client.client
    headers = review_client.headers
    resume = route in {"resume", "a2ui-actions"}
    _install_review(
        asset_http_context.monkeypatch, pause=resume or not approved
    )
    response = await _start(
        client, asset_http_context, headers, review_client.attachments, route
    )
    if resume:
        previous = _interrupt_of(response.json())["draft"]["a2ui"]
        response = await _resume(
            client, headers, response.json(), route, approved
        )
        assert response.status_code == 200, response.text
        if not approved:
            revised = _interrupt_of(response.json())["draft"]
            assert revised["summary"].startswith("Revision: ")
            assert revised["a2ui"]["surface_id"] != previous["surface_id"]
    body = response.json()
    assert body["status"] == ("succeeded" if approved else "input_required")
    safe = "Review: <redacted-attachment> | <redacted-attachment>"
    if approved:
        assert safe in body["result"]["formatted"]["answer"]
    else:
        interrupt_body = _interrupt_of(body)
        draft = interrupt_body["draft"]
        assert safe in draft["summary"]
        assert safe in draft["a2ui"]["props"]["body"]
        assert interrupt_body["thread_id"] == body["run_id"]
    await _assert_storage(
        client,
        asset_http_context,
        headers,
        response,
        review_client.references,
    )


@pytest.mark.parametrize("route", ["resume", "a2ui-actions"])
async def test_review_approval_redacts_previously_stored_card(
    review_client: _DelegatedReview,
    asset_http_context: AssetHttpTestContext,
    route: str,
) -> None:
    """Approval must not copy a private path from a previously saved card."""
    _install_review(asset_http_context.monkeypatch, pause=True)
    client = review_client.client
    headers = review_client.headers
    paused = await _start(
        client,
        asset_http_context,
        headers,
        review_client.attachments,
        "native",
    )
    body = paused.json()
    interrupt_body = _interrupt_of(body)
    surface = interrupt_body["draft"]["a2ui"]
    surface["props"]["body"] = "Earlier: " + review_client.references[0]
    with sqlite_transaction(asset_http_context.db_path) as connection:
        updated = connection.execute(
            "UPDATE runs SET result_json = ? WHERE run_id = ? "
            "AND user_id = ?",
            (
                json.dumps(
                    {"interrupt": interrupt_body, "status": "input_required"}
                ),
                body["run_id"],
                "gateway",
            ),
        )
        assert updated.rowcount == 1

    response = await _resume(client, headers, body, route, True)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["a2ui"]["props"]["body"] == "Earlier: <redacted-attachment>"
    assert review_client.references[0] not in response.text


@pytest.mark.parametrize("pause", [True, False])
async def test_streaming_review_redacts_persisted_run_record(
    review_client: _DelegatedReview,
    asset_http_context: AssetHttpTestContext,
    pause: bool,
) -> None:
    """Streaming Review must also redact persisted RunRegistry records."""
    _install_review(asset_http_context.monkeypatch, pause=pause)
    response = await review_client.client.post(
        "/v1/chat/completions",
        headers=review_client.headers,
        json={
            "model": "phyto-review",
            "stream": True,
            "messages": [{"role": "user", "content": "Review."}],
            "attachments": review_client.attachments,
            "owner_subject": "u1",
        },
    )
    assert response.status_code == 200, response.text
    match = re.search(r'"run_id"\s*:\s*"([^"]+)"', response.text)
    assert match is not None, response.text
    run_id = match.group(1)
    registry = RunRegistry(asset_http_context.db_path)
    record = registry.get_run(run_id, owner="gateway")
    assert record is not None
    stored = await review_client.client.get(
        f"/v1/runs/{run_id}", headers=review_client.headers
    )
    assert stored.status_code == 200, stored.text
    for reference in review_client.references:
        assert reference not in response.text
        assert reference not in json.dumps(record.result)
        assert reference not in stored.text
