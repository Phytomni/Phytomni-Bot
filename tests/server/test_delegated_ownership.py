# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""File delegation must not grant either party access to the other's runs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx
import pytest
from tests.support.asyncio_helpers import wait_until
from tests.support.resumable_asset_fakes import (
    AssetHttpTestContext,
    ResumableAssetSpec,
    build_resumable_asset,
)
from tests.support.run_registry_fakes import assert_not_found_response

from mcp_server_phytomni.api import app as api_app
from mcp_server_phytomni.api.auth import ApiKeyStore
from mcp_server_phytomni.api.stream_log import (
    RunStreamLog,
    bind_run_stream_log,
    drop_run_stream_log,
)
from mcp_server_phytomni.api.upload_runtime import UploadRuntime
from mcp_server_phytomni.runtime.run_registry import RunRegistry

pytestmark = pytest.mark.server


@dataclass(frozen=True)
class _Review:
    """A paused run and the caller that submitted it."""

    user_id: str
    headers: dict[str, str]
    run_id: str
    surface_id: str


async def _submit_review(
    client: httpx.AsyncClient,
    registry: RunRegistry,
    asset_id: str,
    user_id: str,
    key: str,
    **extra: str,
) -> _Review:
    """Wait for the real owner-scoped pause before testing denials."""
    headers = {"Authorization": f"Bearer {key}"}
    response = await client.post(
        "/v1/agents/review/runs",
        headers=headers,
        json={
            "arguments": {"user_query": "Review this document."},
            "attachments": [{"asset_id": asset_id}],
            **extra,
        },
    )
    assert response.status_code == 200
    run_id = response.json()["run_id"]

    def paused() -> bool:
        record = registry.get_run(run_id, owner=user_id)
        return record is not None and record.status in {
            "input_required",
            "waiting_input",
        }

    await wait_until(paused)
    own = await client.get(f"/v1/runs/{run_id}", headers=headers)
    assert own.status_code == 200
    assert own.json()["status"] == "input_required"
    draft = own.json()["result"]["interrupt"]["draft"]
    return _Review(user_id, headers, run_id, draft["a2ui"]["surface_id"])


async def _assert_foreign_review_hidden(
    client: httpx.AsyncClient,
    headers: dict[str, str],
    foreign: _Review,
) -> None:
    """Even valid approval inputs must not reveal or change a foreign run."""
    run_id = foreign.run_id
    path = f"/v1/runs/{run_id}"
    action = {
        "run_id": run_id,
        "surface_id": foreign.surface_id,
        "widget": "confirm",
        "action_id": "act-confirm",
        "payload": {"accepted": True},
    }
    for suffix in ("", "/logs"):
        response = await client.get(path + suffix, headers=headers)
        assert_not_found_response(response)
        assert run_id not in response.text
    for suffix, body in (
        ("/resume", {"approved": True}),
        ("/a2ui-actions", action),
        ("/cancel", None),
        ("/delivery/retry", None),
    ):
        response = await client.post(path + suffix, headers=headers, json=body)
        assert_not_found_response(response)
        assert run_id not in response.text

    log = RunStreamLog()
    log.append("event: RunFinished\ndata: {}\n\n")
    log.close()
    bind_run_stream_log(run_id, log)
    try:
        stream = await client.get(path + "/stream", headers=headers)
        assert_not_found_response(stream)
    finally:
        drop_run_stream_log(run_id)


def _install_review_asset(context: AssetHttpTestContext, graph: Any) -> str:
    """Use a completed synthetic document and pause at the graph boundary."""
    asset = build_resumable_asset(
        context.tmp_path,
        db_path=context.db_path,
        spec=ResumableAssetSpec(owner="u1"),
    )
    patch = context.monkeypatch
    patch.setattr(
        UploadRuntime, "get_asset_resolver", lambda _: asset.resolver
    )
    patch.setattr(api_app, "_review_stream_app", lambda: graph)
    patch.setattr(
        api_app,
        "_review_initial_state",
        lambda args: {"files": args.obs_file_list},
    )
    return asset.asset_id


@pytest.mark.parametrize("native", [True, False], ids=["native", "expert"])
async def test_research_owner_assertion_requires_delegation(
    api_client: httpx.AsyncClient,
    asset_http_context: AssetHttpTestContext,
    native: bool,
) -> None:
    """Reject an unscoped owner assertion before admitting any work."""
    context = asset_http_context
    registry = RunRegistry(context.db_path)
    caller = ApiKeyStore(str(context.tmp_path / "keys.sqlite")).create(
        user_id="gateway", scopes=["agents"]
    )
    query = "Study this synthetic dataset."
    body: dict[str, Any] = {
        "owner_subject": "u1",
        "attachments": [{"asset_id": "managed-001"}],
    }
    if native:
        path = "/v1/agents/research/runs"
        body["arguments"] = {"user_query": query}
    else:
        path = "/v1/query/route"
        body.update(
            user_query=query,
            forced_tool="InSilicoResearchAgent",
            allowed_tools=["InSilicoResearchAgent"],
        )
    response = await api_client.post(
        path,
        headers={
            "Authorization": f"Bearer {caller.api_key}",
            "Idempotency-Key": "owner-scope",
        },
        json=body,
    )
    assert response.status_code == 403
    assert not registry.list_runs(owner="u1")
    assert not registry.list_runs(owner="gateway")


async def test_shared_asset_does_not_share_review_runs(
    api_client: httpx.AsyncClient,
    asset_http_context: AssetHttpTestContext,
    review_app_factory: Any,
) -> None:
    """The asset owner and delegate share a file but not their runs."""
    context = asset_http_context
    delegate = ApiKeyStore(str(context.tmp_path / "keys.sqlite")).create(
        user_id="gateway", scopes=["agents", "files:delegate"]
    )
    graph = review_app_factory()
    asset_id = _install_review_asset(context, graph)
    registry = RunRegistry(context.db_path)
    owner = await _submit_review(
        api_client, registry, asset_id, "u1", context.api_key
    )
    gateway = await _submit_review(
        api_client,
        registry,
        asset_id,
        "gateway",
        delegate.api_key,
        owner_subject="u1",
    )
    assert graph.calls[0][0]["files"] == graph.calls[1][0]["files"]
    assert len(graph.calls[0][0]["files"]) == 1

    targeted = await api_client.get(
        "/v1/runs?user_id=u1", headers=gateway.headers
    )
    assert targeted.status_code == 403
    assert targeted.json()["error"]["code"] == "forbidden"
    for own, foreign in ((gateway, owner), (owner, gateway)):
        await _assert_foreign_review_hidden(api_client, own.headers, foreign)
        listing = await api_client.get("/v1/runs", headers=own.headers)
        assert listing.status_code == 200
        assert [row["run_id"] for row in listing.json()["data"]] == [
            own.run_id
        ]
        record = registry.get_run(foreign.run_id, owner=foreign.user_id)
        assert record is not None and record.status in {
            "input_required",
            "waiting_input",
        }
        assert not registry.list_a2ui_actions(
            owner=foreign.user_id, run_id=foreign.run_id
        )
