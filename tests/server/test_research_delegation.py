# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Delegated Research inputs must never transfer ownership of a run."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, create_autospec
from unittest.mock import patch as mock_patch

import httpx
import pytest
from tests.support.http_fakes import (
    build_instant_chat_context_envelope,
    open_asgi_client,
)
from tests.support.resumable_asset_fakes import (
    AssetHttpTestContext,
    ResumableAssetHarness,
    ResumableAssetSpec,
    build_resumable_asset,
)
from tests.support.run_registry_fakes import assert_not_found_response

from mcp_server_phytomni.agents.expert import ToolSelection
from mcp_server_phytomni.agents.research.input_contracts import (
    research_input_failure,
)
from mcp_server_phytomni.api import agent_runs, app, research_root
from mcp_server_phytomni.api.app import create_app
from mcp_server_phytomni.api.auth import ApiKeyStore
from mcp_server_phytomni.api.research_input import ResearchAdmissionRequest
from mcp_server_phytomni.api.routes import expert_context
from mcp_server_phytomni.api.upload_runtime import UploadRuntime
from mcp_server_phytomni.runtime.research_input_store import ResearchInputStore
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.storage.research_objects import (
    ResearchObjectMetadataPort,
)

pytestmark = pytest.mark.server

_TOOL = "InSilicoResearchAgent"
_QUERY = "Study this synthetic input."
_NATIVE = "/v1/agents/research/runs"
_EXPERT = "/v1/query/route"


@dataclass(frozen=True)
class _Case:
    """An isolated caller, file owner, and captured worker boundary."""

    asset: ResumableAssetHarness
    gateway: dict[str, str]
    direct: dict[str, str]
    registry: RunRegistry
    launches: list[ResearchAdmissionRequest]


@pytest.fixture(name="case")
def _case(asset_http_context: AssetHttpTestContext) -> _Case:
    """Bind the test asset resolver before the HTTP app captures it."""
    context = asset_http_context
    patch = context.monkeypatch
    asset = build_resumable_asset(
        context.tmp_path,
        db_path=context.db_path,
        spec=ResumableAssetSpec(owner="u1"),
    )
    gateway = ApiKeyStore(str(context.tmp_path / "keys.sqlite")).create(
        user_id="gateway", scopes=["agents", "files:delegate"]
    )
    launches: list[ResearchAdmissionRequest] = []

    async def capture(
        _request: Any, _outcome: Any, admission: ResearchAdmissionRequest
    ) -> bool:
        launches.append(admission)
        return True

    patch.setattr(
        UploadRuntime, "get_asset_resolver", lambda _: asset.resolver
    )
    patch.setattr(agent_runs, "launch_research_input_worker", capture)
    patch.setattr(
        agent_runs,
        "research_input_runtime_capability",
        lambda *_: SimpleNamespace(ready=True),
    )
    return _Case(
        asset,
        {"Authorization": f"Bearer {gateway.api_key}"},
        {"Authorization": f"Bearer {context.api_key}"},
        RunRegistry(context.db_path),
        launches,
    )


@pytest.fixture(name="api_client")
async def _research_client(
    monkeypatch: pytest.MonkeyPatch, outbound_runtime: Any, case: _Case
) -> AsyncIterator[httpx.AsyncClient]:
    """Create the app after binding the synthetic store and resolver."""
    del outbound_runtime, case
    async with open_asgi_client(
        monkeypatch, create_app(), base_url="http://api.test"
    ) as client:
        yield client


def _request(route: str, asset_id: str) -> tuple[str, dict[str, Any]]:
    """Present the same document to each Research HTTP entry point."""
    body: dict[str, Any] = {
        "owner_subject": "u1",
        "attachments": [{"asset_id": asset_id}],
    }
    if "context" in route:
        conversation = build_instant_chat_context_envelope("21")
        conversation["history_delta"][0]["content"] = _QUERY
        conversation.update(
            mode="expert",
            requested_agent_id=_TOOL,
            allowed_agent_ids=[_TOOL],
            current_message={"content": _QUERY, "locale": "en-US"},
        )
        body["conversation"] = conversation
    if route.startswith("native"):
        return _NATIVE, {**body, "arguments": {"user_query": _QUERY}}
    body.update(user_query=_QUERY, forced_tool=_TOOL, allowed_tools=[_TOOL])
    return _EXPERT, body


@pytest.mark.parametrize("route", ["native", "expert"])
@pytest.mark.parametrize(
    ("key", "status"),
    [(None, 400), ("", 400), ("not valid", 422), ("a" * 256, 422)],
)
async def test_invalid_key_stops_before_research_reservation(
    api_client: httpx.AsyncClient,
    case: _Case,
    route: str,
    key: str | None,
    status: int,
) -> None:
    """The two non-conversation routes share the same admission boundary."""
    path, body = _request(route, case.asset.asset_id)
    headers = dict(case.gateway)
    if key is not None:
        headers["Idempotency-Key"] = key
    response = await api_client.post(path, headers=headers, json=body)
    assert response.status_code == status
    assert response.json()["error"]["code"] == (
        "research_idempotency_key_required"
    )
    assert not case.registry.list_runs(owner="gateway")
    assert not case.registry.list_runs(owner="u1")
    assert not case.launches


@pytest.mark.parametrize(
    "route", ["native", "expert", "native-context", "expert-context"]
)
async def test_delegated_run_is_caller_owned(
    api_client: httpx.AsyncClient, case: _Case, route: str
) -> None:
    """Only the submitting principal can read, replay and cancel the run."""
    path, body = _request(route, case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "delegate"}
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 202, first.text
    run_id = first.json()["run_id"]
    assert len(case.launches) == 1
    assert case.launches[0].owner == "gateway"
    assert case.registry.get_run(run_id, owner="gateway") is not None
    assert not case.registry.list_runs(owner="u1")
    replay = await api_client.post(path, headers=headers, json=body)
    assert replay.status_code == 202
    assert replay.json()["run_id"] == run_id
    assert len(case.launches) == 1
    run = f"/v1/runs/{run_id}"
    assert (await api_client.get(run, headers=case.gateway)).status_code == 200
    assert_not_found_response(await api_client.get(run, headers=case.direct))
    for action, data in (("cancel", None), ("resume", {"approved": True})):
        denied = await api_client.post(
            f"{run}/{action}", headers=case.direct, json=data
        )
        assert_not_found_response(denied)
        assert run_id not in denied.text
    cancelled = await api_client.post(f"{run}/cancel", headers=case.gateway)
    assert cancelled.status_code == 200


@pytest.mark.parametrize("route", ["native", "expert"])
async def test_shared_asset_and_key_do_not_share_runs(
    api_client: httpx.AsyncClient, case: _Case, route: str
) -> None:
    """Concurrent delegates and direct users have separate replay keys."""
    path, delegated = _request(route, case.asset.asset_id)
    direct = delegated.copy()
    del direct["owner_subject"]
    key = {"Idempotency-Key": "same-key"}

    async def submit(headers: dict[str, str], body: dict[str, Any]) -> str:
        response = await api_client.post(
            path, headers={**headers, **key}, json=body
        )
        assert response.status_code == 202, response.text
        return str(response.json()["run_id"])

    first, duplicate, independent = await asyncio.gather(
        submit(case.gateway, delegated),
        submit(case.gateway, delegated),
        submit(case.direct, direct),
    )
    assert first == duplicate
    assert first != independent
    assert sorted(item.owner for item in case.launches) == ["gateway", "u1"]
    assert case.registry.get_run(first, owner="u1") is None
    assert case.registry.get_run(independent, owner="gateway") is None


async def test_worker_rechecks_document_under_asset_owner(
    api_client: httpx.AsyncClient,
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Revalidate the document after the submitting request has exited."""
    path, body = _request("native", case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "worker-check"}
    response = await api_client.post(path, headers=headers, json=body)
    assert response.status_code == 202
    (admission,) = case.launches
    assert admission.owner == "gateway"
    monkeypatch.setattr(
        research_root,
        "ServerConfig",
        lambda: SimpleNamespace(BUCKET_NAME="resolver-bucket"),
    )
    factory = research_root.build_default_research_root_request_factory(
        metadata_port=create_autospec(ResearchObjectMetadataPort),
        asset_resolver_factory=lambda: case.asset.resolver,
    )
    request = factory(admission)
    assert request.dependencies.build_inventory is not None
    assert request.dependencies.revalidate_inventory is not None
    inventory = await request.dependencies.build_inventory(request)
    refreshed = await request.dependencies.revalidate_inventory(
        request._replace(inventory_request=inventory)
    )
    assert refreshed == inventory


@pytest.mark.parametrize("late_replay", [True, False])
@pytest.mark.parametrize("with_header", [True, False])
async def test_context_replay_denies_file_owner(
    api_client: httpx.AsyncClient,
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    with_header: bool,
    late_replay: bool,
) -> None:
    """A cached proposal is not proof of access to the run it contains."""
    path, body = _request("expert-context", case.asset.asset_id)
    first = await api_client.post(path, headers=case.gateway, json=body)
    assert first.status_code == 202
    run_id = first.json()["run_id"]
    del body["owner_subject"]
    headers = case.direct.copy()
    if with_header:
        headers["Idempotency-Key"] = "foreign-alias"
    with monkeypatch.context() as patch:
        if late_replay:
            # Another request staged the turn after the first lookup.
            patch.setattr(
                expert_context,
                "inspect_context_replay",
                AsyncMock(return_value=None),
            )
        denied = await api_client.post(path, headers=headers, json=body)
    assert denied.status_code == 404
    assert run_id not in denied.text
    replay = await api_client.post(
        path,
        headers={**case.gateway, "Idempotency-Key": "caller-alias"},
        json={**body, "owner_subject": "u1"},
    )
    assert replay.status_code == 202
    assert replay.json()["run_id"] == run_id
    assert len(case.launches) == 1


@pytest.mark.parametrize("route", ["native", "expert", "expert-context"])
async def test_replay_cannot_change_asset_authority(
    api_client: httpx.AsyncClient, case: _Case, route: str
) -> None:
    """A new file authority is a different request, even for one caller."""
    path, body = _request(route, case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "bound-subject"}
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 202
    changed = await api_client.post(
        path, headers=headers, json={**body, "owner_subject": "other"}
    )
    assert changed.status_code == 409
    assert changed.json()["error"]["code"] == "research_idempotency_conflict"
    assert first.json()["run_id"] not in changed.text
    (original,) = case.registry.list_runs(owner="gateway")
    assert original.spec.run_id == first.json()["run_id"]
    assert not case.registry.list_runs(owner="u1")
    assert not case.registry.list_runs(owner="other")
    assert len(case.launches) == 1


@pytest.mark.parametrize("unavailable", [False, True])
async def test_expert_replay_skips_asset_lookup(
    api_client: httpx.AsyncClient, case: _Case, unavailable: bool
) -> None:
    """An admitted request no longer depends on the file's lifetime."""
    path, body = _request("expert", case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "exact"}
    first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 202
    registry = case.asset.resolver.registry
    with mock_patch.object(
        registry, "get_asset", wraps=registry.get_asset
    ) as read:
        if unavailable:
            read.return_value = None
        replay = await api_client.post(path, headers=headers, json=body)
    assert replay.status_code == 202
    assert replay.json() == first.json()
    assert len(case.launches) == 1
    read.assert_not_called()


@pytest.mark.parametrize("route", ["native", "instant"])
async def test_other_context_routes_do_not_return_research_replays(
    api_client: httpx.AsyncClient, case: _Case, route: str
) -> None:
    """Only Research can authorize the stored Research result."""
    path, body = _request("expert-context", case.asset.asset_id)
    first = await api_client.post(path, headers=case.gateway, json=body)
    assert first.status_code == 202
    conversation = body["conversation"]
    if route == "native":
        path = "/v1/agents/knowledge/runs"
        conversation.update(
            requested_agent_id="KnowledgeAgent",
            allowed_agent_ids=["KnowledgeAgent"],
        )
        other: dict[str, Any] = {"arguments": {"user_query": _QUERY}}
    else:
        path = "/v1/chat/completions"
        conversation.update(
            mode="instant",
            requested_agent_id=None,
            allowed_agent_ids=["ChatAgent"],
        )
        other = {
            "model": "phyto-chat",
            "messages": [{"role": "user", "content": _QUERY}],
        }
    denied = await api_client.post(
        path,
        headers=case.direct,
        json={**other, "conversation": conversation},
    )
    assert denied.status_code == 404
    assert first.json()["run_id"] not in denied.text
    assert len(case.launches) == 1


async def test_mismatched_turn_cannot_claim_another_runs_alias(
    api_client: httpx.AsyncClient, case: _Case
) -> None:
    """The same turn tuple can exist in two distinct owner namespaces."""
    path, delegated = _request("expert-context", case.asset.asset_id)
    first = await api_client.post(path, headers=case.gateway, json=delegated)
    native, direct = _request("native-context", case.asset.asset_id)
    del direct["owner_subject"]
    second = await api_client.post(native, headers=case.direct, json=direct)
    assert first.status_code == second.status_code == 202
    assert first.json()["run_id"] != second.json()["run_id"]
    del delegated["owner_subject"]
    denied = await api_client.post(
        path,
        headers={**case.direct, "Idempotency-Key": "wrong-turn"},
        json=delegated,
    )
    assert denied.status_code == 404
    assert first.json()["run_id"] not in denied.text
    replay = await api_client.post(
        native,
        headers={**case.direct, "Idempotency-Key": "legitimate"},
        json=direct,
    )
    assert replay.status_code == 202
    assert replay.json()["run_id"] == second.json()["run_id"]
    assert len(case.launches) == 2


async def _fail_launch(
    api_client: httpx.AsyncClient,
    case: _Case,
    path: str,
    headers: dict[str, str],
    body: dict[str, Any],
) -> str:
    """Reserve a real run, then fail only the post-commit worker launch."""
    with mock_patch.object(
        agent_runs,
        "launch_research_input_worker",
        AsyncMock(return_value=False),
    ):
        failed = await api_client.post(path, headers=headers, json=body)
    assert failed.status_code == 503
    (original,) = case.registry.list_runs(owner="gateway")
    assert original.status == "failed"
    return original.spec.run_id


@pytest.mark.parametrize("route", ["native", "expert"])
async def test_delegated_retry_preserves_run_and_asset_authority(
    api_client: httpx.AsyncClient,
    case: _Case,
    route: str,
) -> None:
    """Only a matching retry may reclaim a failed launch or replay its end."""
    path, body = _request(route, case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "retry"}
    run_id = await _fail_launch(api_client, case, path, headers, body)
    retry = await api_client.post(path, headers=headers, json=body)
    assert retry.status_code == 202
    assert retry.json()["run_id"] == run_id
    assert case.launches[0].attachment_owner == "u1"
    cancelled = await api_client.post(
        f"/v1/runs/{run_id}/cancel", headers=case.gateway
    )
    assert cancelled.status_code == 200
    terminal = await api_client.post(path, headers=headers, json=body)
    assert terminal.status_code == 200
    assert terminal.json()["status"] == "cancelled"
    assert terminal.json()["run_id"] == run_id
    assert not case.registry.list_runs(owner="u1")
    assert len(case.launches) == 1


@pytest.mark.parametrize("with_header", [True, False])
async def test_expert_context_retry_stages_original_run(
    api_client: httpx.AsyncClient, case: _Case, with_header: bool
) -> None:
    """A retryable failed launch is not a turn still in progress."""
    path, body = _request("expert-context", case.asset.asset_id)
    headers = case.gateway.copy()
    if with_header:
        headers["Idempotency-Key"] = "turn-retry"
    run_id = await _fail_launch(api_client, case, path, headers, body)
    retry = await api_client.post(path, headers=headers, json=body)
    assert retry.status_code == 202
    assert retry.json()["run_id"] == run_id
    assert retry.json()["conversation_context"]["selected_agent_id"] == _TOOL
    replay = await api_client.post(path, headers=headers, json=body)
    assert replay.json() == retry.json()
    assert len(case.launches) == 1
    assert case.launches[0].attachment_owner == "u1"


@pytest.mark.parametrize("route", ["expert", "expert-context"])
async def test_retry_verifies_authority_before_revalidating_assets(
    api_client: httpx.AsyncClient, case: _Case, route: str
) -> None:
    """A conflict skips asset reads; a real retry still needs the asset."""
    path, body = _request(route, case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "retry-auth"}
    run_id = await _fail_launch(api_client, case, path, headers, body)
    with mock_patch.object(
        case.asset.resolver.registry, "get_asset", return_value=None
    ) as read:
        conflict = await api_client.post(
            path, headers=headers, json={**body, "owner_subject": "other"}
        )
        assert conflict.status_code == 409
        assert (
            conflict.json()["error"]["code"] == "research_idempotency_conflict"
        )
        assert run_id not in conflict.text
        read.assert_not_called()
        missing = await api_client.post(path, headers=headers, json=body)
        assert missing.status_code == 404
        read.assert_called_once_with(case.asset.asset_id, owner="u1")
    assert not case.launches
    recovered = await api_client.post(path, headers=headers, json=body)
    assert recovered.status_code == 202
    assert recovered.json()["run_id"] == run_id
    assert len(case.launches) == 1


@pytest.mark.parametrize("route", ["expert", "expert-context"])
async def test_automatic_selection_survives_retry_and_replay(
    case: _Case,
    monkeypatch: pytest.MonkeyPatch,
    outbound_runtime: Any,
    route: str,
) -> None:
    """A bound run cannot be rerouted or reported as a user selection."""
    del outbound_runtime
    path, body = _request(route, case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "automatic"}
    del body["forced_tool"]
    body["allowed_tools"].append("KnowledgeAgent")
    if "conversation" in body:
        body["conversation"].update(
            requested_agent_id=None, allowed_agent_ids=body["allowed_tools"]
        )
    select = AsyncMock(return_value=ToolSelection(_TOOL, {}))
    monkeypatch.setattr(app, "select_agent_tool", select)
    async with open_asgi_client(
        monkeypatch, create_app(), base_url="http://routing.test"
    ) as client:
        run_id = await _fail_launch(client, case, path, headers, body)
        retry = await client.post(path, headers=headers, json=body)
        replay = await client.post(path, headers=headers, json=body)
    assert retry.status_code == replay.status_code == 202
    assert retry.json()["run_id"] == run_id
    assert replay.json() == retry.json()
    assert len(case.launches) == 1
    if "conversation" in body:
        assert retry.json()["conversation_context"]["route_source"] == "router"
    select.assert_awaited_once()


async def test_failed_revalidation_preserves_the_original_claim(
    api_client: httpx.AsyncClient, case: _Case
) -> None:
    """A temporary outage before reclaim must not consume the retry."""
    path, body = _request("expert-context", case.asset.asset_id)
    run_id = await _fail_launch(api_client, case, path, case.gateway, body)
    with mock_patch.object(
        agent_runs,
        "research_input_runtime_capability",
        return_value=SimpleNamespace(ready=False),
    ):
        unavailable = await api_client.post(
            path, headers=case.gateway, json=body
        )
    assert unavailable.status_code == 503
    assert not case.launches
    recovered = await api_client.post(path, headers=case.gateway, json=body)
    assert recovered.status_code == 202
    assert recovered.json()["run_id"] == run_id
    assert len(case.launches) == 1


async def test_another_callers_failure_cannot_reopen_expert_turn(
    api_client: httpx.AsyncClient, case: _Case
) -> None:
    """Even a matching native retry cannot claim another caller's turn."""
    path, delegated = _request("expert-context", case.asset.asset_id)
    run_id = await _fail_launch(
        api_client, case, path, case.gateway, delegated
    )
    native, direct = _request("native-context", case.asset.asset_id)
    del direct["owner_subject"]
    with mock_patch.object(
        agent_runs,
        "launch_research_input_worker",
        AsyncMock(return_value=False),
    ):
        other = await api_client.post(native, headers=case.direct, json=direct)
    assert other.status_code == 503
    del delegated["owner_subject"]
    denied = await api_client.post(path, headers=case.direct, json=delegated)
    assert denied.status_code == 404
    assert run_id not in denied.text
    assert not case.launches
    retry = await api_client.post(
        path, headers=case.gateway, json={**delegated, "owner_subject": "u1"}
    )
    assert retry.status_code == 202
    assert retry.json()["run_id"] == run_id
    assert len(case.launches) == 1


@pytest.mark.parametrize("route", ["expert", "expert-context"])
async def test_nonretryable_launch_stays_terminal(
    api_client: httpx.AsyncClient, case: _Case, route: str
) -> None:
    """A terminal rejection replays the failure without invoking a worker."""
    path, body = _request(route, case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "terminal"}
    failure = research_input_failure(
        "research_input_resolution_failed",
        "The coordinator rejected this request.",
        http_status_hint=422,
        retryable=False,
    )
    with mock_patch.object(
        agent_runs,
        "launch_research_input_worker",
        AsyncMock(side_effect=failure),
    ):
        first = await api_client.post(path, headers=headers, json=body)
    assert first.status_code == 422
    (original,) = case.registry.list_runs(owner="gateway")
    replay = await api_client.post(path, headers=headers, json=body)
    assert replay.status_code == 200
    assert replay.json()["run_id"] == original.spec.run_id
    assert replay.json()["status"] == "failed"
    assert not replay.json()["failure"]["retryable"]
    assert not case.launches


async def test_concurrent_context_retry_reuses_one_claim(
    api_client: httpx.AsyncClient, case: _Case
) -> None:
    """Both retries inspect the failed turn before either can reclaim it."""
    path, body = _request("expert-context", case.asset.asset_id)
    run_id = await _fail_launch(api_client, case, path, case.gateway, body)
    inspect = expert_context.inspect_context_replay
    ready = asyncio.Barrier(2)

    async def simultaneous_inspection(
        *, executor: Any, envelope: Any, selection_failure_detail: str
    ) -> Any:
        turn = await inspect(
            executor=executor,
            envelope=envelope,
            selection_failure_detail=selection_failure_detail,
        )
        await asyncio.wait_for(ready.wait(), timeout=5)
        return turn

    with mock_patch.object(
        expert_context, "inspect_context_replay", simultaneous_inspection
    ):
        responses = await asyncio.gather(
            *(
                api_client.post(path, headers=case.gateway, json=body)
                for _ in range(2)
            )
        )
    assert any(r.status_code == 202 for r in responses)
    for response in responses:
        if response.status_code == 202:
            assert response.json()["run_id"] == run_id
        else:
            assert response.status_code == 409
            assert (
                response.json()["error"]["code"]
                == "conversation_context_turn_in_progress"
            )
    assert len(case.registry.list_runs(owner="gateway")) == 1
    assert len(case.launches) == 1


async def test_headerless_replay_checks_scope_without_initializing_store(
    api_client: httpx.AsyncClient,
    case: _Case,
    asset_http_context: AssetHttpTestContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Replay requires current authority and only reads the binding."""
    key = ApiKeyStore(str(asset_http_context.tmp_path / "keys.sqlite")).create(
        user_id="gateway", scopes=["agents"]
    )
    path, body = _request("expert-context", case.asset.asset_id)
    first = await api_client.post(path, headers=case.gateway, json=body)
    assert first.status_code == 202

    def unexpected_init(_store: ResearchInputStore) -> None:
        pytest.fail("A cached turn must not reinitialize Research tables")

    monkeypatch.setattr(ResearchInputStore, "initialize", unexpected_init)
    denied = await api_client.post(
        path, headers={"Authorization": f"Bearer {key.api_key}"}, json=body
    )
    assert denied.status_code == 403
    replay = await api_client.post(path, headers=case.gateway, json=body)
    assert replay.status_code == 202
    assert replay.json() == first.json()
    assert len(case.launches) == 1


@pytest.mark.parametrize("order", ["alias", "ordinary", "concurrent"])
async def test_same_key_cannot_create_two_runs(
    api_client: httpx.AsyncClient, case: _Case, order: str
) -> None:
    """The caller's alias and ordinary key share one reservation."""
    headers = {**case.gateway, "Idempotency-Key": "one-reservation"}

    async def submit(route: str) -> httpx.Response:
        path, body = _request(route, case.asset.asset_id)
        return await api_client.post(path, headers=headers, json=body)

    if order == "concurrent":
        both = await asyncio.gather(submit("expert-context"), submit("native"))
        accepted, conflict = sorted(both, key=lambda r: r.status_code)
    elif order == "alias":
        accepted = await submit("expert-context")
        conflict = await submit("native")
    else:
        accepted = await submit("native")
        conflict = await submit("expert-context")

    assert accepted.status_code == 202
    assert conflict.status_code == 409, conflict.text
    assert conflict.json()["error"]["code"] == "research_idempotency_conflict"
    assert len(case.launches) == 1
    assert len(case.registry.list_runs(owner="gateway")) == 1


async def test_replay_cannot_attach_an_ordinary_key(
    api_client: httpx.AsyncClient, case: _Case
) -> None:
    """Late alias binding cannot take a previously accepted request key."""
    path, body = _request("expert-context", case.asset.asset_id)
    first = await api_client.post(path, headers=case.gateway, json=body)
    native, direct = _request("native", case.asset.asset_id)
    headers = {**case.gateway, "Idempotency-Key": "in-use"}
    other = await api_client.post(native, headers=headers, json=direct)
    assert first.status_code == other.status_code == 202
    conflict = await api_client.post(path, headers=headers, json=body)
    assert conflict.status_code == 409
    assert conflict.json()["error"]["code"] == "research_idempotency_conflict"
    replay = await api_client.post(
        path,
        headers={**case.gateway, "Idempotency-Key": "available"},
        json=body,
    )
    assert replay.json()["run_id"] == first.json()["run_id"]
    assert len(case.launches) == 2


async def test_expert_context_replay_respects_requested_agent(
    api_client: httpx.AsyncClient, case: _Case
) -> None:
    """The turn's explicit selection overrides the outer forced tool."""
    path, body = _request("expert-context", case.asset.asset_id)
    body.pop("attachments", None)
    body.pop("owner_subject", None)
    body["forced_tool"] = "DataAgent"
    body["allowed_tools"].append("DataAgent")
    body["conversation"]["allowed_agent_ids"] = list(body["allowed_tools"])
    first = await api_client.post(path, headers=case.gateway, json=body)
    assert first.status_code == 202, first.text
    replay = await api_client.post(path, headers=case.gateway, json=body)
    assert replay.status_code == 202, replay.text
    assert replay.json() == first.json()
    assert len(case.launches) == 1
