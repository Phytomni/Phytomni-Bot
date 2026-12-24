# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP integration checks for delivery negotiation and private stripping."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.responses import JSONResponse, StreamingResponse
from tests.support.run_registry_fakes import (
    foreign_run_spec,
    seed_foreign_run,
)
from tests.unit.genome_execution.test_consumer_edges import (
    ALL_DELIVERY_CAPS,
    make_sample_view,
    make_v2_consumer,
)

from mcp_server_phytomni.api._delivery_wiring import (
    enforce_delivery_controls,
    enforce_expert_delivery_controls,
    project_http_record_delivery,
    sanitize_event_response,
    sanitize_json_response,
    sanitize_response_for_request,
)
from mcp_server_phytomni.api.agent_runs import research_admission_response
from mcp_server_phytomni.api.lifecycle_contract import (
    SafeApiError,
    canonicalize_run_record,
    empty_agent_result,
)
from mcp_server_phytomni.api.research_input import ResearchAdmissionOutcome
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
    Actor,
    RunView,
    project,
)
from mcp_server_phytomni.mcp.schemas import DeliveryControlParams
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunSpec,
)

pytestmark = pytest.mark.server

_FULL_V2_HEADERS = {
    DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
    DELIVERY_CONFIRMED_HEADER: "true",
    DELIVERY_CAPS_HEADER: ALL_DELIVERY_CAPS,
}


def _v2_sample_wire(run_id: str) -> dict[str, Any]:
    view = make_sample_view(
        run_id=run_id,
        owner_id="u1",
        original_run_status="failed",
        execution_status="failed",
        required_items=frozenset({"table", "report"}),
        historical_service="failed",
        web_owner_readable=False,
    )
    actor = Actor(actor_id="u1", role="owner", consumer=make_v2_consumer())
    return project(view, actor).to_wire_dict()


async def test_agents_advertises_pending_delivery_contract(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> None:
    """GET /v1/agents exposes contract metadata without claiming sign-off."""
    resp = await api_client.get(
        "/v1/agents",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert resp.status_code == 200
    contract = resp.json()["delivery_contract"]
    assert contract["name"] == "genome-delivery"
    assert contract["version"] == DELIVERY_CONTRACT_VERSION
    assert contract["cross_repo_signoff"] == "pending_signoff"
    assert set(contract["control_actions"]) == {
        "confirm",
        "recompute",
        "reference",
        "stop_pending_late_delivery",
    }


async def test_get_run_gates_nested_v2_view_and_blocks_outsider(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Unconfirmed or partial consumers get legacy_readonly; full get v2."""
    run_id = "run-del-http-1"
    RunRegistry(tasks_db_path).create_run(
        RunSpec(run_id, "u1", "analyst", "remote"),
        outcome=RunOutcome(
            status="failed",
            result={
                "formatted": {"answer": "partial"},
                "execution": {"report": {"state": "intermediate"}},
                "delivery_internal": {"inventory_ref": "/secret/inv.json"},
                "__parent_id": "secret-parent",
                "service_token": "tok-internal",
                "delivery_view": _v2_sample_wire(run_id),
            },
        ),
    )
    seed_foreign_run(
        tasks_db_path,
        spec=foreign_run_spec("run-del-foreign-1", "u2", "analyst", "remote"),
        result={"formatted": {"answer": "hidden"}},
    )

    unconf = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
        },
    )
    assert unconf.status_code == 200
    body = unconf.json()
    for secret in (
        "__parent_id",
        "delivery_internal",
        "service_token",
    ):
        assert secret not in body["result"]
    downgraded = body["result"]["delivery_view"]
    assert downgraded["contract_mode"] == "legacy_readonly"
    assert downgraded["service"] == "failed"
    assert "supplements" not in downgraded
    assert "formal_groups" not in downgraded
    assert "axes" not in downgraded

    partial_caps = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
            DELIVERY_CAPS_HEADER: "supports_independent_axes",
        },
    )
    assert partial_caps.status_code == 200
    assert (
        partial_caps.json()["result"]["delivery_view"]["contract_mode"]
        == "legacy_readonly"
    )

    conf = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            **_FULL_V2_HEADERS,
        },
    )
    assert conf.status_code == 200
    full_view = conf.json()["result"]["delivery_view"]
    assert full_view["contract_mode"] == "v2"
    assert full_view["formal_missing"] == ["report"]
    assert full_view["supplements"]
    assert not full_view["complete"]

    outsider = await api_client.get(
        "/v1/runs/run-del-foreign-1",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert outsider.status_code == 404


async def test_get_run_gates_top_level_delivery_view(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Top-level delivery_view survives canonicalization and is gated."""
    run_id = "run-del-top-1"
    raw_record = {
        "id": run_id,
        "run_id": run_id,
        "agent": "analyst",
        "origin": "remote",
        "user_id": "u1",
        "status": "failed",
        "task_ids": [],
        "result": {"formatted": {"answer": "partial"}, "execution": {}},
        "delivery_view": {
            **_v2_sample_wire(run_id),
            "owner_secret": "drop-me",
        },
    }
    canon = canonicalize_run_record(raw_record)
    assert "delivery_view" in canon

    async def _fake_fetch(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return raw_record

    monkeypatch.setattr(
        "mcp_server_phytomni.api.app._fetch_owner_run", _fake_fetch
    )
    unconf = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert unconf.status_code == 200
    low = unconf.json()["delivery_view"]
    assert low["contract_mode"] == "legacy_readonly"
    assert low["service"] == "failed"
    assert "owner_secret" not in low
    assert "supplements" not in low

    conf = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            **_FULL_V2_HEADERS,
        },
    )
    assert conf.status_code == 200
    high = conf.json()["delivery_view"]
    assert high["contract_mode"] == "v2"
    assert "owner_secret" not in high
    assert high["formal_missing"] == ["report"]


async def test_http_routes_reject_private_and_unwired_delivery_controls(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> None:
    """Research and Analyst HTTP routes fail closed on delivery_controls."""
    neg_priv = await api_client.post(
        "/v1/agents/research/runs",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "Idempotency-Key": "del-ctrl-neg-1",
        },
        json={
            "arguments": {
                "user_query": "run check",
                "delivery_controls": {"capability_token": "leak"},
            }
        },
    )
    assert neg_priv.status_code == 422
    assert neg_priv.json()["error"]["code"] == "forbidden_private_field"

    neg_research = await api_client.post(
        "/v1/agents/research/runs",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "Idempotency-Key": "del-ctrl-neg-2",
        },
        json={
            "arguments": {
                "user_query": "run check",
                "delivery_controls": {"stop_pending_late_delivery": True},
            }
        },
    )
    assert neg_research.status_code == 422
    assert neg_research.json()["error"]["code"] == (
        "unsupported_delivery_control"
    )

    neg_analyst = await api_client.post(
        "/v1/agents/analyst/runs",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json={
            "arguments": {
                "goal_description": "analyze",
                "data_list": {},
                "obs_file_list": [],
                "delivery_controls": {"reference_ids": ["art-1"]},
            }
        },
    )
    assert neg_analyst.status_code == 422
    assert neg_analyst.json()["error"]["code"] == (
        "unsupported_delivery_control"
    )


def test_delivery_wiring_helpers_project_and_fail_closed() -> None:
    """Wiring helpers project RunView and handle conflicts/non-JSON safely."""
    rv = RunView(
        run_id="r-w1",
        owner_id="u1",
        original_run_status="succeeded",
        required_items=frozenset({"table"}),
    )
    projected_legacy = project_http_record_delivery(
        {"run_id": "r-w1", "run_view": rv}, owner="u1"
    )
    assert projected_legacy["delivery_view"]["contract_mode"] == (
        "legacy_readonly"
    )
    projected_v2 = project_http_record_delivery(
        {"run_id": "r-w1", "run_view": rv},
        owner="u1",
        headers=_FULL_V2_HEADERS,
    )
    assert projected_v2["delivery_view"]["contract_mode"] == "v2"

    assert enforce_delivery_controls(
        {"delivery_controls": {"recompute": False}, "keep": 1}
    ) == {"keep": 1}
    with pytest.raises(SafeApiError) as conflict:
        enforce_delivery_controls(
            {"delivery_controls": {"recompute": False}},
            query="please recompute",
        )
    assert conflict.value.code == "delivery_control_conflict"
    with pytest.raises(SafeApiError) as clar:
        enforce_delivery_controls({"delivery_controls": {"reference_ids": []}})
    assert clar.value.code == "delivery_control_clarification_required"
    with pytest.raises(SafeApiError) as bad:
        enforce_delivery_controls({"delivery_controls": "invalid"})
    assert bad.value.code == "invalid_delivery_controls"

    payload = SimpleNamespace(
        delivery_controls=None,
        arguments={"delivery_controls": {"recompute": True}},
    )
    with pytest.raises(SafeApiError) as exp_exc:
        enforce_expert_delivery_controls(payload, query="hi")
    assert exp_exc.value.code == "unsupported_delivery_control"

    empty_payload = SimpleNamespace(delivery_controls=None, arguments={})
    with pytest.raises(SafeApiError) as sel_exc:
        enforce_expert_delivery_controls(
            empty_payload,
            query="hi",
            selected_arguments={
                "delivery_controls": DeliveryControlParams(
                    stop_pending_late_delivery=True
                )
            },
        )
    assert sel_exc.value.code == "unsupported_delivery_control"
    assert "stop_pending_late_delivery" in sel_exc.value.message
    with pytest.raises(SafeApiError) as hdr_exc:
        enforce_expert_delivery_controls(
            empty_payload,
            query="hi",
            headers={DELIVERY_CONTRACT_HEADER: "9.9.9"},
        )
    assert hdr_exc.value.status_code == 406
    assert hdr_exc.value.code == "unsupported_delivery_contract"

    assert sanitize_event_response({"ok": 1, "owner_subject": "drop"}) == {
        "ok": 1
    }
    raw_resp = JSONResponse({"ok": 1, "service_token": "drop"})
    clean_resp = sanitize_json_response(raw_resp, _FULL_V2_HEADERS)
    assert clean_resp.body == b'{"ok":1}'
    non_dict = JSONResponse([1, 2])
    assert sanitize_json_response(non_dict) is non_dict
    stream_resp = StreamingResponse(iter([b"x"]))
    assert sanitize_response_for_request(stream_resp) is stream_resp
    assert isinstance(sanitize_response_for_request(raw_resp), JSONResponse)


async def test_get_run_debug_still_sanitizes_and_unsupported_returns_406(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """debug=true still sanitizes delivery fields; bad version returns 406."""
    run_id = "run-del-dbg-1"
    raw_record = {
        "id": run_id,
        "run_id": run_id,
        "agent": "analyst",
        "origin": "remote",
        "user_id": "u1",
        "status": "failed",
        "task_ids": [],
        "result": {
            "formatted": {"answer": "partial"},
            "execution": {},
            "service_token": "must-drop",
        },
        "delivery_view": {
            **_v2_sample_wire(run_id),
            "owner_secret": "drop-me",
        },
    }

    async def _fake_fetch(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        return raw_record

    monkeypatch.setattr(
        "mcp_server_phytomni.api.app._fetch_owner_run", _fake_fetch
    )
    dbg = await api_client.get(
        f"/v1/runs/{run_id}?debug=true",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert dbg.status_code == 200
    body = dbg.json()
    assert "service_token" not in body["result"]
    assert "owner_secret" not in body["delivery_view"]
    assert body["delivery_view"]["contract_mode"] == "legacy_readonly"

    bad = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            DELIVERY_CONTRACT_HEADER: "9.9.9",
        },
    )
    assert bad.status_code == 406
    assert bad.json()["error"]["code"] == "unsupported_delivery_contract"


async def test_route_query_standalone_replay_and_research_admission_headers(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone replay sanitizes and admission replay keeps v2 headers."""
    run_id = "run-adm-hdr-1"
    RunRegistry(tasks_db_path).create_run(
        RunSpec(run_id, "u1", "research", "remote"),
        outcome=RunOutcome(
            status="succeeded",
            result={
                **empty_agent_result(),
                "delivery_view": _v2_sample_wire(run_id),
            },
        ),
    )
    adm_body, adm_status = research_admission_response(
        ResearchAdmissionOutcome(
            run_id=run_id,
            replay=True,
            worker_owner=False,
            status_code=200,
            pending=False,
        ),
        "u1",
        tasks_db_path,
        headers=_FULL_V2_HEADERS,
    )
    assert adm_status == 200
    assert adm_body["result"]["delivery_view"]["contract_mode"] == "v2"

    async def _fake_standalone(*_args: Any, **_kwargs: Any) -> JSONResponse:
        return JSONResponse(
            {
                "run_id": run_id,
                "service_token": "drop-replay",
                "delivery_view": _v2_sample_wire(run_id),
            }
        )

    monkeypatch.setattr(
        "mcp_server_phytomni.api.routes.agents.ExpertResearchReplay."
        "for_payload",
        classmethod(
            lambda *_a, **_k: SimpleNamespace(standalone=_fake_standalone)
        ),
    )
    resp = await api_client.post(
        "/v1/query/route",
        headers={
            "Authorization": f"Bearer {issued_api_key}",
            "Idempotency-Key": "replay-hdr-1",
        },
        json={
            "user_query": "hello research",
            "allowed_tools": ["InSilicoResearchAgent"],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "service_token" not in data
    assert data["delivery_view"]["contract_mode"] == "legacy_readonly"


async def test_unsupported_delivery_contract_rejected_before_dispatch(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject unsupported contract headers with 406 before any dispatch."""
    calls: dict[str, int] = {
        "research": 0,
        "invoke": 0,
        "standalone": 0,
        "route": 0,
        "retry": 0,
    }

    async def _spy_research(*_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        calls["research"] += 1
        return {"run_id": "should-not-run"}, 200

    async def _spy_invoke(*_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        calls["invoke"] += 1
        return {"run_id": "should-not-run"}, 200

    async def _spy_standalone(*_args: Any, **_kwargs: Any) -> JSONResponse:
        calls["standalone"] += 1
        return JSONResponse({"run_id": "should-not-run"})

    async def _spy_route(*_args: Any, **_kwargs: Any) -> tuple[Any, int]:
        calls["route"] += 1
        return {"run_id": "should-not-run"}, 200

    async def _spy_retry(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        calls["retry"] += 1
        return {"run_id": "should-not-run"}

    monkeypatch.setattr(
        "mcp_server_phytomni.api.agent_runs."
        "invoke_research_http_run_via_runtime",
        _spy_research,
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.api.app._invoke_agent_run", _spy_invoke
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.api.app._route_expert_query", _spy_route
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.api.app._retry_owner_delivery", _spy_retry
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.api.routes.agents.ExpertResearchReplay."
        "for_payload",
        classmethod(
            lambda *_a, **_k: SimpleNamespace(standalone=_spy_standalone)
        ),
    )
    bad_headers = {
        "Authorization": f"Bearer {issued_api_key}",
        DELIVERY_CONTRACT_HEADER: "9.9.9",
    }

    r_research = await api_client.post(
        "/v1/agents/research/runs",
        headers={**bad_headers, "Idempotency-Key": "bad-ver-res-1"},
        json={"arguments": {"user_query": "run check"}},
    )
    assert r_research.status_code == 406
    assert r_research.json()["error"]["code"] == (
        "unsupported_delivery_contract"
    )
    assert calls["research"] == 0

    r_analyst = await api_client.post(
        "/v1/agents/analyst/runs",
        headers=bad_headers,
        json={
            "arguments": {
                "goal_description": "analyze",
                "data_list": {},
                "obs_file_list": [],
            }
        },
    )
    assert r_analyst.status_code == 406
    assert r_analyst.json()["error"]["code"] == (
        "unsupported_delivery_contract"
    )
    assert calls["invoke"] == 0

    r_route = await api_client.post(
        "/v1/query/route",
        headers={**bad_headers, "Idempotency-Key": "bad-ver-route-1"},
        json={
            "user_query": "hello research",
            "allowed_tools": ["InSilicoResearchAgent"],
        },
    )
    assert r_route.status_code == 406
    assert r_route.json()["error"]["code"] == ("unsupported_delivery_contract")
    assert calls["standalone"] == 0
    assert calls["route"] == 0

    r_retry = await api_client.post(
        "/v1/runs/run-bad-ver-retry-1/delivery/retry",
        headers=bad_headers,
    )
    assert r_retry.status_code == 406
    assert r_retry.json()["error"]["code"] == ("unsupported_delivery_contract")
    assert calls["retry"] == 0
