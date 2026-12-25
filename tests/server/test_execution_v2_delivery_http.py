# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP integration tests for genome-delivery 1.0.0 on /v2/executions/*."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tests.support.execution_v2_api import (
    append_execution_succeeded,
    execution_v2_admission,
    execution_v2_headers,
    seed_execution_v2,
)
from tests.unit.genome_execution.test_consumer_edges import (
    ALL_DELIVERY_CAPS,
    make_sample_view,
    make_v2_consumer,
)

from mcp_server_phytomni.api._execution_v2_delivery import (
    V2DeliveryContext,
    attach_v2_delivery_view,
    sanitize_v2_json_payload,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
    LEGACY_CONTRACT_VERSION,
    Actor,
    project,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.server


def _delivery_headers(
    version: str = DELIVERY_CONTRACT_VERSION,
    *,
    confirmed: str | None = "true",
    caps: str | None = ALL_DELIVERY_CAPS,
) -> dict[str, str]:
    headers = {DELIVERY_CONTRACT_HEADER: version}
    if confirmed is not None:
        headers[DELIVERY_CONFIRMED_HEADER] = confirmed
    if caps is not None:
        headers[DELIVERY_CAPS_HEADER] = caps
    return headers


def _wire_with_secret(run_id: str) -> dict[str, Any]:
    actor = Actor(actor_id="u1", role="owner", consumer=make_v2_consumer())
    view = make_sample_view(
        owner_id="u1",
        run_id=run_id,
        web_owner_readable=False,
        required_items=frozenset({"report", "table"}),
        execution_status="failed",
        original_run_status="failed",
        historical_service="failed",
    )
    return {
        **project(view, actor).to_wire_dict(),
        "owner_secret": "must-be-stripped",
    }


def _seed_v2_with_delivery(
    tasks_db_path: str,
    *,
    owner: str = "u1",
    execution_id: str = "turn-v2-delivery-1",
) -> tuple[str, str, str]:
    record, started, _ = seed_execution_v2(
        tasks_db_path,
        owner=owner,
        execution_id=execution_id,
        agent_slug="analyst",
    )
    append_execution_succeeded(
        SQLiteExecutionJournal(tasks_db_path), record, owner=owner
    )
    assert record.run_id is not None
    with sqlite_transaction(tasks_db_path) as connection:
        connection.execute(
            "UPDATE runs SET status = 'running' WHERE run_id = ? "
            "AND user_id = ?",
            (record.run_id, owner),
        )
    updated = RunRegistry(tasks_db_path).update_running_result(
        record.run_id,
        owner=owner,
        result={
            "formatted": {"answer": "partial"},
            "execution": {"report": {"state": "intermediate"}},
            "delivery_view": _wire_with_secret(record.run_id),
            "__parent_id": "drop-parent",
            "service_token": "drop-token",
        },
    )
    assert updated is True
    return record.execution_id, record.run_id, started.event_id


async def test_v2_admission_rejects_unsupported_contract_and_controls(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported version returns 406 and invalid controls return 422."""
    base_headers = execution_v2_headers(monkeypatch)

    bad_ver = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers("9.9.9")},
        json=execution_v2_admission(execution_id="turn-v2-bad-ver"),
    )
    assert bad_ver.status_code == 406
    assert bad_ver.json()["error"]["code"] == "unsupported_delivery_contract"

    priv_ctrl = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers()},
        json=execution_v2_admission(
            execution_id="turn-v2-priv-ctrl",
            arguments={
                "query": "rice",
                "delivery_controls": {"owner_secret": "leak"},
            },
        ),
    )
    assert priv_ctrl.status_code == 422
    assert priv_ctrl.json()["error"]["code"] == "forbidden_private_field"

    conflict_ctrl = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers()},
        json=execution_v2_admission(
            execution_id="turn-v2-conflict-ctrl",
            arguments={
                "__query": "please recompute this run",
                "delivery_controls": {"recompute": False},
            },
        ),
    )
    assert conflict_ctrl.status_code == 422
    assert conflict_ctrl.json()["error"]["code"] == "delivery_control_conflict"

    clarify_ctrl = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers()},
        json=execution_v2_admission(
            execution_id="turn-v2-clarify-ctrl",
            arguments={
                "query": "rice",
                "delivery_controls": {"reference_ids": []},
            },
        ),
    )
    assert clarify_ctrl.status_code == 422
    assert (
        clarify_ctrl.json()["error"]["code"]
        == "delivery_control_clarification_required"
    )

    active_ctrl = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers()},
        json=execution_v2_admission(
            execution_id="turn-v2-active-ctrl",
            arguments={
                "query": "rice",
                "delivery_controls": {"recompute": True},
            },
        ),
    )
    assert active_ctrl.status_code == 422
    assert (
        active_ctrl.json()["error"]["code"] == "unsupported_delivery_control"
    )

    with sqlite_transaction(tasks_db_path) as connection:
        table = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'execution_commands_v2'"
        ).fetchone()
    assert table is None

    inactive_ok = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers()},
        json=execution_v2_admission(
            execution_id="turn-v2-inactive-ctrl",
            arguments={
                "query": "rice",
                "delivery_controls": {"recompute": False},
            },
        ),
    )
    assert inactive_ok.status_code == 202


async def test_v2_snapshot_gates_delivery_view_by_headers(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy callers omit delivery_view; negotiated callers get gated view."""
    exec_id, _run_id, _event_id = _seed_v2_with_delivery(tasks_db_path)
    base_headers = execution_v2_headers(monkeypatch, owner="u1")

    legacy = await api_client.get(
        f"/v2/executions/{exec_id}",
        headers=base_headers,
    )
    assert legacy.status_code == 200
    assert "delivery_view" not in legacy.json()

    downgraded = await api_client.get(
        f"/v2/executions/{exec_id}",
        headers={
            **base_headers,
            DELIVERY_CONTRACT_HEADER: DELIVERY_CONTRACT_VERSION,
            DELIVERY_CONFIRMED_HEADER: "true",
            DELIVERY_CAPS_HEADER: "supports_independent_axes",
        },
    )
    assert downgraded.status_code == 200
    low_view = downgraded.json()["delivery_view"]
    assert low_view["contract_mode"] == "legacy_readonly"
    assert low_view["service"] == "failed"
    assert "supplements" not in low_view
    assert "owner_secret" not in low_view

    legacy_zero = await api_client.get(
        f"/v2/executions/{exec_id}",
        headers={
            **base_headers,
            DELIVERY_CONTRACT_HEADER: LEGACY_CONTRACT_VERSION,
        },
    )
    assert legacy_zero.status_code == 200
    assert (
        legacy_zero.json()["delivery_view"]["contract_mode"]
        == "legacy_readonly"
    )

    confirmed = await api_client.get(
        f"/v2/executions/{exec_id}",
        headers={**base_headers, **_delivery_headers()},
    )
    assert confirmed.status_code == 200
    full_view = confirmed.json()["delivery_view"]
    assert full_view["contract_mode"] == "v2"
    assert full_view["formal_missing"] == ["report"]
    assert full_view["supplements"]
    assert full_view["complete"] is False
    assert "owner_secret" not in full_view

    outsider = await api_client.get(
        f"/v2/executions/{exec_id}",
        headers={
            **execution_v2_headers(monkeypatch, owner="u2"),
            **_delivery_headers(),
        },
    )
    assert outsider.status_code == 404


async def test_v2_events_and_stream_attach_sanitized_delivery_view(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V2 event pages, details, and SSE snapshots strip private keys."""
    exec_id, _run_id, event_id = _seed_v2_with_delivery(
        tasks_db_path, execution_id="turn-v2-stream-1"
    )
    headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers(),
    }

    events_resp = await api_client.get(
        f"/v2/executions/{exec_id}/events",
        headers=headers,
    )
    assert events_resp.status_code == 200
    assert events_resp.json()["items"]

    detail_resp = await api_client.get(
        f"/v2/executions/{exec_id}/events/{event_id}",
        headers=headers,
    )
    assert detail_resp.status_code == 200
    assert detail_resp.json()["event_id"] == event_id

    stream_resp = await api_client.get(
        f"/v2/executions/{exec_id}/events/stream",
        headers=headers,
    )
    assert stream_resp.status_code == 200
    snapshot_frames = [
        json.loads(line.removeprefix("data: "))
        for block in stream_resp.text.split("\n\n")
        if "event: execution_snapshot" in block
        for line in block.splitlines()
        if line.startswith("data: ")
    ]
    assert snapshot_frames
    assert snapshot_frames[0]["delivery_view"]["contract_mode"] == "v2"
    assert "owner_secret" not in snapshot_frames[0]["delivery_view"]


async def test_v2_read_and_control_routes_return_406_on_unsupported_contract(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every V2 read, stream, action, and cancel route rejects bad versions."""
    exec_id, _run_id, event_id = _seed_v2_with_delivery(
        tasks_db_path, execution_id="turn-v2-406-matrix"
    )
    headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers("9.9.9"),
    }

    for path in (
        f"/v2/executions/{exec_id}",
        f"/v2/executions/{exec_id}/events",
        f"/v2/executions/{exec_id}/events/{event_id}",
        f"/v2/executions/{exec_id}/events/stream",
        f"/v2/executions/{exec_id}/operations/op-1",
        f"/v2/executions/{exec_id}/targets/artifact/art-1",
        f"/v2/executions/{exec_id}/targets/artifact/art-1/content",
    ):
        resp = await api_client.get(path, headers=headers)
        assert resp.status_code == 406, path
        assert resp.json()["error"]["code"] == "unsupported_delivery_contract"

    action_resp = await api_client.post(
        f"/v2/executions/{exec_id}/actions",
        headers=headers,
        json={
            "action_id": "act-1",
            "expected_revision": 0,
            "surface_id": "surf-1",
            "widget": "confirm",
            "payload": {"confirmed": True},
        },
    )
    assert action_resp.status_code == 406

    cancel_resp = await api_client.post(
        f"/v2/executions/{exec_id}/cancel",
        headers=headers,
        json={
            "request_id": "req-1",
            "expected_revision": 0,
            "reason": "user_requested",
        },
    )
    assert cancel_resp.status_code == 406


def test_v2_delivery_helpers_cover_run_view_and_error_paths(
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover RunView projection, missing run_id, DB errors, and JSON strip."""
    view = make_sample_view(run_id="run-direct-1", owner_id="u1")
    fake_run = SimpleNamespace(status="succeeded", result={"run_view": view})

    monkeypatch.setattr(
        RunRegistry,
        "get_run",
        lambda self, run_id, *, owner: fake_run,
    )
    projected = attach_v2_delivery_view(
        {"execution_id": "exec-1", "owner_secret": "drop"},
        context=V2DeliveryContext(
            owner="u1",
            run_id="run-direct-1",
            db_path=tasks_db_path,
            surface="stream",
        ),
        headers=_delivery_headers(),
    )
    assert "owner_secret" not in projected
    assert projected["delivery_view"]["contract_mode"] == "v2"
    assert projected["delivery_view"]["surface"] == "stream"

    no_run = attach_v2_delivery_view(
        {"execution_id": "exec-1"},
        context=V2DeliveryContext(
            owner="u1",
            run_id=None,
            db_path=tasks_db_path,
        ),
        headers=_delivery_headers(),
    )
    assert "delivery_view" not in no_run

    db_err = attach_v2_delivery_view(
        {"execution_id": "exec-1"},
        context=V2DeliveryContext(
            owner="u1",
            run_id="run-direct-1",
            db_path="/nonexistent/dir/db.sqlite",
        ),
        headers=_delivery_headers(),
    )
    assert "delivery_view" not in db_err

    cleaned = sanitize_v2_json_payload(
        {"operation_id": "op-1", "service_token": "drop"},
        headers=_delivery_headers(),
    )
    assert cleaned == {"operation_id": "op-1"}
