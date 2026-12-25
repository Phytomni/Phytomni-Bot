# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP integration tests for genome-delivery 1.0.0 on /v2/executions/*."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from tests.support.execution_v2_api import (
    append_execution_succeeded,
    execution_v2_admission,
    execution_v2_headers,
    seed_execution_v2,
)
from tests.support.r5_r6_cross_cases import bot_ready_run_view
from tests.unit.genome_execution.test_consumer_edges import (
    ALL_DELIVERY_CAPS,
    make_sample_view,
    make_v2_consumer,
)

from mcp_server_phytomni.api._execution_v2_delivery import (
    V2DeliveryContext,
    attach_v2_delivery_view,
)
from mcp_server_phytomni.contracts.genome_delivery import (
    DELIVERY_CAPS_HEADER,
    DELIVERY_CONFIRMED_HEADER,
    DELIVERY_CONTRACT_HEADER,
    DELIVERY_CONTRACT_VERSION,
    FORBIDDEN_MCP_SCHEMA_FIELDS,
    LEGACY_CONTRACT_VERSION,
    Actor,
    assert_no_consumer_conflation,
    find_transport_private_fields,
    project,
)
from mcp_server_phytomni.runtime.execution_delivery_store_v2 import (
    SQLiteExecutionDeliveryStateStore,
)
from mcp_server_phytomni.runtime.execution_journal_store_v2 import (
    SQLiteExecutionJournal,
)
from mcp_server_phytomni.runtime.genome_execution.late_delivery import (
    DeliveryKey,
    FileFinalizationProof,
    LateDeliveryContext,
    debit,
)
from mcp_server_phytomni.runtime.genome_execution.ledger import (
    ensure_ledger_schema,
)
from mcp_server_phytomni.runtime.genome_execution.publication import (
    RunKey,
    ensure_publication_schema,
    prepare_staged,
)
from mcp_server_phytomni.runtime.genome_execution.records import Tx
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

pytestmark = pytest.mark.server

_DEADLINE = 1_766_538_000
_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64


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
        late_delivery_eligible=True,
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
    delivery_wire: dict[str, Any] | None = None,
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
    wire = (
        delivery_wire
        if delivery_wire is not None
        else _wire_with_secret(record.run_id)
    )
    updated = RunRegistry(tasks_db_path).update_running_result(
        record.run_id,
        owner=owner,
        result={
            "formatted": {"answer": "partial"},
            "execution": {"report": {"state": "intermediate"}},
            "delivery_view": wire,
            "__parent_id": "drop-parent",
            "service_token": "drop-token",
        },
    )
    assert updated is True
    return record.execution_id, record.run_id, started.event_id


def _seed_ge_publication_row(
    tasks_db_path: str, *, exec_id: str, run_id: str
) -> None:
    with sqlite_transaction(tasks_db_path) as connection:
        ensure_ledger_schema(connection)
        ensure_publication_schema(connection)
        tx = Tx(
            connection,
            db_path=tasks_db_path,
            writer_id="test-seed",
            readonly=False,
            now=_DEADLINE - 10,
        )
        prepare_staged(
            tx,
            RunKey(
                owner_id="u1",
                parent_id="parent-stop-1",
                run_id=run_id,
                business_attempt=1,
                manifest_digest=_DIGEST_A,
                execution_id=exec_id,
                submission_id="sub-stop-1",
                parent_deadline_utc=_DEADLINE,
                late_delivery_window_seconds=600,
                late_delivery_max_attempts=3,
            ),
            (),
        )
        connection.commit()


def _assert_late_debit_stopped(tasks_db_path: str, run_id: str) -> None:
    with sqlite_transaction(tasks_db_path) as connection:
        tx = Tx(
            connection,
            db_path=tasks_db_path,
            writer_id="test-debit",
            readonly=False,
            now=_DEADLINE + 30,
        )
        grant = debit(
            tx,
            DeliveryKey(
                owner_id="u1",
                parent_id="parent-stop-1",
                business_attempt=1,
                manifest_digest=_DIGEST_A,
                target="web",
                child_id="child-1",
                source=1,
                category="supplemental",
                group_id="g-s",
                group_revision=1,
                group_digest=_DIGEST_B,
                run_id=run_id,
            ),
            now=_DEADLINE + 30,
            ctx=LateDeliveryContext(
                finalization_proofs=(
                    FileFinalizationProof(
                        candidate_id="cand-1",
                        digest=_DIGEST_B,
                        finalized_at=_DEADLINE - 5,
                    ),
                ),
            ),
        )
        assert not grant.valid
        assert grant.reason == "stop_pending_late_delivery"


async def test_v2_admission_rejects_unsupported_contract_and_controls(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unsupported version returns 406 and invalid controls return 422."""
    base_headers = execution_v2_headers(monkeypatch)
    v2_headers = {**base_headers, **_delivery_headers()}

    bad_ver = await api_client.post(
        "/v2/executions",
        headers={**base_headers, **_delivery_headers("9.9.9")},
        json=execution_v2_admission(execution_id="turn-v2-bad-ver"),
    )
    assert bad_ver.status_code == 406
    assert bad_ver.json()["error"]["code"] == "unsupported_delivery_contract"

    rejected_cases = (
        (
            "turn-v2-priv-ctrl",
            {"query": "rice", "delivery_controls": {"owner_secret": "leak"}},
            "forbidden_private_field",
        ),
        (
            "turn-v2-conflict-ctrl",
            {
                "__query": "please recompute this run",
                "delivery_controls": {"recompute": False},
            },
            "delivery_control_conflict",
        ),
        (
            "turn-v2-clarify-ctrl",
            {"query": "rice", "delivery_controls": {"reference_ids": []}},
            "delivery_control_clarification_required",
        ),
        (
            "turn-v2-mixed-clarify",
            {
                "query": "rice",
                "delivery_controls": {"recompute": True, "reference_ids": []},
            },
            "delivery_control_clarification_required",
        ),
        (
            "turn-v2-stop-on-admit",
            {
                "query": "rice",
                "delivery_controls": {"stop_pending_late_delivery": True},
            },
            "unsupported_delivery_control",
        ),
    )
    for exec_id, arguments, expected_code in rejected_cases:
        resp = await api_client.post(
            "/v2/executions",
            headers=v2_headers,
            json=execution_v2_admission(
                execution_id=exec_id, arguments=arguments
            ),
        )
        assert resp.status_code == 422, exec_id
        assert resp.json()["error"]["code"] == expected_code

    with sqlite_transaction(tasks_db_path) as connection:
        table = connection.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name = 'execution_commands_v2'"
        ).fetchone()
    assert table is None

    inactive_ok = await api_client.post(
        "/v2/executions",
        headers=v2_headers,
        json=execution_v2_admission(
            execution_id="turn-v2-inactive-ctrl",
            arguments={
                "query": "rice",
                "delivery_controls": {"recompute": False},
            },
        ),
    )
    assert inactive_ok.status_code == 202
    assert "delivery_controls" not in inactive_ok.json()


async def test_v2_admission_accepts_and_persists_independent_controls(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Recompute, reference_ids, and confirmation_id persist independently."""
    headers = {**execution_v2_headers(monkeypatch), **_delivery_headers()}
    store = SQLiteExecutionDeliveryStateStore(tasks_db_path)
    for exec_id, ctrl in (
        ("turn-v2-ctrl-recompute", {"recompute": True}),
        ("turn-v2-ctrl-ref", {"reference_ids": ["art-1", "art-2"]}),
        ("turn-v2-ctrl-confirm", {"confirmation_id": "conf-42"}),
        (
            "turn-v2-ctrl-all",
            {
                "recompute": True,
                "reference_ids": ["art-9"],
                "confirmation_id": "conf-9",
            },
        ),
    ):
        payload = execution_v2_admission(
            execution_id=exec_id,
            arguments={"query": "rice", "delivery_controls": ctrl},
        )
        resp = await api_client.post(
            "/v2/executions", headers=headers, json=payload
        )
        assert resp.status_code == 202
        assert resp.json()["delivery_controls"] == ctrl
        assert not find_transport_private_fields(resp.json())

        replay = await api_client.post(
            "/v2/executions", headers=headers, json=payload
        )
        assert replay.status_code == 202
        assert replay.json()["idempotent_replay"] is True
        assert replay.json()["delivery_controls"] == ctrl

        persisted = store.get(owner="u1", execution_id=exec_id)
        assert persisted is not None
        assert dict(persisted.admission_controls) == ctrl

    persisted_all = store.get(owner="u1", execution_id="turn-v2-ctrl-all")
    assert persisted_all is not None and persisted_all.run_id is not None
    with sqlite_transaction(tasks_db_path) as connection:
        connection.execute(
            "UPDATE runs SET status = 'running', result_json = ? "
            "WHERE run_id = ? AND user_id = ?",
            (
                json.dumps(
                    {
                        "formatted": {"answer": "ok"},
                        "execution": {},
                        "delivery_view": _wire_with_secret(
                            persisted_all.run_id
                        ),
                    }
                ),
                persisted_all.run_id,
                "u1",
            ),
        )
    projected = attach_v2_delivery_view(
        {"execution_id": "turn-v2-ctrl-all"},
        context=V2DeliveryContext(
            owner="u1",
            run_id=persisted_all.run_id,
            db_path=tasks_db_path,
            execution_id="turn-v2-ctrl-all",
        ),
        headers=_delivery_headers(),
    )
    assert {
        item["action"]
        for item in projected["delivery_view"]["control_intents"]
    } == {"recompute", "reference", "confirm"}


async def test_v2_readback_confirms_owner_idempotently_and_clears_bot_ready(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner readback persists first timestamp and clears bot_ready hold."""
    actor = Actor(actor_id="u1", role="owner", consumer=make_v2_consumer())
    seed_wire = {
        **project(bot_ready_run_view("placeholder"), actor).to_wire_dict(),
        "owner_secret": "drop-me",
    }
    exec_id, run_id, _ = _seed_v2_with_delivery(
        tasks_db_path,
        execution_id="turn-v2-readback-ok",
        delivery_wire=seed_wire,
    )
    owner_headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers(),
    }

    before_dv = (
        await api_client.get(
            f"/v2/executions/{exec_id}", headers=owner_headers
        )
    ).json()["delivery_view"]
    assert before_dv["web_owner_readable"] is False
    assert before_dv["complete"] is False
    assert before_dv["axes"]["service"] == "unknown"

    first = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/readback",
        headers=owner_headers,
        json={
            "web_owner_readable": True,
            "web_effective_at": "2026-12-25T12:00:00Z",
        },
    )
    assert first.status_code == 200
    body = first.json()
    assert (body["execution_id"], body["run_id"]) == (exec_id, run_id)
    assert body["web_owner_readable"] is True
    assert body["web_effective_at"] == "2026-12-25T12:00:00Z"
    assert body["idempotent_replay"] is False
    assert not find_transport_private_fields(body)
    dv = body["delivery_view"]
    assert dv["complete"] is True and dv["axes"]["delivery"] == "complete"
    assert dv["axes"]["service"] == "success" and dv["service"] == "success"
    assert not assert_no_consumer_conflation(dv)

    resp = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/readback",
        headers=owner_headers,
        json={
            "web_owner_readable": True,
            "web_effective_at": "2026-12-25T14:30:00+00:00",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["idempotent_replay"] is True
    assert resp.json()["web_effective_at"] == "2026-12-25T12:00:00Z"

    resp = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/readback",
        headers=execution_v2_headers(monkeypatch, owner="u1"),
        json={"web_owner_readable": True},
    )
    assert resp.status_code == 200 and "delivery_view" not in resp.json()

    after_dv = (
        await api_client.get(
            f"/v2/executions/{exec_id}", headers=owner_headers
        )
    ).json()["delivery_view"]
    assert after_dv["web_owner_readable"] is True
    assert after_dv["complete"] is True
    assert after_dv["axes"]["service"] == "success"

    exec_def, _, _ = _seed_v2_with_delivery(
        tasks_db_path,
        execution_id="turn-v2-readback-default-ts",
        delivery_wire=seed_wire,
    )
    resp = await api_client.post(
        f"/v2/executions/{exec_def}/delivery/readback",
        headers=owner_headers,
        json={"web_owner_readable": True},
    )
    assert resp.status_code == 200
    assert resp.json()["web_effective_at"].endswith("Z")


async def test_v2_readback_rejects_bad_payloads_and_outsiders(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readback enforces 406, 422 validation, 25 private keys, and 404."""
    exec_id, _, _ = _seed_v2_with_delivery(
        tasks_db_path, execution_id="turn-v2-readback-guards"
    )
    owner_headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers(),
    }

    bad_ver = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/readback",
        headers={
            **execution_v2_headers(monkeypatch, owner="u1"),
            **_delivery_headers("9.9.9"),
        },
        json={"web_owner_readable": False},
    )
    assert bad_ver.status_code == 406

    bad_payloads = (
        (b"", "invalid_readback_payload"),
        (b"{bad", "invalid_readback_payload"),
        (b"[]", "invalid_readback_payload"),
        (b'{"web_owner_readable":false}', "invalid_readback_payload"),
        (b'{"web_owner_readable":"true"}', "invalid_readback_payload"),
        (b'{"web_owner_readable":true,"extra":1}', "invalid_readback_payload"),
        (
            b'{"web_owner_readable":true,"web_effective_at":"bad"}',
            "invalid_timestamp",
        ),
        (
            b'{"web_owner_readable":true,"web_effective_at":"2026-12-25"}',
            "invalid_timestamp",
        ),
        (
            b'{"web_owner_readable":true,'
            b'"web_effective_at":"2026-12-25T12:00:00"}',
            "invalid_timestamp",
        ),
        (
            b'{"web_owner_readable":true,'
            b'"web_effective_at":"2026-12-25T12:00:00+08:00"}',
            "invalid_timestamp",
        ),
        (
            b'{"web_owner_readable":true,"web_effective_at":1766538000}',
            "invalid_timestamp",
        ),
    )
    for raw_bytes, code in bad_payloads:
        resp = await api_client.post(
            f"/v2/executions/{exec_id}/delivery/readback",
            headers={**owner_headers, "Content-Type": "application/json"},
            content=raw_bytes,
        )
        assert resp.status_code == 422, raw_bytes
        assert resp.json()["error"]["code"] == code

    for private_key in sorted(FORBIDDEN_MCP_SCHEMA_FIELDS):
        priv_resp = await api_client.post(
            f"/v2/executions/{exec_id}/delivery/readback",
            headers=owner_headers,
            json={"web_owner_readable": True, private_key: "leak"},
        )
        assert priv_resp.status_code == 422, private_key
        assert priv_resp.json()["error"]["code"] == "forbidden_private_field"

    for foreign_owner in ("outsider-u2", "delegated-file-holder-u3"):
        denied = await api_client.post(
            f"/v2/executions/{exec_id}/delivery/readback",
            headers={
                **execution_v2_headers(monkeypatch, owner=foreign_owner),
                **_delivery_headers(),
            },
            json={"web_owner_readable": True},
        )
        assert denied.status_code == 404
    assert (
        SQLiteExecutionDeliveryStateStore(tasks_db_path).get(
            owner="u1", execution_id=exec_id
        )
        is None
    )


async def test_v2_readback_preserves_anti_conflation_invariants(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Readback never turns failed/late_supplemented/retracted/legacy ok."""
    exec_id, _, _ = _seed_v2_with_delivery(
        tasks_db_path, execution_id="turn-v2-readback-failed"
    )
    owner_headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers(),
    }

    failed_rb = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/readback",
        headers=owner_headers,
        json={"web_owner_readable": True},
    )
    assert failed_rb.status_code == 200
    failed_dv = failed_rb.json()["delivery_view"]
    assert failed_dv["web_owner_readable"] is True
    assert failed_dv["complete"] is False
    assert failed_dv["axes"]["delivery"] == "late_supplemented"
    assert failed_dv["axes"]["service"] == "failed"
    assert failed_dv["historical_service"] == "failed"
    assert failed_dv["reusable"] is False
    assert not assert_no_consumer_conflation(failed_dv)

    actor = Actor(actor_id="u1", role="owner", consumer=make_v2_consumer())
    for suffix, overrides, expected_reuse in (
        ("retracted", {"retracted": True}, "invalidated"),
        ("hold", {"isolated_hold": True}, "invalidated"),
        ("legacy", {"legacy_record": True}, "historical_only"),
    ):
        eid, _, _ = _seed_v2_with_delivery(
            tasks_db_path,
            execution_id=f"turn-v2-rb-{suffix}",
            delivery_wire=project(
                bot_ready_run_view(f"run-{suffix}", **overrides), actor
            ).to_wire_dict(),
        )
        rb = await api_client.post(
            f"/v2/executions/{eid}/delivery/readback",
            headers=owner_headers,
            json={"web_owner_readable": True},
        )
        assert rb.status_code == 200
        rdv = rb.json()["delivery_view"]
        assert rdv["reusable"] is False
        assert rdv["axes"]["reuse"] == expected_reuse
        if suffix in {"retracted", "hold"}:
            assert rdv["complete"] is False and rdv["can_download"] is False
        assert not assert_no_consumer_conflation(rdv)


async def test_v2_stop_late_delivery_guards_and_outsiders(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop-late-delivery enforces 406, 422 payload/private keys, and 404."""
    exec_id, _, _ = _seed_v2_with_delivery(
        tasks_db_path, execution_id="turn-v2-stop-guards"
    )
    owner_headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers(),
    }

    bad_ver = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
        headers={
            **execution_v2_headers(monkeypatch, owner="u1"),
            **_delivery_headers("9.9.9"),
        },
        json={},
    )
    assert bad_ver.status_code == 406

    bad_cases = (
        (b"{bad", "invalid_delivery_controls"),
        (b"[]", "invalid_delivery_controls"),
        (b'{"stop_pending_late_delivery":false}', "invalid_delivery_controls"),
        (b'{"stop_pending_late_delivery":"yes"}', "invalid_type"),
        (b'{"unknown_key":true}', "invalid_delivery_controls"),
        (b'{"reason":"   "}', "invalid_delivery_controls"),
        (
            json.dumps({"reason": "x" * 513}).encode(),
            "invalid_delivery_controls",
        ),
    )
    for raw_bytes, code in bad_cases:
        resp = await api_client.post(
            f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
            headers={**owner_headers, "Content-Type": "application/json"},
            content=raw_bytes,
        )
        assert resp.status_code == 422, raw_bytes
        assert resp.json()["error"]["code"] == code

    for private_key in sorted(FORBIDDEN_MCP_SCHEMA_FIELDS):
        priv_resp = await api_client.post(
            f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
            headers=owner_headers,
            json={private_key: "leak"},
        )
        assert priv_resp.status_code == 422, private_key
        assert priv_resp.json()["error"]["code"] == "forbidden_private_field"

    for foreign_owner in ("outsider-u2", "delegated-file-holder-u3"):
        denied = await api_client.post(
            f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
            headers={
                **execution_v2_headers(monkeypatch, owner=foreign_owner),
                **_delivery_headers(),
            },
            json={},
        )
        assert denied.status_code == 404
    assert (
        SQLiteExecutionDeliveryStateStore(tasks_db_path).get(
            owner="u1", execution_id=exec_id
        )
        is None
    )


async def test_v2_stop_late_delivery_is_idempotent_immutable_and_synced(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stop-late-delivery suppresses late grants while keeping history safe."""
    exec_id, run_id, _ = _seed_v2_with_delivery(
        tasks_db_path, execution_id="turn-v2-stop-late-1"
    )
    _seed_ge_publication_row(tasks_db_path, exec_id=exec_id, run_id=run_id)
    owner_headers = {
        **execution_v2_headers(monkeypatch, owner="u1"),
        **_delivery_headers(),
    }

    before_dv = (
        await api_client.get(
            f"/v2/executions/{exec_id}", headers=owner_headers
        )
    ).json()["delivery_view"]
    first = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
        headers=owner_headers,
        json={"stop_pending_late_delivery": True, "reason": "owner_stopped"},
    )
    assert first.status_code == 200
    body = first.json()
    assert (body["execution_id"], body["run_id"]) == (exec_id, run_id)
    assert body["pending_late_delivery_stopped"] is True
    assert body["stop_pending_late_delivery_at"].endswith("Z")
    assert body["idempotent_replay"] is False
    assert not find_transport_private_fields(body)

    after_dv = body["delivery_view"]
    assert after_dv["pending_late_delivery_stopped"] is True
    assert after_dv["late_delivery_eligible"] is False
    assert after_dv["axes"]["delivery"] == "stopped"
    for immutable_key in (
        "historical_service",
        "original_run_status",
        "formal_groups",
        "formal_files",
        "supplements",
    ):
        assert after_dv[immutable_key] == before_dv[immutable_key]
    assert after_dv["axes"]["service"] == before_dv["axes"]["service"]
    assert after_dv["axes"]["execution"] == before_dv["axes"]["execution"]
    assert not assert_no_consumer_conflation(after_dv)

    replay = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
        headers=owner_headers,
    )
    assert replay.status_code == 200
    assert replay.json()["idempotent_replay"] is True
    assert (
        replay.json()["stop_pending_late_delivery_at"]
        == body["stop_pending_late_delivery_at"]
    )

    legacy = await api_client.post(
        f"/v2/executions/{exec_id}/delivery/stop-late-delivery",
        headers=execution_v2_headers(monkeypatch, owner="u1"),
    )
    assert legacy.status_code == 200
    assert "delivery_view" not in legacy.json()

    _assert_late_debit_stopped(tasks_db_path, run_id)


async def test_v2_snapshot_gates_delivery_view_by_headers(
    api_client: httpx.AsyncClient,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Legacy callers omit delivery_view; negotiated callers get gated view."""
    exec_id, _run_id, _event_id = _seed_v2_with_delivery(tasks_db_path)
    base_headers = execution_v2_headers(monkeypatch, owner="u1")

    legacy = await api_client.get(
        f"/v2/executions/{exec_id}", headers=base_headers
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
    assert "supplements" not in low_view and "owner_secret" not in low_view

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
    assert full_view["supplements"] and full_view["complete"] is False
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
        f"/v2/executions/{exec_id}/events", headers=headers
    )
    assert events_resp.status_code == 200 and events_resp.json()["items"]

    detail_resp = await api_client.get(
        f"/v2/executions/{exec_id}/events/{event_id}", headers=headers
    )
    assert detail_resp.status_code == 200
    assert detail_resp.json()["event_id"] == event_id

    stream_resp = await api_client.get(
        f"/v2/executions/{exec_id}/events/stream", headers=headers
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
    """Every V2 read, stream, action, cancel, and delivery route gives 406."""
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

    for path, body in (
        (
            f"/v2/executions/{exec_id}/actions",
            {
                "action_id": "act-1",
                "expected_revision": 0,
                "surface_id": "surf-1",
                "widget": "confirm",
                "payload": {"confirmed": True},
            },
        ),
        (
            f"/v2/executions/{exec_id}/cancel",
            {
                "request_id": "req-1",
                "expected_revision": 0,
                "reason": "user_requested",
            },
        ),
        (
            f"/v2/executions/{exec_id}/delivery/readback",
            {"web_owner_readable": True},
        ),
        (f"/v2/executions/{exec_id}/delivery/stop-late-delivery", {}),
    ):
        resp = await api_client.post(path, headers=headers, json=body)
        assert resp.status_code == 406, path
