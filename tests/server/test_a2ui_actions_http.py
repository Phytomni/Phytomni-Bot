# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""HTTP tests for ``POST /v1/runs/{run_id}/a2ui-actions``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.support.a2ui_contract_fakes import (
    cancelled_response,
    confirm_surface,
    gene_id_form_props,
    post_a2ui_action,
)
from tests.support.execution_v2_api import execution_v2_headers
from tests.support.http_execution_fixtures import seed_waiting_execution

from mcp_server_phytomni.agents.chat.a2ui_graph import _CANCEL_MESSAGE
from mcp_server_phytomni.agents.shared.a2ui import A2UI_CATALOG_VERSION
from mcp_server_phytomni.api import app as api_app_module
from mcp_server_phytomni.api.lifecycle_contract import (
    build_agent_run_response,
    empty_agent_result,
)
from mcp_server_phytomni.runtime.checkpoint_instrumentation_v2 import (
    record_projected_input_required,
)
from mcp_server_phytomni.runtime.decision_events import (
    list_decision_events,
    record_decision_event,
    resolve_run_attribution,
)
from mcp_server_phytomni.runtime.execution_entrypoint_v2 import (
    invoke_public_agent,
)
from mcp_server_phytomni.runtime.execution_journal_v2 import ExecutionStatus
from mcp_server_phytomni.runtime.execution_reservation_v2 import (
    SQLiteExecutionReservationRepository,
)
from mcp_server_phytomni.runtime.run_registry import (
    RunOutcome,
    RunRegistry,
    RunSpec,
    local_run_spec,
)

pytestmark = pytest.mark.server

_CONFIRM_ROOT = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "contracts"
    / "a2ui"
    / "chat_confirm"
)


@pytest.fixture(autouse=True)
def _checkpoint_available(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make seeded HTTP pauses expose the graph checkpoint seam."""

    async def _has_checkpoint(_app: Any, _thread_id: str) -> bool:
        return True

    monkeypatch.setattr(
        api_app_module, "_has_graph_checkpoint", _has_checkpoint
    )


def _open_surface(surface_id: str) -> dict[str, Any]:
    """Build a paused confirm surface stored on the run row."""
    surface = confirm_surface(surface_id)
    surface["catalog_version"] = A2UI_CATALOG_VERSION
    return surface


def _seed_a2ui_run(
    tasks_db_path: str,
    *,
    run_id: str,
    surface_id: str,
    status: str = "input_required",
    user_id: str = "u1",
) -> str:
    """Seed a chat run paused on an A2UI confirm surface."""
    result = {
        "interrupt": {
            "thread_id": run_id,
            "draft": {"a2ui": _open_surface(surface_id)},
        },
        "status": "input_required",
    }
    if status != "input_required":
        RunRegistry(tasks_db_path).create_run(
            RunSpec(
                run_id=run_id,
                user_id=user_id,
                agent="chat",
                origin="local",
            ),
            outcome=RunOutcome(status=status, result=result),
        )
        return run_id
    return _seed_runtime_a2ui_run(
        tasks_db_path,
        run_id=run_id,
        user_id=user_id,
        agent="chat",
        result=result,
    )


def _seed_runtime_a2ui_run(
    tasks_db_path: str,
    *,
    run_id: str,
    user_id: str,
    agent: str,
    result: dict[str, Any],
) -> str:
    """Seed a canonical V2 execution paused at an A2UI boundary."""
    seed_waiting_execution(
        tasks_db_path,
        run_id=run_id,
        owner=user_id,
        agent=agent,
        result=result,
    )
    return run_id


def _action_body(
    *,
    run_id: str,
    surface_id: str,
    accepted: bool,
) -> dict[str, Any]:
    """Build a confirm action envelope for the HTTP route."""
    return {
        "run_id": run_id,
        "surface_id": surface_id,
        "widget": "confirm",
        "action_id": "act-confirm",
        "payload": {"accepted": accepted},
    }


def _accepted_final_state() -> dict[str, Any]:
    """Terminal graph state after an accepted confirm resume."""
    return {
        "response": {
            "choices": [
                {
                    "message": {
                        "content": "Analysis complete.",
                        "follow_up_questions": [],
                    }
                }
            ]
        },
        "a2ui_surface": _open_surface("sfc-accepted"),
    }


def _large_succeeded_response(run_id: str) -> dict[str, Any]:
    """Build a valid terminal response large enough for the size guard."""
    result = empty_agent_result()
    result["formatted"]["answer"] = "x" * (1_048_576 + 1)
    return build_agent_run_response(
        run_id=run_id,
        agent="chat",
        status="succeeded",
        task_ids=(),
        result=result,
        persisted=True,
    )


async def test_a2ui_action_accept_succeeds(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Accepted confirm resumes through the kernel and settles success."""
    uplink = json.loads(
        (_CONFIRM_ROOT / "uplink_accept.json").read_text(encoding="utf-8")
    )
    golden = json.loads(
        (_CONFIRM_ROOT / "success_accept.json").read_text(encoding="utf-8")
    )
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id=uplink["run_id"],
        surface_id=uplink["surface_id"],
    )
    calls: list[tuple[Any, ...]] = []

    async def _fake_resume(
        app: Any,
        thread_id: str,
        resume_payload: dict[str, Any],
    ) -> dict[str, Any]:
        calls.append((app, thread_id, resume_payload))
        return _accepted_final_state()

    monkeypatch.setattr(api_app_module, "_resume_paused_run", _fake_resume)

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=uplink,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["result"]["formatted"]["answer"] == "Analysis complete."
    assert body["status"] == golden["status"]
    surface = body["result"]["a2ui"]
    expected = golden["result"]["a2ui"]
    for key in ("catalog_version", "widget", "surface_id"):
        assert surface[key] == expected[key]
    for key in ("status", "accepted"):
        assert surface["props"][key] == expected["props"][key]
    assert body["result"]["a2ui"]["props"]["status"] == "submitted"
    assert body["result"]["a2ui"]["props"]["accepted"] is True
    assert len(calls) == 1
    assert calls[0][1] == run_id
    assert calls[0][2]["accepted"] is True

    fetched = await api_client.get(
        f"/v1/runs/{run_id}",
        headers={"Authorization": f"Bearer {issued_api_key}"},
    )
    assert fetched.json()["status"] == "succeeded"


async def test_a2ui_action_reject_cancels_without_llm(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rejected confirm settles the short cancel message."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-reject",
        surface_id="sfc-open-reject",
    )

    async def _fake_resume(
        _app: Any,
        _thread_id: str,
        _resume_payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            **cancelled_response(_CANCEL_MESSAGE),
            "a2ui_surface": _open_surface("sfc-open-reject"),
        }

    monkeypatch.setattr(api_app_module, "_resume_paused_run", _fake_resume)

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-open-reject",
            accepted=False,
        ),
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["result"]["formatted"]["answer"] == _CANCEL_MESSAGE
    assert body["result"]["a2ui"]["props"]["accepted"] is False


async def test_a2ui_action_oversized_body_returns_413(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
) -> None:
    """Direct A2UI callers cannot send a body above the Web-compatible cap."""
    response = await api_client.post(
        "/v1/runs/run-a2ui-oversized/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json={
            "surface_id": "surface-1",
            "widget": "form",
            "action_id": "action-1",
            "run_id": "run-a2ui-oversized",
            "payload": {
                "fields": {
                    f"field-{index}": "x" * 4_096 for index in range(16)
                }
            },
        },
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_a2ui_action_oversized_response_returns_413(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A2UI resume responses are capped before they reach the wire."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-large-response",
        surface_id="sfc-large-response",
    )

    async def _large_resume(**kwargs: Any) -> tuple[dict[str, Any], int]:
        return _large_succeeded_response(str(kwargs["run_id"])), 200

    monkeypatch.setattr(api_app_module, "_resume_a2ui_run", _large_resume)
    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-large-response",
            accepted=True,
        ),
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


async def test_a2ui_action_wrong_widget_returns_400(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Body widget must match the open interrupt draft surface."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-wrong-widget",
        surface_id="sfc-open-widget",
    )

    response = await post_a2ui_action(
        api_client,
        issued_api_key,
        run_id=run_id,
        surface_id="sfc-open-widget",
        widget="form",
        action_id="act-form",
        payload={"fields": {"name": "x"}},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_argument"
    assert response.json()["error"]["message"] == "invalid request"


async def test_a2ui_action_wrong_surface_returns_409(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Body surface_id must match the open interrupt draft."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-wrong-surface",
        surface_id="sfc-open-real",
    )

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-other",
            accepted=True,
        ),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "run_state_conflict"


async def test_a2ui_action_not_input_required_returns_409(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Only paused runs accept A2UI actions."""
    run_id = "run-a2ui-terminal"
    RunRegistry(tasks_db_path).create_run(
        local_run_spec(run_id, "u1", "chat"),
        outcome=RunOutcome(
            status="succeeded",
            result={"formatted": {"answer": "done"}},
        ),
    )

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-terminal",
            accepted=True,
        ),
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "run_state_conflict"
    assert error["message"] == "request conflicts with current state"
    assert error["request_id"]


async def test_a2ui_action_other_owner_returns_404(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Runs owned by another user are invisible."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-foreign",
        surface_id="sfc-foreign",
        user_id="other-user",
    )

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-foreign",
            accepted=True,
        ),
    )

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "not_found"
    assert error["message"] == "resource not found"
    assert error["request_id"]
    assert run_id not in response.text


async def test_a2ui_action_kernel_spy_calls_aresume_graph(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The HTTP adapter must resume via the shared kernel helper."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-spy",
        surface_id="sfc-spy",
    )
    calls: list[tuple[Any, ...]] = []

    async def _spy_resume(
        app: Any,
        thread_id: str,
        resume_payload: dict[str, Any],
    ) -> dict[str, Any]:
        calls.append((app, thread_id, resume_payload))
        return _accepted_final_state()

    monkeypatch.setattr(api_app_module, "_resume_paused_run", _spy_resume)

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-spy",
            accepted=True,
        ),
    )

    assert response.status_code == 200
    assert len(calls) == 1


async def test_a2ui_action_duplicate_after_success_returns_409(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second identical POST after success is rejected."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-duplicate",
        surface_id="sfc-dup",
    )

    async def _fake_resume(
        _app: Any,
        _thread_id: str,
        _resume_payload: dict[str, Any],
    ) -> dict[str, Any]:
        return _accepted_final_state()

    monkeypatch.setattr(api_app_module, "_resume_paused_run", _fake_resume)

    body = _action_body(
        run_id=run_id,
        surface_id="sfc-dup",
        accepted=True,
    )
    first = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=body,
    )
    assert first.status_code == 200
    assert first.json()["status"] == "succeeded"

    second = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=body,
    )

    assert second.status_code == 409
    assert second.json()["error"]["code"] == "a2ui_action_conflict"


async def test_a2ui_action_path_body_run_id_mismatch_returns_400(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Path run_id must match the body run_id echo."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-mismatch",
        surface_id="sfc-mismatch",
    )

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id="run-a2ui-other",
            surface_id="sfc-mismatch",
            accepted=True,
        ),
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_argument"
    assert response.json()["error"]["message"] == "invalid request"


async def test_a2ui_action_invalid_confirm_payload_returns_400(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Confirm actions require an accepted boolean in the payload."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-bad-payload",
        surface_id="sfc-bad-payload",
    )

    response = await post_a2ui_action(
        api_client,
        issued_api_key,
        run_id=run_id,
        surface_id="sfc-bad-payload",
        widget="confirm",
        action_id="act-confirm",
        payload={},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_argument"
    assert response.json()["error"]["message"] == "invalid request"


async def test_a2ui_action_no_checkpoint_returns_409(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing LangGraph checkpoint surfaces as a 409 conflict."""
    run_id = _seed_a2ui_run(
        tasks_db_path,
        run_id="run-a2ui-no-checkpoint",
        surface_id="sfc-no-checkpoint",
    )

    async def _no_checkpoint(_app: Any, _thread_id: str) -> bool:
        return False

    monkeypatch.setattr(
        api_app_module,
        "_has_graph_checkpoint",
        _no_checkpoint,
    )

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-no-checkpoint",
            accepted=True,
        ),
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "checkpoint_not_available"
    assert error["message"] == "This input request is no longer available."
    assert error["stage"] == "resume_checkpoint"
    assert error["retryable"] is False
    assert (
        RunRegistry(tasks_db_path).list_a2ui_actions(owner="u1", run_id=run_id)
        == []
    )


def _open_form_surface(surface_id: str) -> dict[str, Any]:
    """Build a paused form surface stored on the run row."""
    return {
        "catalog_version": A2UI_CATALOG_VERSION,
        "surface_id": surface_id,
        "widget": "form",
        "props": {
            "title": "Form",
            "fields": [
                {
                    "name": "value",
                    "label": "Value",
                    "type": "text",
                    "required": True,
                }
            ],
        },
    }


def _seed_form_result(run_id: str, draft: dict[str, Any]) -> dict[str, Any]:
    return {
        "interrupt": {"thread_id": run_id, "draft": draft},
        "status": "input_required",
    }


def _seed_a2ui_form_run(
    tasks_db_path: str, *, run_id: str, surface_id: str, user_id: str = "u1"
) -> str:
    """Seed a chat run paused on an A2UI form surface."""
    res = _seed_form_result(run_id, {"a2ui": _open_form_surface(surface_id)})
    return _seed_runtime_a2ui_run(
        tasks_db_path, run_id=run_id, user_id=user_id, agent="chat", result=res
    )


def _seed_review_a2ui_form_run(
    db: str, *, run_id: str, surface_id: str, user_id: str = "u1"
) -> str:
    """Seed a review run paused on an A2UI form surface."""
    sfc = _open_review_form_surface(surface_id)
    res = _seed_form_result(run_id, {"draft": "gene", "a2ui": sfc})
    return _seed_runtime_a2ui_run(
        db, run_id=run_id, user_id=user_id, agent="review", result=res
    )


def _form_submitted_final_state() -> dict[str, Any]:
    """Terminal graph state after a submitted form resume."""
    return {
        "response": {
            "choices": [
                {
                    "message": {
                        "content": "Got form.",
                        "follow_up_questions": [],
                    }
                }
            ]
        },
        "a2ui_surface": _open_form_surface("sfc-form-submit"),
    }


async def test_a2ui_action_form_submit_succeeds(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Form submit resumes and returns submitted fields on result.a2ui."""
    run_id = _seed_a2ui_form_run(
        tasks_db_path,
        run_id="run-a2ui-form-submit",
        surface_id="sfc-open-form-submit",
    )
    calls: list[tuple[Any, ...]] = []

    async def _fake_resume(
        app: Any,
        thread_id: str,
        resume_payload: dict[str, Any],
    ) -> dict[str, Any]:
        calls.append((app, thread_id, resume_payload))
        return _form_submitted_final_state()

    monkeypatch.setattr(api_app_module, "_resume_paused_run", _fake_resume)

    response = await post_a2ui_action(
        api_client,
        issued_api_key,
        run_id=run_id,
        surface_id="sfc-open-form-submit",
        widget="form",
        action_id="act-form-submit",
        payload={"fields": {"value": "AT1G01010"}},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["result"]["formatted"]["answer"] == "Got form."
    assert body["result"]["a2ui"]["props"]["status"] == "submitted"
    assert body["result"]["a2ui"]["props"]["fields"] == {"value": "AT1G01010"}
    assert len(calls) == 1
    assert calls[0][1] == run_id
    assert calls[0][2]["fields"] == {"value": "AT1G01010"}


async def test_a2ui_action_form_cancel_succeeds(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Form cancel returns cancelled submitted snapshot + cancel answer."""
    run_id = _seed_a2ui_form_run(
        tasks_db_path,
        run_id="run-a2ui-form-cancel",
        surface_id="sfc-open-form-cancel",
    )

    async def _fake_resume(
        _app: Any,
        _thread_id: str,
        _resume_payload: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            **cancelled_response(_CANCEL_MESSAGE),
            "a2ui_surface": _open_form_surface("sfc-open-form-cancel"),
        }

    monkeypatch.setattr(api_app_module, "_resume_paused_run", _fake_resume)

    response = await post_a2ui_action(
        api_client,
        issued_api_key,
        run_id=run_id,
        surface_id="sfc-open-form-cancel",
        widget="form",
        action_id="act-form-cancel",
        payload={"cancelled": True},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "succeeded"
    assert body["result"]["formatted"]["answer"] == _CANCEL_MESSAGE
    assert body["result"]["a2ui"]["props"]["cancelled"] is True


async def test_a2ui_action_missing_draft_surface_returns_409(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
) -> None:
    """Runs paused without an a2ui draft cannot accept actions."""
    run_id = "run-a2ui-no-draft"
    RunRegistry(tasks_db_path).create_run(
        RunSpec(
            run_id=run_id,
            user_id="u1",
            agent="chat",
            origin="local",
        ),
        outcome=RunOutcome(
            status="input_required",
            result={
                "interrupt": {
                    "thread_id": run_id,
                    "draft": {"summary": "not a2ui"},
                },
                "status": "input_required",
            },
        ),
    )

    response = await api_client.post(
        f"/v1/runs/{run_id}/a2ui-actions",
        headers={"Authorization": f"Bearer {issued_api_key}"},
        json=_action_body(
            run_id=run_id,
            surface_id="sfc-missing",
            accepted=True,
        ),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "run_state_conflict"


def _open_review_form_surface(surface_id: str) -> dict[str, Any]:
    """Build a paused Review form surface stored on the run row."""
    return {
        "catalog_version": A2UI_CATALOG_VERSION,
        "surface_id": surface_id,
        "widget": "form",
        "props": gene_id_form_props(),
    }


def _assert_chain(
    db: str, app: str, end: str, *, mode: str = "chat", **kw: Any
) -> None:
    p = ("proposal", "agent_proposal", "propose")
    ed = ("approval", "human_override", "edit")
    pre = [ed] if mode == "rev1" else ([p, ed] if mode == "rev2" else [p])
    want = pre + [
        ("approval", "human_override", app),
        ("resume", "explicit_user", app),
        ("execution", "predetermined_rule", end),
    ]
    got = [
        (e.stage, e.actor, e.action)
        for e in list_decision_events(db_path=db, **kw)
    ]
    assert got == want


def _install_decision_resume_mock(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _fake(_a: Any, tid: str, _p: dict[str, Any]) -> dict[str, Any]:
        if tid in {"run-dec-fail", "run-v2-fail"}:
            raise RuntimeError("boom")
        if tid == "run-dec-rej":
            return cancelled_response(_CANCEL_MESSAGE) | {
                "a2ui_surface": _open_surface("sfc-dec-rej")
            }
        if tid in {"run-dec-rev", "run-v2-rev2"}:
            return {"final_response": {"answer": "OK"}, "all_raw_doc_list": []}
        return _accepted_final_state()

    async def _fmt(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"formatted": {"answer": "OK"}, "raw": None}

    monkeypatch.setattr(api_app_module, "_review_stream_app", object)
    monkeypatch.setattr(api_app_module, "_resume_paused_run", _fake)
    monkeypatch.setattr(api_app_module, "_format_review_result", _fmt)


async def _run_v1_decision_cases(
    client: httpx.AsyncClient, db: str, hdrs: dict[str, str]
) -> None:
    for rid, acc, code, end_act in (
        ("run-dec-ok", True, 200, "execute"),
        ("run-dec-rej", False, 200, "cancel"),
        ("run-dec-fail", True, 500, "fail"),
    ):
        sid = f"sfc-{rid}"
        _seed_a2ui_run(db, run_id=rid, surface_id=sid)
        body = _action_body(run_id=rid, surface_id=sid, accepted=acc)
        url = f"/v1/runs/{rid}/a2ui-actions"
        r = await client.post(url, headers=hdrs, json=body)
        assert r.status_code == code
        if rid == "run-dec-ok":
            r2 = await client.post(url, headers=hdrs, json=body)
            assert r2.status_code == 409
        _assert_chain(db, "approve" if acc else "reject", end_act, run_id=rid)
        attr = resolve_run_attribution(run_id=rid, db_path=db)
        assert attr.executed is (end_act == "execute")


async def _seed_v2_pause_case(db: str, rid: str, is_rev: bool) -> int:
    eid, sfc = f"exec-{rid}", f"sfc-{rid}"

    async def _pause() -> tuple[dict[str, object], int]:
        obj = _open_review_form_surface(sfc) if is_rev else _open_surface(sfc)
        res: dict[str, object] = {
            "interrupt": {"thread_id": rid, "draft": {"a2ui": obj}},
            "status": "input_required",
        }
        RunRegistry(db).update_active_result(rid, owner="u1", result=res)
        record_projected_input_required(res)
        return {"status": "input_required"}, 200

    await invoke_public_agent(
        db_path=db,
        owner="u1",
        execution_id=eid,
        agent_slug="review" if is_rev else "chat",
        arguments={"query": "pause"},
        transport="v2_test",
        call=_pause,
        run_id=rid,
        status_mapper=lambda _v: ExecutionStatus.WAITING_INPUT,
    )
    if rid == "run-v2-rev2":
        record_decision_event(
            stage="proposal",
            actor="agent_proposal",
            action="propose",
            revision=2,
            execution_id=eid,
            run_id=rid,
            summary_digest="proposal:review:round=2:sha256:aaa",
            db_path=db,
        )
    repo = SQLiteExecutionReservationRepository(db)
    return repo.get(owner="u1", execution_id=eid).supervisor_revision


async def _run_v2_action_case(
    client: httpx.AsyncClient,
    db: str,
    hdrs: dict[str, str],
    case: tuple[str, int, str],
) -> None:
    rid, code, end = case
    eid, is_rev = f"exec-{rid}", rid == "run-v2-rev2"
    exp = await _seed_v2_pause_case(db, rid, is_rev)
    body = {
        "action_id": f"op-{rid}",
        "expected_revision": exp,
        "surface_id": f"sfc-{rid}",
        "widget": "form" if is_rev else "confirm",
        "payload": (
            {"fields": {"gene_id": "AT1G01010"}}
            if is_rev
            else {"accepted": True}
        ),
    }
    r = await client.post(
        f"/v2/executions/{eid}/actions", headers=hdrs, json=body
    )
    assert r.status_code == code
    mode = "rev2" if is_rev else "chat"
    _assert_chain(db, "approve", end, mode=mode, execution_id=eid)


async def test_a2ui_actions_and_v2_resume_record_distinct_decision_events(
    api_client: httpx.AsyncClient,
    issued_api_key: str,
    tasks_db_path: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """V1 A2UI, review resume, and V2 actions preserve decision lineage."""
    _install_decision_resume_mock(monkeypatch)
    hdrs = {"Authorization": f"Bearer {issued_api_key}"}
    await _run_v1_decision_cases(api_client, tasks_db_path, hdrs)
    rev = "run-dec-rev"
    _seed_review_a2ui_form_run(
        tasks_db_path, run_id=rev, surface_id="sfc-dec-rev"
    )
    r = await api_client.post(
        f"/v1/runs/{rev}/resume",
        headers=hdrs,
        json={"approved": True, "edits": "Edited B"},
    )
    assert r.status_code == 200
    _assert_chain(tasks_db_path, "approve", "execute", mode="rev1", run_id=rev)
    v2_hdrs = execution_v2_headers(monkeypatch, owner="u1")
    for case in (
        ("run-v2-ok", 202, "execute"),
        ("run-v2-fail", 500, "fail"),
        ("run-v2-rev2", 202, "execute"),
    ):
        await _run_v2_action_case(api_client, tasks_db_path, v2_hdrs, case)
