# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Live e2e: manual archive retry never resubmits Analyst science.

Always-on nightly coverage boots the guarded real-OBS delivery harness with
three injected archive publication failures, proves automatic attempts exhaust
cleanly into a retryable failure, and confirms ``POST .../delivery/retry``
reuses the same child tasks and inventory digest to publish a real OBS ZIP.

The 1h-48h live-HPC variant remains available on demand when
``PHYTOMNI_E2E_RUN_LONG_TERMINAL_DELIVERY=1`` is explicitly set.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

import httpx
import pytest
import pytest_asyncio

from mcp_server_phytomni.storage.path_policy import IdFactory, RunIdentity

from .helpers.api_server import (
    ApiServer,
    auth_header,
    boot_phytomni_api,
    format_sanitized_log_tail,
    make_async_client,
)
from .helpers.assertions import (
    assert_remote_run_terminal_payload,
    assert_result_archive_members,
    fetch_authenticated_result_archive,
)
from .helpers.polling import poll_http_run_to_terminal
from .helpers.remote_delivery import (
    LONG_TERMINAL_DELIVERY_FLAG,
    SYNTHETIC_CHILD_PREFIX,
    SyntheticRunSeed,
    long_terminal_delivery_enabled,
    publish_synthetic_result_dir,
    seed_synthetic_remote_run,
)

pytestmark = pytest.mark.live

_LONG_DELIVERY_SKIP_REASON = (
    "1h-48h live-HPC delivery retry requires "
    f"{LONG_TERMINAL_DELIVERY_FLAG}=1"
)


@pytest.fixture(scope="session", name="synthetic_retry_tasks_db_path")
def synthetic_retry_tasks_db_path_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """Return one tmp-confined SQLite path for the real-OBS retry test."""
    root = tmp_path_factory.mktemp("delivery-retry-obs")
    return str((root / "retry_runs.sqlite").resolve())


@pytest.fixture(scope="session", name="synthetic_retry_api_server")
def synthetic_retry_api_server_fixture(
    tmp_path_factory: pytest.TempPathFactory,
    synthetic_retry_tasks_db_path: str,
) -> Iterator[ApiServer]:
    """Boot the guarded fail-three real-OBS delivery API process."""
    with boot_phytomni_api(
        tmp_path_factory,
        app_module="e2e.helpers.delivery_e2e_server",
        tasks_db_path=synthetic_retry_tasks_db_path,
        environment={
            "PHYTOMNI_E2E_SYNTHETIC_DELIVERY": "1",
            "PHYTOMNI_E2E_DELIVERY_FAIL_COUNT": "3",
        },
    ) as server:
        yield server


@pytest_asyncio.fixture(name="synthetic_retry_api_client")
async def synthetic_retry_api_client_fixture(
    synthetic_retry_api_server: ApiServer,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield a client bound to the real-OBS fault-injected API process."""
    async with make_async_client(synthetic_retry_api_server) as client:
        yield client


@pytest.fixture(scope="session", name="retry_api_server")
def retry_api_server_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[ApiServer]:
    """Boot the guarded fail-three-then-delegate live-HPC API process."""
    with boot_phytomni_api(
        tmp_path_factory,
        app_module="e2e.helpers.fault_injected_api",
        environment={"PHYTOMNI_E2E_DELIVERY_FAIL_COUNT": "3"},
    ) as server:
        yield server


@pytest_asyncio.fixture(name="retry_api_client")
async def retry_api_client_fixture(
    retry_api_server: ApiServer,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield a client bound to the live-HPC fault-injected API process."""
    async with make_async_client(retry_api_server) as client:
        yield client


async def _fetch_run(
    client: httpx.AsyncClient, server: ApiServer, run_id: str
) -> dict[str, Any]:
    """Fetch one authenticated owner-scoped run record."""
    response = await client.get(
        f"/v1/runs/{run_id}", headers=auth_header(server)
    )
    assert response.status_code == 200, (
        f"GET /v1/runs/{run_id} returned {response.status_code}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    body = response.json()
    assert isinstance(body, dict)
    return body


def _delivery(record: dict[str, Any]) -> dict[str, Any]:
    """Return the canonical delivery block from one public run record."""
    result = record.get("result")
    assert isinstance(result, dict)
    execution = result.get("execution")
    assert isinstance(execution, dict)
    delivery = execution.get("delivery")
    assert isinstance(delivery, dict)
    return delivery


async def _assert_retry_recovery_flow(
    client: httpx.AsyncClient,
    server: ApiServer,
    run_id: str,
) -> dict[str, Any]:
    """Verify 3x publish failure settles retryable and retry succeeds."""
    headers = auth_header(server)
    first_terminal = await poll_http_run_to_terminal(
        client, run_id, headers=headers
    )
    assert first_terminal.status == "succeeded", (
        f"expected succeeded science on delivery failure; got "
        f"{first_terminal.status!r}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    failed_record = await _fetch_run(client, server, run_id)
    failed_delivery = _delivery(failed_record)
    assert failed_delivery.get("status") == "failed"
    assert failed_delivery.get("error_code") == "archive_publish_failed"
    assert failed_delivery.get("retryable") is True
    before_task_ids = tuple(failed_record.get("task_ids") or ())
    assert before_task_ids
    digest = failed_delivery.get("inventory_digest")
    assert isinstance(digest, str) and digest.startswith("sha256:")
    failed_revision = failed_delivery.get("revision")
    assert isinstance(failed_revision, int)

    retry = await client.post(
        f"/v1/runs/{run_id}/delivery/retry", headers=headers
    )
    assert retry.status_code == 200, (
        f"POST delivery/retry returned {retry.status_code}: {retry.text}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    pending = retry.json()
    assert pending.get("status") == "pending"
    assert pending.get("inventory_digest") == digest
    assert pending.get("revision") > failed_revision

    ready_terminal = await poll_http_run_to_terminal(
        client, run_id, headers=headers
    )
    assert ready_terminal.status == "succeeded", (
        f"retried delivery settled as {ready_terminal.status!r}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    ready_record = await _fetch_run(client, server, run_id)
    ready_delivery = _delivery(ready_record)
    assert ready_delivery.get("status") == "ready", (
        f"retried delivery was not ready: {ready_delivery!r}\n"
        f"server logs:\n{format_sanitized_log_tail(server)}"
    )
    assert_remote_run_terminal_payload(ready_terminal.result, agent="analyst")
    assert ready_delivery.get("inventory_digest") == digest
    assert ready_delivery.get("revision") == pending.get("revision")
    assert tuple(ready_record.get("task_ids") or ()) == before_task_ids
    return ready_record


async def test_result_delivery_retry_obs_e2e(
    synthetic_retry_api_client: httpx.AsyncClient,
    synthetic_retry_api_server: ApiServer,
    synthetic_retry_tasks_db_path: str,
    session_run_identity: RunIdentity,
) -> None:
    """Three real-OBS publish failures recover on retry into a valid ZIP."""
    run_id = IdFactory().new_id("run", "analyst")
    task_id = f"{SYNTHETIC_CHILD_PREFIX}analyst-retry-{run_id[-8:]}"
    _run_root, output_dir = publish_synthetic_result_dir(
        slug="analyst",
        run_id=run_id,
        run_identity=session_run_identity,
    )
    seed_synthetic_remote_run(
        synthetic_retry_tasks_db_path,
        SyntheticRunSeed(
            run_id=run_id,
            user_id=synthetic_retry_api_server.user_id,
            agent="analyst",
            task_id=task_id,
            output_dir=output_dir,
            query="Synthetic analyst 3x delivery retry verification",
        ),
    )

    ready_record = await _assert_retry_recovery_flow(
        synthetic_retry_api_client,
        synthetic_retry_api_server,
        run_id,
    )
    archive = fetch_authenticated_result_archive(
        ready_record,
        authenticated_user=synthetic_retry_api_server.user_id,
        agent="analyst",
    )
    assert_result_archive_members(archive)


@pytest.mark.skipif(
    not long_terminal_delivery_enabled(),
    reason=_LONG_DELIVERY_SKIP_REASON,
)
async def test_result_delivery_retry_e2e(
    retry_api_client: httpx.AsyncClient,
    retry_api_server: ApiServer,
    load_payload: Callable[[str], dict[str, Any]],
) -> None:
    """Three publish failures recover without a second Analyst submission."""
    submit = await retry_api_client.post(
        "/v1/agents/analyst/runs",
        json={"arguments": load_payload("analyst_agent.json")},
        headers=auth_header(retry_api_server),
    )
    assert submit.status_code in (200, 202), (
        f"analyst submit returned {submit.status_code}: {submit.text}\n"
        f"server logs:\n{format_sanitized_log_tail(retry_api_server)}"
    )
    run_id = submit.json().get("id")
    assert isinstance(run_id, str) and run_id

    await _assert_retry_recovery_flow(
        retry_api_client,
        retry_api_server,
        run_id,
    )
