# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Live e2e: four result-producing runs publish one result archive.

Always-on nightly coverage exercises the real HTTP API, RunRegistry,
OBS artifact listing/manifest admission, Zip64 archive publication, and
authenticated Bot-side ZIP fetch for Analyst, Research, Network, and Design
using a real synthetic OBS output directory (completes in < 2 min).

The 1h-48h live-HPC terminal delivery acceptance remains available on demand
when ``PHYTOMNI_E2E_RUN_LONG_TERMINAL_DELIVERY=1`` is explicitly set, using
V2 managed attachments for Research.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Iterator
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZipFile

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
    submit_research_v2_run,
)

pytestmark = pytest.mark.live

_DELIVERY_SLUGS = ("analyst", "research", "network", "design")
_DEMO_DATA_DIR = (
    Path(__file__).resolve().parent.parent / "demo_data"
).resolve()
_LONG_DELIVERY_SKIP_REASON = (
    "1h-48h live-HPC terminal delivery requires "
    f"{LONG_TERMINAL_DELIVERY_FLAG}=1"
)


@pytest.fixture(scope="session", name="delivery_tasks_db_path")
def delivery_tasks_db_path_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> str:
    """Return one tmp-confined SQLite path shared by delivery API and seeds."""
    root = tmp_path_factory.mktemp("delivery-obs")
    return str((root / "delivery_runs.sqlite").resolve())


@pytest.fixture(scope="session", name="delivery_api_server")
def delivery_api_server_fixture(
    tmp_path_factory: pytest.TempPathFactory,
    delivery_tasks_db_path: str,
) -> Iterator[ApiServer]:
    """Boot the guarded fast-terminal real-OBS API process."""
    with boot_phytomni_api(
        tmp_path_factory,
        app_module="e2e.helpers.delivery_e2e_server",
        tasks_db_path=delivery_tasks_db_path,
        environment={
            "PHYTOMNI_E2E_SYNTHETIC_DELIVERY": "1",
            "PHYTOMNI_E2E_DELIVERY_FAIL_COUNT": "0",
        },
    ) as server:
        yield server


@pytest_asyncio.fixture(name="delivery_api_client")
async def delivery_api_client_fixture(
    delivery_api_server: ApiServer,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield an async HTTP client bound to the real-OBS delivery server."""
    async with make_async_client(delivery_api_server) as client:
        yield client


@pytest.fixture(scope="session", name="terminal_api_server")
def terminal_api_server_fixture(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[ApiServer]:
    """Boot the HTTP API subprocess once for long-HPC terminal acceptance."""
    with boot_phytomni_api(tmp_path_factory) as server:
        yield server


@pytest_asyncio.fixture(name="terminal_api_client")
async def terminal_api_client_fixture(
    terminal_api_server: ApiServer,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield an async HTTP client bound to the terminal-payload server."""
    async with make_async_client(terminal_api_server) as client:
        yield client


def _zip_members(archive: bytes) -> set[str]:
    """Return every non-directory member name inside one ZIP archive."""
    with ZipFile(BytesIO(archive)) as bundle:
        return {
            info.filename for info in bundle.infolist() if not info.is_dir()
        }


@pytest.mark.parametrize("slug", _DELIVERY_SLUGS)
async def test_remote_run_archive_delivery_obs_e2e(
    delivery_api_client: httpx.AsyncClient,
    delivery_api_server: ApiServer,
    delivery_tasks_db_path: str,
    session_run_identity: RunIdentity,
    slug: str,
) -> None:
    """Real OBS output settles through HTTP API into a downloadable ZIP."""
    run_id = IdFactory().new_id("run", slug)
    task_id = f"{SYNTHETIC_CHILD_PREFIX}{slug}-{run_id[-8:]}"
    _run_root, output_dir = publish_synthetic_result_dir(
        slug=slug,
        run_id=run_id,
        run_identity=session_run_identity,
    )
    seed_synthetic_remote_run(
        delivery_tasks_db_path,
        SyntheticRunSeed(
            run_id=run_id,
            user_id=delivery_api_server.user_id,
            agent=slug,
            task_id=task_id,
            output_dir=output_dir,
            query=f"Synthetic {slug} result archive delivery verification",
        ),
    )

    headers = auth_header(delivery_api_server)
    terminal = await poll_http_run_to_terminal(
        delivery_api_client,
        run_id,
        headers=headers,
    )
    assert terminal.status == "succeeded", (
        f"{slug} archive delivery settled as {terminal.status!r}\n"
        f"server logs:\n{format_sanitized_log_tail(delivery_api_server)}"
    )
    assert_remote_run_terminal_payload(terminal.result, agent=slug)
    status = await delivery_api_client.get(
        f"/v1/runs/{run_id}", headers=headers
    )
    assert status.status_code == 200, (
        f"GET /v1/runs/{run_id} returned {status.status_code}\n"
        f"server logs:\n{format_sanitized_log_tail(delivery_api_server)}"
    )
    archive = fetch_authenticated_result_archive(
        status.json(),
        authenticated_user=delivery_api_server.user_id,
        agent=slug,
    )
    assert_result_archive_members(archive)
    members = _zip_members(archive)
    assert "results/part-001/reports/analysis_report.md" in members
    assert "results/part-001/tables/gene_summary.csv" in members


@pytest.mark.skipif(
    not long_terminal_delivery_enabled(),
    reason=_LONG_DELIVERY_SKIP_REASON,
)
@pytest.mark.parametrize(
    ("slug", "payload_name"),
    [
        ("analyst", "analyst_agent.json"),
        ("research", "in_silico_research_agent.json"),
        ("network", "gene_network_agent.json"),
        ("design", "digital_design_agent.json"),
    ],
)
async def test_remote_run_terminal_payload_e2e(
    terminal_api_client: httpx.AsyncClient,
    terminal_api_server: ApiServer,
    load_payload: Callable[[str], dict[str, Any]],
    slug: str,
    payload_name: str,
) -> None:
    """Each live-HPC result-producing Agent publishes one nonempty archive."""
    payload = load_payload(payload_name)
    headers = auth_header(terminal_api_server)
    if slug == "research":
        submit = await submit_research_v2_run(
            terminal_api_client,
            terminal_api_server,
            demo_data_dir=_DEMO_DATA_DIR,
            payload=payload,
        )
    else:
        submit = await terminal_api_client.post(
            f"/v1/agents/{slug}/runs",
            json={"arguments": payload},
            headers=headers,
        )
    assert submit.status_code in (200, 202), (
        f"{slug} submit returned {submit.status_code}: {submit.text}\n"
        f"server logs:\n{format_sanitized_log_tail(terminal_api_server)}"
    )
    run_id = submit.json().get("id")
    assert run_id, f"{slug} submit returned no run id"

    terminal = await poll_http_run_to_terminal(
        terminal_api_client,
        str(run_id),
        headers=headers,
    )
    assert terminal.status == "succeeded", (
        f"{slug} terminal status was {terminal.status!r}\n"
        f"server logs:\n{format_sanitized_log_tail(terminal_api_server)}"
    )
    assert_remote_run_terminal_payload(terminal.result, agent=slug)
    status = await terminal_api_client.get(
        f"/v1/runs/{run_id}", headers=headers
    )
    assert status.status_code == 200
    archive = fetch_authenticated_result_archive(
        status.json(),
        authenticated_user=terminal_api_server.user_id,
        agent=slug,
    )
    assert_result_archive_members(archive)
