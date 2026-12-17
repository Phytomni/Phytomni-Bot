# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Offline tests for remote-delivery E2E gating, V2 uploads, and guards."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from e2e.helpers.api_server import ApiServer
from e2e.helpers.delivery_e2e_api import validate_delivery_e2e_environment
from e2e.helpers.loopback_process import BoundedLogTail
from e2e.helpers.remote_delivery import (
    LONG_TERMINAL_DELIVERY_FLAG,
    SyntheticRunSeed,
    long_terminal_delivery_enabled,
    seed_synthetic_remote_run,
    submit_research_v2_run,
)

from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.task_manager import TaskManager

pytestmark = pytest.mark.unit

_SERVER = ApiServer(
    base_url="http://127.0.0.1:9999",
    api_key="ptm_" + "test_user_key",
    user_id="phytomni-api-e2e",
    service_token="svc-" + "test-token",
    upload_api_key="ptm_" + "test_upload_key",
    log_tail=BoundedLogTail(10),
)


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({}, False),
        (
            {
                "PHYTOMNI_RUN_INTEGRATION": "1",
                "PHYTOMNI_ALLOW_NETWORK": "1",
            },
            False,
        ),
        (
            {
                "PHYTOMNI_RUN_INTEGRATION": "1",
                "PHYTOMNI_ALLOW_NETWORK": "1",
                LONG_TERMINAL_DELIVERY_FLAG: "0",
            },
            False,
        ),
        (
            {
                "PHYTOMNI_RUN_INTEGRATION": "1",
                "PHYTOMNI_ALLOW_NETWORK": "1",
                LONG_TERMINAL_DELIVERY_FLAG: "1",
            },
            True,
        ),
    ],
)
def test_long_terminal_delivery_gate_requires_all_three_flags(
    monkeypatch: pytest.MonkeyPatch,
    env: dict[str, str],
    expected: bool,
) -> None:
    """Long-horizon HPC terminal delivery runs only with explicit opt-in."""
    for name in (
        "PHYTOMNI_RUN_INTEGRATION",
        "PHYTOMNI_ALLOW_NETWORK",
        LONG_TERMINAL_DELIVERY_FLAG,
    ):
        monkeypatch.delenv(name, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert long_terminal_delivery_enabled() is expected


def _write_research_demo_files(tmp_path: Path) -> tuple[bytes, bytes]:
    """Create synthetic doc and FASTQ fixtures under ``tmp_path``."""
    (tmp_path / "docs").mkdir()
    (tmp_path / "sequences").mkdir()
    pdf_bytes = b"%PDF-1.4 synthetic brief"
    fq_bytes = b"@read1\nACGT\n+\nIIII\n"
    (tmp_path / "docs" / "brief.pdf").write_bytes(pdf_bytes)
    (tmp_path / "sequences" / "reads.fastq.gz").write_bytes(fq_bytes)
    return pdf_bytes, fq_bytes


async def test_submit_research_v2_uploads_managed_attachments(
    tmp_path: Path,
) -> None:
    """Research HTTP submission uploads V2 attachments and omits raw blocks."""
    pdf_bytes, fq_bytes = _write_research_demo_files(tmp_path)

    client = AsyncMock(spec=httpx.AsyncClient)
    post_calls: list[tuple[str, dict[str, Any]]] = []
    put_calls: list[tuple[str, dict[str, Any]]] = []
    asset_seq = iter(["asset-doc-1", "asset-seq-2"])

    async def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        post_calls.append((url, kwargs))
        if url == "/v1/files":
            asset_id = next(asset_seq)
            return httpx.Response(
                201,
                json={
                    "asset_id": asset_id,
                    "capability": f"cap-{asset_id}",
                    "protocol": "obs-multipart-v2",
                    "status": "uploading",
                },
            )
        if url.endswith("/complete"):
            return httpx.Response(200, json={"status": "completed"})
        if url == "/v1/agents/research/runs":
            return httpx.Response(
                202, json={"id": "run-res-1", "status": "running"}
            )
        raise AssertionError(f"unexpected POST {url}")

    async def fake_put(url: str, **kwargs: Any) -> httpx.Response:
        put_calls.append((url, kwargs))
        return httpx.Response(200, json={"received_parts": [1]})

    client.post.side_effect = fake_post
    client.put.side_effect = fake_put

    response = await submit_research_v2_run(
        client,
        _SERVER,
        demo_data_dir=tmp_path,
        payload={
            "user_query": "Reproduce the synthetic brief.",
            "obs_file_list": ["/obs/phytomni/demo/docs/brief.pdf"],
            "data_list": {"/obs/phytomni/demo/sequences/reads.fastq.gz": "fq"},
        },
    )

    assert response.status_code == 202
    assert len(put_calls) == 2
    assert (
        put_calls[0][1]["headers"]["X-Phytomni-Part-SHA256"]
        == hashlib.sha256(pdf_bytes).hexdigest()
    )
    assert (
        put_calls[1][1]["headers"]["X-Phytomni-Part-SHA256"]
        == hashlib.sha256(fq_bytes).hexdigest()
    )
    run_url, run_kwargs = post_calls[-1]
    assert run_url == "/v1/agents/research/runs"
    assert run_kwargs["headers"]["Idempotency-Key"]
    body = run_kwargs["json"]
    assert body["arguments"] == {
        "user_query": "Reproduce the synthetic brief."
    }
    assert body["attachments"] == [
        {"asset_id": "asset-doc-1"},
        {"asset_id": "asset-seq-2"},
    ]


@pytest.mark.parametrize(
    ("env", "match"),
    [
        ({}, "integration"),
        ({"PHYTOMNI_RUN_INTEGRATION": "1"}, "synthetic"),
        (
            {
                "PHYTOMNI_RUN_INTEGRATION": "1",
                "PHYTOMNI_E2E_SYNTHETIC_DELIVERY": "1",
                "PHYTOMNI_E2E_DELIVERY_FAIL_COUNT": "2",
                "PHYTOMNI_TASKS_DB": "/tmp/test.sqlite",
            },
            "fail count",
        ),
        (
            {
                "PHYTOMNI_RUN_INTEGRATION": "1",
                "PHYTOMNI_E2E_SYNTHETIC_DELIVERY": "1",
                "PHYTOMNI_E2E_DELIVERY_FAIL_COUNT": "0",
                "PHYTOMNI_TASKS_DB": "/var/tmp/not-tmp.sqlite",
            },
            "/tmp",
        ),
    ],
)
def test_delivery_e2e_api_guard_rejects_unsafe_environment(
    env: dict[str, str], match: str
) -> None:
    """Guarded delivery test ASGI refuses import outside strict tmp opt-in."""
    with pytest.raises(RuntimeError, match=match):
        validate_delivery_e2e_environment(env)


def test_seed_synthetic_remote_run_records_run_and_succeeded_child(
    tmp_path: Path,
) -> None:
    """Seeding creates a running archive-required run plus succeeded child."""
    db_path = str(tmp_path / "runs.sqlite")
    output_dir = (
        "/obs/phytomni/agent_data/demo_data/r1/delivery/children/part-001"
    )
    seed_synthetic_remote_run(
        db_path,
        SyntheticRunSeed(
            run_id="run-delivery-analyst-1",
            user_id="phytomni-api-e2e",
            agent="analyst",
            task_id="e2e-delivery-child-analyst-1",
            output_dir=output_dir,
            query="Synthetic analyst delivery check",
        ),
    )

    run = RunRegistry(db_path).get_run(
        "run-delivery-analyst-1", owner="phytomni-api-e2e"
    )
    assert run is not None
    assert run.status == "running"
    assert run.task_ids == ("e2e-delivery-child-analyst-1",)
    delivery = (run.result or {})["execution"]["delivery"]
    assert delivery["required"] is True
    task = TaskManager(db_path).get_task("e2e-delivery-child-analyst-1")
    assert task is not None
    assert task["status"] == "succeeded"
    assert task["output_dir"] == output_dir
