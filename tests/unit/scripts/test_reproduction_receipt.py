# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline tests for independent candidate reproduction and receipts."""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import socket
import subprocess
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from scripts import reproduce_candidate as repro

pytestmark = pytest.mark.unit

_ROOT = Path(__file__).resolve().parents[3]
_DEMO_DATA = _ROOT / "demo_data"
_SAMPLE_SHA256 = "sha256:" + ("a" * 64)


def _ok_install_probe(
    _root: Path, _config: repro.ReproConfig
) -> dict[str, str]:
    """Return a deterministic passing install digest for offline tests."""
    return {"install_snapshot": _SAMPLE_SHA256}


def _good_agent_payloads() -> dict[str, dict[str, Any]]:
    """Return valid terminal run payloads for all five default agents."""
    return {
        "data": {
            "status": "succeeded",
            "result": {
                "formatted": {
                    "answer": "1 row x 2 columns",
                    "tabular": {
                        "headers": ["gene_id", "msu_gene_id"],
                        "rows": [["Os01g0177400", "LOC_Os01g08320"]],
                    },
                },
                "execution": {"artifacts": []},
            },
        },
        "knowledge": {
            "status": "succeeded",
            "result": {
                "formatted": {
                    "answer": (
                        "DNA methylation and histone modification regulate "
                        "drought tolerance in rice."
                    ),
                    "references": [{"doc_id": "doc-1", "title": "Study"}],
                },
                "execution": {"artifacts": []},
            },
        },
        "deep_genome": {
            "status": "succeeded",
            "result": {
                "formatted": {
                    "answer": (
                        "# Deep Genome Analysis of Os01g0177400\n\n"
                        "## Gene Profiles\n\nProfile text.\n\n"
                        "## Bioinformatic Analysis\n\nDetails."
                    ),
                    "metadata": {
                        "deep_genome": {
                            "stage": "final",
                            "completeness": "complete",
                            "revision": 3,
                            "updated_at": "2026-12-17T00:00:00Z",
                            "progress": {"total": 12, "succeeded": 12},
                        }
                    },
                },
                "execution": {
                    "report": {"state": "final", "degraded": False},
                    "delivery": {"status": "ready"},
                },
            },
        },
        "chat": {
            "status": "succeeded",
            "result": {
                "formatted": {
                    "answer": (
                        "In C3 photosynthesis, RuBisCO fixes CO2 via the "
                        "Calvin cycle."
                    )
                },
                "execution": {},
            },
        },
        "review": {
            "status": "succeeded",
            "result": {
                "formatted": {
                    "answer": (
                        "## Background\n\nText.\n\n"
                        "## Cell Types\n\nText.\n\n"
                        "## Stress Response\n\nText."
                    )
                },
                "execution": {},
            },
        },
    }


class _FakeHttpClient:
    """In-memory async HTTP client that never touches httpx sockets."""

    def __init__(
        self,
        handler: Callable[
            [httpx.Request], httpx.Response | Awaitable[httpx.Response]
        ],
    ) -> None:
        self._handler = handler

    async def __aenter__(self) -> _FakeHttpClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def _dispatch(
        self, method: str, path: str, **kwargs: Any
    ) -> httpx.Response:
        req = httpx.Request(
            method,
            f"https://api.example.invalid{path}",
            headers=kwargs.get("headers"),
            json=kwargs.get("json"),
        )
        res = self._handler(req)
        if inspect.isawaitable(res):
            return await res
        return res

    async def get(self, path: str, **kwargs: Any) -> httpx.Response:
        """Dispatch an async GET request to the fake handler."""
        return await self._dispatch("GET", path, **kwargs)

    async def post(self, path: str, **kwargs: Any) -> httpx.Response:
        """Dispatch an async POST request to the fake handler."""
        return await self._dispatch("POST", path, **kwargs)


def _mock_client(
    handler: Callable[
        [httpx.Request], httpx.Response | Awaitable[httpx.Response]
    ],
) -> httpx.AsyncClient:
    """Build an offline fake client without invoking blocked httpx.request."""
    return cast(httpx.AsyncClient, _FakeHttpClient(handler))


def _hosted_config(
    *,
    scope: repro.ScopeName = "hosted",
    strict: bool = True,
    timeout: float = 2.0,
    agents: tuple[str, ...] = repro.DEFAULT_AGENT_ENTRIES,
    target: repro.ReproTarget | None = None,
) -> repro.ReproConfig:
    """Construct a fast offline-test ReproConfig."""
    resolved_target = target or repro.ReproTarget(
        base_url="https://api.example.invalid",
    )
    return repro.ReproConfig(
        scope=scope,
        strict=strict,
        per_entry_timeout=timeout,
        poll_interval_seconds=0.0,
        agents=agents,
        paths=repro.ReproPaths(root=_ROOT, data_dir=_DEMO_DATA),
        target=resolved_target,
    )


@pytest.mark.asyncio
async def test_running_then_failed_never_passes_strict_mode() -> None:
    """A run that enters running and then fails must fail strict mode."""
    poll_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        if request.url.path == "/v1/agents/deep_genome/runs":
            return httpx.Response(
                202, json={"id": "run-dg-1", "run_id": "run-dg-1"}
            )
        if request.url.path == "/v1/runs/run-dg-1":
            poll_calls += 1
            if poll_calls == 1:
                return httpx.Response(
                    200, json={"run_id": "run-dg-1", "status": "running"}
                )
            return httpx.Response(
                200,
                json={
                    "run_id": "run-dg-1",
                    "status": "failed",
                    "result": {
                        "formatted": {"answer": "# intermediate"},
                        "execution": {"report": {"state": "intermediate"}},
                    },
                },
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    cfg = _hosted_config(agents=("deep_genome_agent",))
    async with _mock_client(handler) as client:
        receipt = await repro.run_reproduction(
            cfg, client=client, install_probe=_ok_install_probe
        )

    assert poll_calls == 2
    assert receipt["passed"] is False
    dg_entry = receipt["entries"][1]
    assert dg_entry["name"] == "deep_genome_agent"
    assert dg_entry["status"] == "failed"
    assert dg_entry["failure_stage"] == "terminal_status"


@pytest.mark.asyncio
async def test_strict_rejects_running_only_while_non_strict_allows_it() -> (
    None
):
    """Strict mode times out on perpetual running; non-strict accepts it."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/agents/deep_genome/runs":
            return httpx.Response(
                202, json={"id": "run-dg-2", "run_id": "run-dg-2"}
            )
        if request.url.path == "/v1/runs/run-dg-2":
            return httpx.Response(
                200, json={"run_id": "run-dg-2", "status": "running"}
            )
        raise AssertionError(f"unexpected path: {request.url.path}")

    strict_cfg = _hosted_config(
        strict=True, timeout=0.05, agents=("deep_genome_agent",)
    )
    async with _mock_client(handler) as client:
        strict_receipt = await repro.run_reproduction(
            strict_cfg, client=client, install_probe=_ok_install_probe
        )
    assert strict_receipt["passed"] is False
    assert strict_receipt["entries"][1]["failure_stage"] == "timeout"

    loose_cfg = _hosted_config(
        strict=False, timeout=0.5, agents=("deep_genome_agent",)
    )
    async with _mock_client(handler) as client:
        loose_receipt = await repro.run_reproduction(
            loose_cfg, client=client, install_probe=_ok_install_probe
        )
    assert loose_receipt["strict"] is False
    assert loose_receipt["passed"] is True
    assert loose_receipt["entries"][1]["status"] == "passed"
    assert "non-strict" in (loose_receipt["skip_reason"] or "")


@pytest.mark.asyncio
async def test_empty_answer_fails_strict_mode() -> None:
    """Terminal succeeded status with an empty answer must fail."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "succeeded",
                "result": {"formatted": {"answer": "   "}, "execution": {}},
            },
        )

    cfg = _hosted_config(agents=("chat_agent",))
    async with _mock_client(handler) as client:
        receipt = await repro.run_reproduction(
            cfg, client=client, install_probe=_ok_install_probe
        )

    assert receipt["passed"] is False
    assert receipt["entries"][1]["status"] == "failed"
    assert receipt["entries"][1]["failure_stage"] == "content_assertion"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_name", "slug", "response_body"),
    [
        (
            "data_agent",
            "data",
            {
                "status": "succeeded",
                "result": {
                    "formatted": {"answer": "1 row x 1 column", "tabular": {}},
                    "execution": {"artifacts": []},
                },
            },
        ),
        (
            "deep_genome_agent",
            "deep_genome",
            {
                "status": "succeeded",
                "result": {
                    "formatted": {
                        "answer": "# Deep Genome Analysis of Os01g0177400",
                        "metadata": {
                            "deep_genome": {
                                "stage": "final",
                                "completeness": "complete",
                                "revision": 2,
                                "updated_at": "2026-12-17T00:00:00Z",
                                "progress": {},
                            }
                        },
                    },
                    "execution": {
                        "report": {"state": "final", "degraded": False},
                        "delivery": {"status": "failed"},
                    },
                },
            },
        ),
        (
            "analyst_agent",
            "analyst",
            {
                "status": "succeeded",
                "result": {
                    "formatted": {"answer": "Analyst finished."},
                    "execution": {"delivery": {"status": "pending"}},
                },
            },
        ),
    ],
)
async def test_missing_required_artifact_or_delivery_fails_strict_mode(
    agent_name: str,
    slug: str,
    response_body: dict[str, Any],
) -> None:
    """Missing tabular rows, failed delivery, or missing archive must fail."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/v1/agents/{slug}/runs"
        return httpx.Response(200, json=response_body)

    cfg = _hosted_config(agents=(agent_name,))
    async with _mock_client(handler) as client:
        receipt = await repro.run_reproduction(
            cfg, client=client, install_probe=_ok_install_probe
        )

    assert receipt["passed"] is False
    entry = receipt["entries"][1]
    assert entry["name"] == agent_name
    assert entry["status"] == "failed"
    assert entry["failure_stage"] == "artifact_verification"


@pytest.mark.asyncio
async def test_per_entry_timeout_fails_independently() -> None:
    """An entry exceeding per_entry_timeout fails without masking siblings."""
    payloads = _good_agent_payloads()

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/agents/chat/runs":
            return httpx.Response(200, json=payloads["chat"])
        if request.url.path == "/v1/agents/knowledge/runs":
            await asyncio.sleep(0.2)
            return httpx.Response(200, json=payloads["knowledge"])
        raise AssertionError(f"unexpected path: {request.url.path}")

    cfg = _hosted_config(
        timeout=0.05, agents=("chat_agent", "knowledge_agent")
    )
    async with _mock_client(handler) as client:
        receipt = await repro.run_reproduction(
            cfg, client=client, install_probe=_ok_install_probe
        )

    assert receipt["passed"] is False
    by_name = {item["name"]: item for item in receipt["entries"]}
    assert by_name["chat_agent"]["status"] == "passed"
    assert by_name["knowledge_agent"]["status"] == "failed"
    assert by_name["knowledge_agent"]["failure_stage"] == "timeout"


def test_offline_scope_never_claims_hosted_or_pinned_model(
    tmp_path: Path,
) -> None:
    """Offline reproduction passes locally without claiming hosted scopes."""
    out_file = tmp_path / "receipt.json"
    exit_code = repro.main(["--scope", "offline", "--output", str(out_file)])
    assert exit_code == 0
    receipt = json.loads(out_file.read_text(encoding="utf-8"))
    assert receipt["schema_version"] == 1
    assert receipt["scope"] == "offline"
    assert receipt["strict"] is True
    assert receipt["passed"] is True
    assert receipt["pinned_model_verified"] is False
    assert "offline" in receipt["skip_reason"]
    assert [e["name"] for e in receipt["entries"]] == ["install_check"]
    assert receipt["commit_sha"]
    assert receipt["deps_digest"].startswith("sha256:")
    assert receipt["data_digest"].startswith("sha256:")


@pytest.mark.asyncio
async def test_hosted_scope_passes_and_never_grants_pinned_model() -> None:
    """Hosted scope verifies 5 agents without granting pinned-model status."""
    payloads = _good_agent_payloads()

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/agents/deep_genome/runs":
            return httpx.Response(202, json={"run_id": "dg-run-1"})
        if path == "/v1/runs/dg-run-1":
            return httpx.Response(200, json=payloads["deep_genome"])
        if path == "/v1/agents/review/runs":
            return httpx.Response(
                200, json={"status": "input_required", "run_id": "rev-1"}
            )
        if path == "/v1/runs/rev-1/resume":
            return httpx.Response(200, json=payloads["review"])
        for slug in ("data", "knowledge", "chat"):
            if path == f"/v1/agents/{slug}/runs":
                return httpx.Response(
                    200,
                    json=payloads[slug],
                    headers={"X-Phytomni-Model-Version": "hosted-model-v1"},
                )
        raise AssertionError(f"unexpected path: {path}")

    cfg = _hosted_config(scope="hosted")
    async with _mock_client(handler) as client:
        receipt = await repro.run_reproduction(
            cfg, client=client, install_probe=_ok_install_probe
        )

    assert receipt["passed"] is True
    assert receipt["scope"] == "hosted"
    assert receipt["pinned_model_verified"] is False
    assert "pinned-model" in (receipt["skip_reason"] or "")
    assert receipt["model_version"] == "hosted-model-v1"
    by_name = {item["name"]: item for item in receipt["entries"]}
    assert set(by_name) == {
        "install_check",
        *repro.DEFAULT_AGENT_ENTRIES,
    }
    assert by_name["data_agent"]["artifact_digests"]["tabular"].startswith(
        "sha256:"
    )
    assert by_name["deep_genome_agent"]["artifact_digests"][
        "final_report"
    ].startswith("sha256:")


@pytest.mark.asyncio
async def test_pinned_model_scope_requires_verifiable_evidence(
    tmp_path: Path,
) -> None:
    """Missing, invalid, or mismatched pinned evidence must fail."""
    payloads = _good_agent_payloads()

    def make_handler(
        server_ver: str,
    ) -> Callable[[httpx.Request], httpx.Response]:
        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/v1/agents/chat/runs":
                return httpx.Response(
                    200,
                    json=payloads["chat"],
                    headers={"X-Phytomni-Model-Version": server_ver},
                )
            raise AssertionError(f"unexpected path: {request.url.path}")

        return _handler

    missing_cfg = _hosted_config(
        scope="pinned-model",
        agents=("chat_agent",),
        target=repro.ReproTarget(
            base_url="https://api.example.invalid",
            pinned_model_evidence=None,
        ),
    )
    async with _mock_client(make_handler("v1.0")) as client:
        missing_receipt = await repro.run_reproduction(
            missing_cfg, client=client, install_probe=_ok_install_probe
        )
    assert missing_receipt["passed"] is False
    assert missing_receipt["pinned_model_verified"] is False
    assert (
        missing_receipt["entries"][-1]["failure_stage"]
        == "pinned_model_evidence"
    )

    bad_file = tmp_path / "bad_evidence.json"
    bad_file.write_text(
        json.dumps({"model_version": "unknown", "checkpoint_digest": "bad"}),
        encoding="utf-8",
    )
    bad_cfg = _hosted_config(
        scope="pinned-model",
        agents=("chat_agent",),
        target=repro.ReproTarget(
            base_url="https://api.example.invalid",
            pinned_model_evidence=bad_file,
        ),
    )
    async with _mock_client(make_handler("v1.0")) as client:
        bad_receipt = await repro.run_reproduction(
            bad_cfg, client=client, install_probe=_ok_install_probe
        )
    assert bad_receipt["passed"] is False
    assert bad_receipt["pinned_model_verified"] is False

    good_file = tmp_path / "good_evidence.json"
    good_file.write_text(
        json.dumps(
            {
                "model_version": "qwen-pinned-202612",
                "model_profile": "pinned-default",
                "checkpoint_digest": "sha256:" + ("b" * 64),
            }
        ),
        encoding="utf-8",
    )
    mismatch_cfg = _hosted_config(
        scope="pinned-model",
        agents=("chat_agent",),
        target=repro.ReproTarget(
            base_url="https://api.example.invalid",
            pinned_model_evidence=good_file,
        ),
    )
    async with _mock_client(make_handler("other-model-v9")) as client:
        mismatch_receipt = await repro.run_reproduction(
            mismatch_cfg, client=client, install_probe=_ok_install_probe
        )
    assert mismatch_receipt["passed"] is False
    assert mismatch_receipt["pinned_model_verified"] is False

    async with _mock_client(make_handler("qwen-pinned-202612")) as client:
        good_receipt = await repro.run_reproduction(
            mismatch_cfg, client=client, install_probe=_ok_install_probe
        )
    assert good_receipt["passed"] is True
    assert good_receipt["pinned_model_verified"] is True
    assert good_receipt["skip_reason"] is None
    assert good_receipt["model_version"] == "qwen-pinned-202612"
    assert good_receipt["model_profile"] == "pinned-default"


@pytest.mark.asyncio
async def test_receipt_sanitization_strips_secrets_and_urls() -> None:
    """Receipts must redact tokens, URLs, home paths, and SQL fragments."""
    fake_token = "ptm_" + "example_placeholder_token_1234"
    secret_url = "https://internal-secret-host.invalid:8443/v1"

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(
            f"failed to reach {secret_url} with Bearer {fake_token} "
            "from /home/operator/secret/file using SELECT * FROM secrets"
        )

    cfg = _hosted_config(
        agents=("chat_agent",),
        target=repro.ReproTarget(
            base_url=secret_url,
            api_token=fake_token,
        ),
    )
    async with _mock_client(handler) as client:
        receipt = await repro.run_reproduction(
            cfg, client=client, install_probe=_ok_install_probe
        )

    serialized = json.dumps(receipt, sort_keys=True)
    assert fake_token not in serialized
    assert secret_url not in serialized
    assert "https://" not in serialized
    assert "Bearer " not in serialized
    assert "/home/" not in serialized
    assert "SELECT " not in serialized
    detail = receipt["entries"][1]["detail"]
    assert "<redacted" in detail


def test_cli_failures_and_install_report_validation(tmp_path: Path) -> None:
    """CLI exits nonzero on missing base-url or invalid install report."""
    bad_report = tmp_path / "install.json"
    bad_report.write_text(json.dumps({"python": "3.12"}), encoding="utf-8")
    out_path = tmp_path / "failed_receipt.json"

    code = repro.main(
        [
            "--scope",
            "hosted",
            "--install-report",
            str(bad_report),
            "--output",
            str(out_path),
        ]
    )
    assert code == 1
    receipt = json.loads(out_path.read_text(encoding="utf-8"))
    assert receipt["passed"] is False
    names = {e["name"]: e for e in receipt["entries"]}
    assert names["install_check"]["failure_stage"] == "install_check"
    assert names["hosted_target"]["failure_stage"] == "config"


def test_standalone_cli_runs_without_server_env() -> None:
    """Direct script and -m invocations work without server env vars."""
    clean_env = {
        k: os.environ[k] for k in ("PATH", "HOME", "TMPDIR") if k in os.environ
    }
    script_path = str(_ROOT / "scripts" / "reproduce_candidate.py")

    def run_cli(entry: list[str], extra: list[str]) -> dict[str, Any]:
        proc = subprocess.run(
            [sys.executable, *entry, *extra, "--output", "-"],
            cwd=_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert "ValidationError" not in proc.stderr, proc.stderr
        assert "ModuleNotFoundError" not in proc.stderr, proc.stderr
        expected_rc = 0 if "--scope" in extra and "offline" in extra else 1
        assert proc.returncode == expected_rc, proc.stderr
        return cast(dict[str, Any], json.loads(proc.stdout))

    direct_offline = run_cli([script_path], ["--scope", "offline"])
    assert direct_offline["scope"] == "offline"
    assert direct_offline["passed"] is True

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_url = f"http://127.0.0.1:{sock.getsockname()[1]}"

    for entry in ([script_path], ["-m", "scripts.reproduce_candidate"]):
        for scope in ("hosted", "pinned-model"):
            receipt = run_cli(
                entry,
                [
                    "--scope",
                    scope,
                    "--agents",
                    "chat_agent",
                    "--base-url",
                    closed_url,
                    "--per-entry-timeout",
                    "1.0",
                ],
            )
            assert receipt["scope"] == scope
            assert receipt["passed"] is False
            assert receipt["pinned_model_verified"] is False
            by_name = {e["name"]: e for e in receipt["entries"]}
            assert by_name["install_check"]["status"] == "passed"
            assert by_name["chat_agent"]["failure_stage"] == "submission"
            if scope == "pinned-model":
                assert (
                    by_name["pinned_model_evidence"]["failure_stage"]
                    == "pinned_model_evidence"
                )
