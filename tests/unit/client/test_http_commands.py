# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for the HTTP-backed Phytomni CLI commands."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from mcp_client_phytomni import main as cli_main
from mcp_client_phytomni.http_client import (
    HttpClientError,
    PhytomniHttpClient,
    RunProtocolError,
    RunSnapshot,
    SubmittedRun,
)
from mcp_client_phytomni.main import _build_parser, _main

pytestmark = pytest.mark.unit
_REAL_ASYNC_REQUEST = httpx.AsyncClient.request


class _StubHttpClient:
    """Async context manager standing in for the HTTP run client."""

    def __init__(
        self,
        *,
        snapshot: RunSnapshot | None = None,
        snapshots: list[RunSnapshot] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.snapshots = snapshots or []
        self.error = error
        self.submitted: tuple[str, dict[str, Any]] | None = None
        self.requested_run_ids: list[str] = []

    async def __aenter__(self) -> _StubHttpClient:
        """Return this stub for one CLI invocation."""
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _exc: BaseException | None,
        _traceback: Any,
    ) -> None:
        """Leave the stub available for assertions."""
        return None

    async def submit(
        self,
        agent: str,
        arguments: dict[str, Any],
    ) -> SubmittedRun:
        """Record and return one accepted run."""
        if self.error is not None:
            raise self.error
        self.submitted = (agent, arguments)
        return SubmittedRun("run-1", ("task-1",), "running")

    async def get_run(self, run_id: str) -> RunSnapshot:
        """Return the configured snapshot or error."""
        if self.error is not None:
            raise self.error
        self.requested_run_ids.append(run_id)
        if self.snapshots:
            self.snapshot = self.snapshots.pop(0)
        if self.snapshot is None:
            raise AssertionError("snapshot fixture missing")
        assert run_id == self.snapshot.run_id
        return self.snapshot


def _partial_snapshot(*, status: str = "running") -> RunSnapshot:
    """Build a minimal snapshot with the best available report."""
    return replace(
        RunSnapshot("run-1", status),
        intermediate_report="# partial report",
        report_revision=2,
        degraded=True,
        degraded_reason="1 of 12 optional analyses unavailable",
        progress={"total": 12, "running": 3},
    )


def _revision_snapshot(
    status: str,
    revision: int,
    *,
    intermediate_report: str | None = None,
    final_report: str | None = None,
    degraded_reason: str | None = None,
) -> RunSnapshot:
    """Build one compact follow-loop snapshot."""
    return replace(
        RunSnapshot("run-1", status),
        report_revision=revision,
        intermediate_report=intermediate_report,
        final_report=final_report,
        degraded_reason=degraded_reason,
    )


async def _run_http_cli(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    stub: _StubHttpClient,
) -> int:
    """Run the HTTP CLI with environment and client seams patched."""
    monkeypatch.setenv("PHYTOMNI_API_KEY", "top-secret")
    monkeypatch.setattr(
        cli_main,
        "PhytomniHttpClient",
        lambda *_args, **_kwargs: stub,
    )
    return await _main(argv)


async def test_submit_http_command_does_not_start_stdio_client(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Submit uses HTTP and prints the id/status on separate streams."""

    def stdio(*_args: Any, **_kwargs: Any) -> Any:
        """Fail if the HTTP command opens the stdio client."""
        raise AssertionError("stdio client must not start")

    monkeypatch.setattr(cli_main, "PhytomniMcpClient", stdio)
    stub = _StubHttpClient()

    code = await _run_http_cli(
        monkeypatch,
        [
            "--api-url",
            "https://bot.invalid",
            "submit",
            "deep_genome",
            '{"gene_id":"x"}',
        ],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "run-1\n"
    assert "task_ids=task-1" in captured.err
    assert "status=running" in captured.err
    assert stub.submitted == ("deep_genome", {"gene_id": "x"})


async def test_status_keeps_report_on_stdout_and_reason_on_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Status keeps Markdown pipe-safe and metadata on stderr."""
    stub = _StubHttpClient(snapshot=_partial_snapshot())

    code = await _run_http_cli(
        monkeypatch,
        ["--api-url", "https://bot.invalid", "status", "run-1"],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "# partial report\n"
    assert "status=running" in captured.err
    assert "revision=2" in captured.err
    assert "1 of 12 optional analyses unavailable" in captured.err


async def test_status_failed_returns_one_but_prints_intermediate_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Failed runs retain their best report while returning code one."""
    stub = _StubHttpClient(snapshot=_partial_snapshot(status="failed"))

    code = await _run_http_cli(
        monkeypatch,
        ["--api-url", "https://bot.invalid", "status", "run-1"],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == "# partial report\n"
    assert "status=failed" in captured.err


async def test_http_cli_maps_client_errors_to_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Transport/protocol errors become a fixed nonzero CLI code."""
    stub = _StubHttpClient(error=HttpClientError("HTTP request failed"))

    code = await _run_http_cli(
        monkeypatch,
        ["--api-url", "https://bot.invalid", "status", "run-1"],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err == "error: HTTP request failed\n"


def test_parser_has_no_plaintext_api_key_option() -> None:
    """The parser never accepts a key that could enter argv/process lists."""
    with pytest.raises(SystemExit):
        _build_parser().parse_args(["--api-key", "secret", "status", "run-1"])


def test_console_main_propagates_async_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The installed console wrapper preserves the async return code."""

    async def fake_main(_argv: list[str] | None = None) -> int:
        return 2

    run_calls: list[object] = []

    def fake_run(coro: Any) -> int:
        """Close the handed-off coroutine without replacing its contract."""
        run_calls.append(coro)
        coro.close()
        return 2

    monkeypatch.setattr(cli_main, "_main", fake_main)
    monkeypatch.setattr(cli_main.asyncio, "run", fake_run)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main()
    assert len(run_calls) == 1
    assert excinfo.value.code == 2


@pytest.mark.asyncio
async def test_installed_status_without_key_exits_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing environment key fails before any network request."""
    monkeypatch.delenv("PHYTOMNI_API_KEY", raising=False)
    monkeypatch.setenv("PHYTOMNI_API_URL", "https://bot.invalid")

    assert await _main(["status", "run-1"]) == 2


async def test_follow_reports_only_status_or_revision_changes(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow deduplicates unchanged progress and prints the final report."""
    snapshots = [
        _revision_snapshot("running", 1),
        _revision_snapshot("running", 1),
        _revision_snapshot("running", 2),
        _revision_snapshot("succeeded", 3, final_report="# final"),
    ]
    stub = _StubHttpClient(snapshots=snapshots)
    monkeypatch.setattr(cli_main.asyncio, "sleep", _no_sleep)

    code = await _run_http_cli(
        monkeypatch,
        [
            "--api-url",
            "https://bot.invalid",
            "follow",
            "run-1",
            "--poll-interval",
            "0.001",
            "--wait-timeout",
            "1",
        ],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "# final\n"
    assert captured.err.count("revision=") == 3
    assert len(stub.requested_run_ids) == 4


async def test_follow_failed_run_prints_last_intermediate(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Follow returns one while retaining a failed run's report."""
    stub = _StubHttpClient(
        snapshots=[
            _revision_snapshot("running", 2, intermediate_report="# partial"),
            _revision_snapshot(
                "failed",
                2,
                intermediate_report="# partial",
                degraded_reason="12 of 12 optional analyses unavailable",
            ),
        ]
    )
    monkeypatch.setattr(cli_main.asyncio, "sleep", _no_sleep)

    code = await _run_http_cli(
        monkeypatch,
        ["--api-url", "https://bot.invalid", "follow", "run-1"],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == "# partial\n"
    assert "12 of 12 optional analyses unavailable" in captured.err


async def test_follow_protocol_error_returns_two(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Malformed snapshots map to the protocol/configuration exit code."""
    stub = _StubHttpClient(error=RunProtocolError("invalid run snapshot"))

    code = await _run_http_cli(
        monkeypatch,
        ["--api-url", "https://bot.invalid", "follow", "run-1"],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err == "error: invalid run snapshot\n"


async def test_follow_timeout_never_cancels_remote_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A local wait timeout only stops GET polling; it never cancels."""
    stub = _StubHttpClient(
        snapshot=_revision_snapshot("running", 1, intermediate_report="# p")
    )
    clock_values = [0.0, 0.5, 1.1]

    def fake_monotonic() -> float:
        """Advance the fake clock past the deadline on the second poll."""
        return clock_values.pop(0) if clock_values else 1.1

    monkeypatch.setattr(cli_main.time, "monotonic", fake_monotonic)
    monkeypatch.setattr(cli_main.asyncio, "sleep", _no_sleep)

    code = await _run_http_cli(
        monkeypatch,
        [
            "--api-url",
            "https://bot.invalid",
            "follow",
            "run-1",
            "--poll-interval",
            "0.001",
            "--wait-timeout",
            "1",
        ],
        stub,
    )

    assert code == 3
    assert stub.requested_run_ids == ["run-1", "run-1"]


async def test_follow_rejects_nonpositive_wait_before_http_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Invalid local wait options fail before constructing a request."""
    stub = _StubHttpClient(snapshot=_revision_snapshot("running", 1))

    code = await _run_http_cli(
        monkeypatch,
        [
            "--api-url",
            "https://bot.invalid",
            "follow",
            "run-1",
            "--poll-interval",
            "0",
        ],
        stub,
    )

    captured = capsys.readouterr()
    assert code == 2
    assert captured.err == (
        "error: poll interval and wait timeout must be positive\n"
    )
    assert not stub.requested_run_ids


async def _no_sleep(_delay: float) -> None:
    """Avoid wall-clock waits in follow-loop tests."""


async def _run_transport_cli(
    monkeypatch: pytest.MonkeyPatch,
    command: str,
    *runs: dict[str, Any],
) -> int:
    """Run the CLI through HTTPX, restoring dispatch only on this client."""
    responses = iter(runs)

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/v1/runs/run-1"
        return httpx.Response(200, json={"run_id": "run-1", **next(responses)})

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond)
    ) as http:
        monkeypatch.setattr(
            http, "request", partial(_REAL_ASYNC_REQUEST, http)
        )
        monkeypatch.setattr(
            cli_main,
            "PhytomniHttpClient",
            partial(PhytomniHttpClient, client=http),
        )
        monkeypatch.setenv("PHYTOMNI_API_KEY", "test-only")
        monkeypatch.setattr(cli_main.asyncio, "sleep", _no_sleep)
        return await _main(
            ["--api-url", "https://bot.invalid", command, "run-1"]
        )


def _genome_run(status: str, revision: int, answer: str) -> dict[str, Any]:
    """Build a degraded report with no public failure details."""
    stage = "final" if status == "succeeded" else "intermediate"
    return {
        "agent": "deep_genome",
        "status": status,
        "task_ids": ["private"],
        "result": {
            "formatted": {
                "answer": answer,
                "metadata": {
                    "deep_genome": {
                        "revision": revision,
                        "stage": stage,
                        "completeness": "partial",
                        "progress": {"failed": 1, "child_id": "private"},
                        "degraded": True,
                        "failure_count": 1,
                    },
                },
            },
            "execution": {
                "report": {
                    "state": stage,
                    "degraded": True,
                    "source_artifact_count": 0,
                },
            },
            "raw": {"answer": "private"},
        },
    }


@pytest.mark.parametrize(
    ("status", "expected"), [("running", 0), ("succeeded", 0), ("failed", 1)]
)
async def test_status_renders_public_degraded_report(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    status: str,
    expected: int,
) -> None:
    """Degradation changes stderr, not report bytes or the run exit code."""
    code = await _run_transport_cli(
        monkeypatch, "status", _genome_run(status, 4, "# visible\n")
    )
    captured = capsys.readouterr()
    assert code == expected
    assert captured.out == "# visible\n"
    assert f"status={status} revision=4" in captured.err
    assert "progress=failed=1" in captured.err
    assert "degraded=true" in captured.err
    assert "failure_count=1" in captured.err
    assert "private" not in captured.err


@pytest.mark.parametrize(
    ("revision", "answer", "expected"),
    [
        (2, "old", "# best"),
        (4, "equal", "# best"),
        (5, "", "# best"),
        (5, "# newer", "# newer"),
    ],
)
async def test_follow_keeps_latest_visible_report_on_failure(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    revision: int,
    answer: str,
    expected: str,
) -> None:
    """A terminal status is authoritative even with a stale or empty body."""
    code = await _run_transport_cli(
        monkeypatch,
        "follow",
        _genome_run("running", 4, "# best"),
        _genome_run("running", 3, "old"),
        _genome_run("failed", revision, answer),
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == expected + "\n"
    assert captured.err.count("revision=") == 2
    assert "status=running revision=4" in captured.err
    assert f"status=failed revision={max(4, revision)}" in captured.err


async def test_follow_preserves_terminal_warning_on_older_revision(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A terminal warning must not be lost with an older report body."""
    first = _genome_run("running", 4, "# best")
    result = first["result"]
    genome = result["formatted"]["metadata"]["deep_genome"]
    genome.update(degraded=False, failure_count=0, progress={})
    result["execution"]["report"]["degraded"] = False
    code = await _run_transport_cli(
        monkeypatch, "follow", first, _genome_run("failed", 3, "# old")
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == "# best\n"
    assert "status=failed revision=4" in captured.err
    assert "degraded=true" in captured.err
    assert "failure_count=1" in captured.err


@pytest.mark.parametrize("command", ["status", "follow"])
async def test_cancelled_run_is_not_a_protocol_error(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """A cancelled run is unsuccessful, but its status is valid."""
    code = await _run_transport_cli(
        monkeypatch, command, {"status": "cancelled", "result": {}}
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "status=cancelled" in captured.out


async def test_follow_timeout_ignores_equal_revision(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Local timeout uses the accepted body even after a duplicate poll."""
    ticks = iter([0, 1, 3601])
    monkeypatch.setattr(
        cli_main, "time", SimpleNamespace(monotonic=ticks.__next__)
    )
    code = await _run_transport_cli(
        monkeypatch,
        "follow",
        _genome_run("running", 3, "# first"),
        _genome_run("running", 3, "# duplicate"),
    )
    captured = capsys.readouterr()
    assert code == 3
    assert captured.out == "# first\n"
    assert captured.err.count("revision=3") == 1


@pytest.mark.parametrize(
    ("agent", "answer", "expected"),
    [
        ("analyst", "# ready", "# ready"),
        ("chat", "# ready", "# ready"),
        ("chat", "", "status=succeeded"),
    ],
)
async def test_follow_unversioned_answer_can_change_at_terminal(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    agent: str,
    answer: str,
    expected: str,
) -> None:
    """Absent DeepGenome revisions must not freeze another agent's answer."""
    report = (
        {"state": "final", "degraded": False} if agent == "analyst" else None
    )
    code = await _run_transport_cli(
        monkeypatch,
        "follow",
        {
            "status": "running",
            "agent": agent,
            "result": {
                "formatted": {"answer": "pending"},
                "execution": {"report": None},
            },
        },
        {
            "status": "succeeded",
            "agent": agent,
            "result": {
                "formatted": {"answer": answer},
                "execution": {"report": report},
            },
        },
    )
    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == expected + "\n"
    assert "status=succeeded" in captured.err


async def test_status_ignores_flat_and_private_answers(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """An empty public answer leaves only the status, even after a failure."""
    code = await _run_transport_cli(
        monkeypatch,
        "status",
        {
            "status": "failed",
            "answer": "private",
            "result": {
                "final_report": "private",
                "formatted": {"answer": ""},
                "execution": {
                    "report": {"state": "degraded", "degraded": True},
                },
            },
        },
    )
    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == "status=failed\n"
    assert "degraded=true" in captured.err
    assert "private" not in captured.err


async def test_follow_rejects_bad_report_without_echoing_payload(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Malformed report state exits as a protocol error before rendering."""
    run = _genome_run("succeeded", 5, "private")
    run["result"]["execution"]["report"]["state"] = "private"
    code = await _run_transport_cli(monkeypatch, "follow", run)
    captured = capsys.readouterr()
    assert code == 2
    assert captured.out == ""
    assert captured.err == "error: report state is invalid\n"
