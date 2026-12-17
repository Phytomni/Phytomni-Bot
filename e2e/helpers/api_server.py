# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Shared helpers for booting ``phytomni-api`` from a live e2e test.

Extracts the subprocess boot, key minting, health-gate, and httpx
client setup that originally lived inline in ``test_api_http_e2e.py``
so both live HTTP e2e tests (``test_api_http_e2e.py`` and
``test_concurrent_http_e2e.py``) can spin up the same uvicorn process
without duplicating ~150 LOC.

Public surface:

* ``ApiServer`` -- connection details for one running API subprocess.
* ``boot_phytomni_api(tmp_path_factory)`` -- pytest session-scoped
  context manager yielding an ``ApiServer``.
* ``make_async_client(api_server)`` -- async context manager yielding
  an ``httpx.AsyncClient`` bound to the live base URL.
* ``auth_header(api_server)`` -- Bearer header dict.
* ``upload_auth_header(api_server)`` -- explicitly scoped upload key.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import AsyncGenerator, Generator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import NamedTuple

import httpx
import pytest

from mcp_server_phytomni.api.auth import ApiKeyStore

from .loopback_process import (
    BoundedLogTail,
    LoopbackProcessConfig,
    boot_loopback_process,
)

_STARTUP_DEADLINE_DEFAULT = 120.0
_READ_TIMEOUT_DEFAULT = 3600.0
_E2E_SERVICE_TOKEN = "e2e-service-token"
_DEFAULT_APP_MODULE = "mcp_server_phytomni.api.server"
_PROCESS = LoopbackProcessConfig(
    log_tail_lines=500,
    termination_timeout_seconds=30,
)
_CREDENTIAL_PATTERNS = (
    re.compile(
        r"""(?i)(["']?authorization["']?\s*:\s*["']?(?:bearer|basic)\s+)"""
        r"""[^\s"',}]+"""
    ),
    re.compile(r"(?i)(bearer\s+)[^\s\"',}]+"),
    re.compile(
        r"""(?i)(["']?x-(?:service-token|api-key|auth-token|subject-token)"""
        r"""["']?\s*:\s*["']?)[^\s"',}]+"""
    ),
    re.compile(
        r"""(?i)(["']?[A-Za-z0-9_-]*"""
        r"""(?:api[_-]?key|password|passwd|secret|token|access[_-]?key)"""
        r"""[A-Za-z0-9_-]*["']?\s*[=:]\s*["']?)[^\s"',}]+"""
    ),
)
_DSN_CREDENTIAL_PATTERN = re.compile(
    r"([a-z][a-z0-9+.-]*://[^/\s:@]+:)[^@\s/]+(@)",
    re.IGNORECASE,
)
_TOKEN_PREFIX_PATTERN = re.compile(
    r"\b(?:ptm|sk)-[A-Za-z0-9_-]{6,}|\bptm_[A-Za-z0-9_-]{4,}"
)


class ApiServer(NamedTuple):
    """Connection details for one live ``phytomni-api`` subprocess.

    Attributes:
        base_url: Root URL the uvicorn process is bound to.
        api_key: One-time plaintext key minted for this session.
        user_id: The user the key authenticates.
        service_token: Service-principal token wired into the subprocess
            env via ``PHYTOMNI_API_SERVICE_TOKEN`` so admin routes
            (``/v1/api-keys/*``) and delegated lookups
            (``GET /v1/runs?user_id=``) are exercisable from the same
            fixture without a second boot.
        upload_api_key: One-time key scoped to ``files:delegate`` for
            resumable-upload routes.
        log_tail: Read-only bounded subprocess diagnostic lines.
    """

    base_url: str
    api_key: str
    user_id: str
    service_token: str
    upload_api_key: str
    log_tail: BoundedLogTail


def auth_header(server: ApiServer) -> dict[str, str]:
    """Return the Bearer auth header for the issued key.

    Args:
        server: Running API details.

    Returns:
        Mapping with a single ``Authorization`` entry suitable for
        ``httpx`` requests.
    """
    return {"Authorization": f"Bearer {server.api_key}"}


def service_auth_header(server: ApiServer) -> dict[str, str]:
    """Return the ``X-Service-Token`` header for admin-scope calls.

    Using the dedicated header lets a request carry both the user key
    (Authorization) and the service token at the same time, matching
    how the admin routes are accessed in production (Web ops keeps a
    user key for normal traffic but elevates per-call via the header).

    Args:
        server: Running API details.

    Returns:
        Mapping with a single ``X-Service-Token`` entry.
    """
    return {"X-Service-Token": server.service_token}


def upload_auth_header(server: ApiServer) -> dict[str, str]:
    """Return the Bearer header for the explicit upload-control key."""
    return {"Authorization": f"Bearer {server.upload_api_key}"}


def _free_port() -> int:
    """Reserve and release an ephemeral localhost port.

    Returns:
        A port free at call time; the startup health-gate tolerates the
        brief race between releasing and the child re-binding it.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _startup_deadline_seconds() -> float:
    """Return the startup health-gate budget.

    Returns:
        Deadline in seconds. Overrideable via
        ``PHYTOMNI_E2E_API_STARTUP_SECONDS``.
    """
    raw = os.environ.get("PHYTOMNI_E2E_API_STARTUP_SECONDS")
    return float(raw) if raw else _STARTUP_DEADLINE_DEFAULT


def _read_timeout_seconds() -> float:
    """Return the per-request read timeout.

    Returns:
        Read timeout in seconds. Overrideable via
        ``PHYTOMNI_E2E_API_READ_TIMEOUT_SECONDS``. Review/BriefGene
        block the synchronous endpoint up to ~10 min, and long
        analysis jobs need a wider window, so the default is 60 min.
    """
    raw = os.environ.get("PHYTOMNI_E2E_API_READ_TIMEOUT_SECONDS")
    return float(raw) if raw else _READ_TIMEOUT_DEFAULT


def _redact_lines(
    lines: Sequence[str], *, literals: tuple[str, ...] = ()
) -> str:
    """Redact known secrets and credential-shaped tokens from log lines."""
    sanitized: list[str] = []
    for raw_line in lines:
        line = raw_line
        for secret in literals:
            line = line.replace(secret, "[REDACTED]")
        line = _DSN_CREDENTIAL_PATTERN.sub(r"\1[REDACTED]\2", line)
        for pattern in _CREDENTIAL_PATTERNS:
            line = pattern.sub(r"\1[REDACTED]", line)
        line = _TOKEN_PREFIX_PATTERN.sub("[REDACTED]", line)
        sanitized.append(line)
    return "\n".join(sanitized)


def _log_tail(logs: BoundedLogTail) -> str:
    """Return the captured subprocess log tail with credentials redacted."""
    return _redact_lines(logs.snapshot())


def format_sanitized_log_tail(
    server: ApiServer, *, max_lines: int = 80
) -> str:
    """Return a bounded, credential-redacted diagnostic tail for ``server``.

    Args:
        server: Running API handle carrying the bounded subprocess tail.
        max_lines: Maximum trailing lines to include (must be positive).

    Returns:
        Redacted newline-joined log lines, or a placeholder when empty.
    """
    if max_lines < 1:
        raise ValueError("max_lines must be at least 1")
    lines = server.log_tail.snapshot()[-max_lines:]
    if not lines:
        return "(no server logs captured)"
    literals = tuple(
        value
        for value in (
            server.api_key,
            server.service_token,
            server.upload_api_key,
        )
        if value
    )
    return _redact_lines(lines, literals=literals)


def _await_healthy(
    proc: subprocess.Popen[str], base_url: str, logs: BoundedLogTail
) -> None:
    """Block until ``/healthz`` is ok or the deadline elapses.

    Args:
        proc: The running API subprocess (checked for early exit).
        base_url: Base URL the service is expected to bind.
        logs: Captured log tail surfaced on failure.

    Raises:
        RuntimeError: If the subprocess exits or never becomes healthy.
    """
    deadline = time.monotonic() + _startup_deadline_seconds()
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                "API subprocess exited during startup "
                f"(code {proc.returncode}); logs:\n{_log_tail(logs)}"
            )
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{base_url}/healthz")
            if resp.status_code == 200 and resp.json().get("status") == "ok":
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError(
        f"API did not become healthy in time; logs:\n{_log_tail(logs)}"
    )


def _api_command(app_module: str, port: int) -> list[str]:
    """Return the default launcher or a test-only ASGI module command."""
    if app_module == _DEFAULT_APP_MODULE:
        return [sys.executable, "-m", app_module]
    return [
        sys.executable,
        "-m",
        "uvicorn",
        f"{app_module}:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]


@contextmanager
def boot_phytomni_api(
    tmp_path_factory: pytest.TempPathFactory,
    *,
    app_module: str = _DEFAULT_APP_MODULE,
    environment: Mapping[str, str] | None = None,
    tasks_db_path: str | None = None,
) -> Generator[ApiServer, None, None]:
    """Boot the HTTP API subprocess and yield its connection details.

    Mints a throwaway per-user API key in a temp SQLite store, starts
    ``mcp_server_phytomni.api.server`` on an ephemeral port, blocks
    until ``/healthz`` is ok, and tears down on context exit.

    Args:
        tmp_path_factory: Pytest temp-dir factory for the throwaway
            SQLite stores.
        app_module: Importable module launched in the API subprocess.
        environment: Test-only environment additions applied before the
            helper pins its host, port, key store, and task database.
        tasks_db_path: Optional explicit SQLite path for ``PHYTOMNI_TASKS_DB``.

    Yields:
        Connection details for the running API process.
    """
    store_dir = tmp_path_factory.mktemp("api")
    keys_db = str((store_dir / "api_keys.sqlite").resolve())
    runs_db = (
        str(Path(tasks_db_path).resolve())
        if tasks_db_path is not None
        else str((store_dir / "api_runs.sqlite").resolve())
    )
    user_id = "phytomni-api-e2e"
    created = ApiKeyStore(keys_db).create(user_id=user_id, name="api-http-e2e")
    upload_key = ApiKeyStore(keys_db).create(
        user_id=user_id,
        name="api-http-e2e-upload",
        scopes=("files:delegate",),
    )

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env.update(environment or {})
    if environment is None or environment.get("PHYTOMNI_TESTING") != "1":
        env.pop("PHYTOMNI_TESTING", None)
    env["API_HOST"] = "127.0.0.1"
    env["API_PORT"] = str(port)
    env["PHYTOMNI_API_KEYS_DB"] = keys_db
    # ``ApiConfig.API_TASKS_DB_PATH`` accepts ``API_TASKS_DB_PATH`` or
    # ``PHYTOMNI_TASKS_DB``; ``PHYTOMNI_API_RUNS_DB`` is *not* recognised
    # and was being silently dropped, falling back to the default
    # ``server_tasks.db`` in the repo root and polluting the working tree
    # across runs.
    env["PHYTOMNI_TASKS_DB"] = runs_db
    env["PHYTOMNI_API_SERVICE_TOKEN"] = _E2E_SERVICE_TOKEN

    cmd = _api_command(app_module, port)
    with boot_loopback_process(
        cmd, env, base_url, _await_healthy, _PROCESS
    ) as log_tail:
        yield ApiServer(
            base_url,
            created.api_key,
            user_id,
            _E2E_SERVICE_TOKEN,
            upload_key.api_key,
            log_tail,
        )


@asynccontextmanager
async def make_async_client(
    api_server: ApiServer,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """Yield an ``httpx.AsyncClient`` bound to the live API base URL.

    Args:
        api_server: Running API details.

    Yields:
        Async client with a long read timeout and no default auth
        header (so per-call auth shape stays explicit).
    """
    timeout = httpx.Timeout(
        connect=5.0,
        read=_read_timeout_seconds(),
        write=10.0,
        pool=5.0,
    )
    async with httpx.AsyncClient(
        base_url=api_server.base_url, timeout=timeout
    ) as client:
        yield client
