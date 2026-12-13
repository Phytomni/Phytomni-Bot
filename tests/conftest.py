# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared pytest fixtures for offline, secret-free test execution.

Defines layer marker hooks, fake secret environment setup, environment flag
helpers, and the autouse HTTP blocker fixture used by repository tests.
"""

from __future__ import annotations

import asyncio
import importlib.util
import os
import socket
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import AsyncExitStack
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Self

import httpx
import pytest

from mcp_server_phytomni.agents.shared.citation_database import (
    resolve_citation_database_path,
)
from mcp_server_phytomni.api.app import create_app
from mcp_server_phytomni.api.auth import ApiKeyStore
from mcp_server_phytomni.config.defaults import ServerConfig
from mcp_server_phytomni.config.settings import (
    get_sensitive_config,
)
from mcp_server_phytomni.func_cache.storage import Storage
from mcp_server_phytomni.runtime.outbound import (
    aclose_outbound_runtime,
    init_outbound_runtime,
)
from mcp_server_phytomni.runtime.request_context import (
    request_context,
)
from tests.support.citation_database import create_valid_citation_database
from tests.support.http_fakes import open_asgi_client
from tests.support.outbound_fakes import QueueTransport, RecordingResources

# The repo-root ``conftest.py`` installs the offline test env before
# pytest reaches this module, so the imports above can stay at the
# top of the file (no E402 / C0413 / noqa needed). See that file's
# module docstring for why the install must precede every
# ``mcp_server_phytomni`` import.

TRUTHY_ENV_VALUES = {"1", "true", "yes", "on"}

TEST_ROOT = Path(__file__).resolve().parent
REPO_ROOT = TEST_ROOT.parent
DEMO_DATA_DIR = (TEST_ROOT.parent / "demo_data").resolve()
_REAL_SYNC_SEND = httpx.Client.send
_REAL_ASYNC_SEND = httpx.AsyncClient.send
TEST_LAYER_MARKERS = {
    "unit": "unit",
    "server": "server",
    "agents": "agent",
    "integration": "integration",
}


@pytest.fixture(scope="session")
def event_loop_policy() -> Iterator[asyncio.AbstractEventLoopPolicy]:
    """Own the bootstrap loop restored by pytest-asyncio after each test."""
    policy = asyncio.get_event_loop_policy()
    bootstrap_loop = policy.new_event_loop()
    policy.set_event_loop(bootstrap_loop)
    try:
        yield policy
    finally:
        policy.set_event_loop(None)
        if not bootstrap_loop.is_closed():
            bootstrap_loop.close()


def _env_flag_enabled(name: str) -> bool:
    """Verify env flag enabled."""
    value = os.environ.get(name, "")
    return value.lower() in TRUTHY_ENV_VALUES


def _layer_marker_for_item(item: pytest.Item) -> str | None:
    """Verify layer marker for item."""
    try:
        relative_path = Path(item.path).resolve().relative_to(TEST_ROOT)
    except ValueError:
        return None

    if not relative_path.parts:
        return None

    return TEST_LAYER_MARKERS.get(relative_path.parts[0])


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Apply repository test layer markers and external-service guards.

    Args:
        items: Collected pytest items to mark or skip.
    """
    allow_integration = _env_flag_enabled("PHYTOMNI_RUN_INTEGRATION")
    allow_network = _env_flag_enabled("PHYTOMNI_ALLOW_NETWORK")

    for item in items:
        layer_marker = _layer_marker_for_item(item)
        if layer_marker is not None:
            item.add_marker(getattr(pytest.mark, layer_marker))

        if item.get_closest_marker("integration") and not allow_integration:
            item.add_marker(
                pytest.mark.skip(
                    reason=(
                        "Set PHYTOMNI_RUN_INTEGRATION=1 to run integration "
                        "tests that may need real external services."
                    )
                )
            )

        if item.get_closest_marker("network") and not allow_network:
            item.add_marker(
                pytest.mark.skip(
                    reason=(
                        "Set PHYTOMNI_ALLOW_NETWORK=1 to run tests that may "
                        "perform external network calls."
                    )
                )
            )


@pytest.fixture(autouse=True)
def _reset_sensitive_config_cache() -> Iterator[None]:
    """Drop ``get_sensitive_config`` cache before every test.

    SensitiveConfig is now lazily cached process-wide via
    ``@lru_cache`` on ``get_sensitive_config``. Module-level imports
    of agent files (which still call ``SensitiveConfig.load()`` at
    import time on some paths) populate the cache before any test
    runs; tests that monkeypatch env vars or settings module attrs
    must see a fresh load. Clearing both before and after keeps
    each test independent of its neighbours and of import-time
    side effects.
    """
    get_sensitive_config.cache_clear()
    try:
        yield
    finally:
        get_sensitive_config.cache_clear()


@pytest.fixture(autouse=True)
def _reset_request_contextvars() -> Iterator[None]:
    """Bracket the three per-request contextvars so tests stay isolated.

    The submit chokepoint in ``mcp/handlers`` now calls ``bind_run_id``
    without an explicit reset — the HTTP middleware's ``finally`` block
    cleans the value up in production. In pytest there is no
    middleware, so a chokepoint binding leaks across tests unless we
    bracket the trio here. Using ``request_context(None, None, None)``
    matches what the middleware does on each request entry.
    """
    with request_context(None, None, None):
        yield


@pytest.fixture(autouse=True, scope="session")
def _default_tasks_db_outside_repo(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Keep the default task registry out of the developer's checkout.

    ``ApiConfig.API_TASKS_DB_PATH`` defaults to ``server_tasks.db`` in the
    working directory, which is also the local server's real registry.
    The lower-precedence ``PHYTOMNI_TASKS_DB`` alias moves that default to
    a session temp file while per-test ``API_TASKS_DB_PATH`` and
    ``tasks_db_path`` overrides still win.
    """
    db_path = tmp_path_factory.mktemp("tasks-db") / "server_tasks.db"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("PHYTOMNI_TASKS_DB", str(db_path))
        yield


@pytest.fixture(autouse=True, scope="session")
def _git_repository_environment_cleared() -> Iterator[None]:
    """Drop the invoking hook's repository variables from the test process.

    Git exports ``GIT_DIR`` and friends to hooks; a pre-push from a linked
    worktree points ``GIT_DIR`` at ``.git/worktrees/<name>``. A fixture that
    then runs ``git init`` in ``tmp_path`` reinitializes that repository and
    writes ``core.bare = true`` into the shared ``.git/config``. Clearing
    ``git rev-parse --local-env-vars`` makes every git call discover its
    repository from its working directory.
    """
    names = subprocess.run(
        ["git", "rev-parse", "--local-env-vars"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    with pytest.MonkeyPatch.context() as patch:
        for name in names:
            patch.delenv(name, raising=False)
        yield


def _git_common_config(root: Path) -> Path | None:
    """Return the shared ``.git/config`` of the checkout running the tests."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    if result.returncode != 0:
        return None
    config = Path(result.stdout.strip()) / "config"
    return config if config.is_file() else None


# ``uv run`` (used by the static-analysis collectors) resolves this
# gitignored lock in checkouts that never ran ``uv sync``, such as the CI
# dependency-floor job; like the hidden tool caches it is not test output.
_TOOL_RESOLVED_ENTRIES = frozenset({"uv.lock"})


def _visible_entries(root: Path) -> frozenset[str]:
    """List the non-hidden top-level entries of the checkout."""
    return frozenset(
        name
        for name in os.listdir(root)
        if not name.startswith(".") and name not in _TOOL_RESOLVED_ENTRIES
    )


@pytest.fixture(autouse=True, scope="session")
def _repository_left_untouched(
    _git_repository_environment_cleared: None,
) -> Iterator[None]:
    """Fail the run when tests write into the invoking checkout.

    Fixture repositories and scratch files belong under pytest temp
    directories. Earlier runs leaked a fixture identity and ``core.bare``
    into ``.git/config`` and dropped database files in the repository
    root; hidden tool caches such as ``.coverage`` and the ``uv.lock``
    that ``uv run`` resolves stay allowed.
    """
    config = _git_common_config(REPO_ROOT)
    config_before = config.read_bytes() if config is not None else None
    entries_before = _visible_entries(REPO_ROOT)
    yield
    problems = []
    if config is not None and config.read_bytes() != config_before:
        problems.append(f"tests modified {config}")
    added = sorted(_visible_entries(REPO_ROOT) - entries_before)
    if added:
        problems.append(f"tests created {added} in {REPO_ROOT}")
    assert not problems, "; ".join(problems)


@pytest.fixture(autouse=True)
def _close_func_cache_storages() -> Iterator[None]:
    """Close registered cache connections after every test."""
    try:
        yield
    finally:
        Storage.close_all()


@pytest.fixture(autouse=True)
def block_external_http(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> Iterator[None]:
    """Block accidental HTTP calls unless a test opts into ``network``.

    Covers ``socket.create_connection``, ``httpx.*.request``, live
    ``httpx.*.send``, the event loop's ``create_connection``, and
    ``getaddrinfo``. In-process transports stay open so ASGI, Mock,
    and Queue clients can restore ``request`` without letting
    outbound ``send`` (used by ``BoundAsyncRequestClient``) hit a
    live socket.

    Args:
        monkeypatch: Pytest monkeypatch fixture used to replace network APIs.
        request: Current pytest fixture request.

    Returns:
        Iterator that yields once while outbound HTTP is blocked.
    """
    if request.node.get_closest_marker("network"):
        yield
        return

    def blocked_create_connection(*args: Any, **kwargs: Any) -> Any:
        """Raise for socket connection attempts in offline tests.

        Args:
            *args: Ignored positional socket arguments.
            **kwargs: Ignored keyword socket arguments.

        Returns:
            Never returns; always raises RuntimeError.
        """
        raise RuntimeError(
            "External network access is disabled for default pytest runs. "
            "Mark the test with @pytest.mark.network to opt in."
        )

    monkeypatch.setattr(socket, "create_connection", blocked_create_connection)

    def blocked_request(*args: Any, **kwargs: Any) -> Any:
        """Raise for sync HTTP requests in offline tests.

        Args:
            *args: Ignored positional HTTP arguments.
            **kwargs: Ignored keyword HTTP arguments.

        Returns:
            Never returns; always raises RuntimeError.
        """
        raise RuntimeError(
            "HTTP requests are disabled for default pytest runs. "
            "Mark the test with @pytest.mark.network to opt in."
        )

    async def blocked_async_request(*args: Any, **kwargs: Any) -> Any:
        """Raise for async HTTP requests in offline tests.

        Args:
            *args: Ignored positional HTTP arguments.
            **kwargs: Ignored keyword HTTP arguments.

        Returns:
            Never returns; always raises RuntimeError.
        """
        raise RuntimeError(
            "HTTP requests are disabled for default pytest runs. "
            "Mark the test with @pytest.mark.network to opt in."
        )

    monkeypatch.setattr(httpx.Client, "request", blocked_request)
    monkeypatch.setattr(
        httpx.AsyncClient,
        "request",
        blocked_async_request,
    )

    def _uses_live_http_transport(client: Any, http_request: Any) -> bool:
        """Return True when send would open a real HTTP socket."""
        transport = getattr(client, "_transport", None)
        lookup = getattr(client, "_transport_for_url", None)
        if callable(lookup):
            try:
                transport = lookup(http_request)
            except (AttributeError, TypeError, ValueError):
                return True
        return isinstance(
            transport, (httpx.HTTPTransport, httpx.AsyncHTTPTransport)
        )

    def blocked_send(client: Any, *args: Any, **kwargs: Any) -> Any:
        """Raise for sync HTTP send in offline tests.

        Args:
            client: The HTTPX client whose send is intercepted.
            *args: Positional send arguments; first item is the request.
            **kwargs: Keyword send arguments, including ``request=``.

        Returns:
            The real send result for in-process transports.

        Raises:
            RuntimeError: If send would use a live HTTP transport.
        """
        http_request = args[0] if args else kwargs.get("request")
        if http_request is None or _uses_live_http_transport(
            client, http_request
        ):
            raise RuntimeError(
                "HTTP requests are disabled for default pytest runs. "
                "Mark the test with @pytest.mark.network to opt in."
            )
        return _REAL_SYNC_SEND(client, *args, **kwargs)

    async def blocked_async_send(
        client: Any, *args: Any, **kwargs: Any
    ) -> Any:
        """Raise for async HTTP send in offline tests.

        Args:
            client: The HTTPX client whose send is intercepted.
            *args: Positional send arguments; first item is the request.
            **kwargs: Keyword send arguments, including ``request=``.

        Returns:
            The real send result for in-process transports.

        Raises:
            RuntimeError: If send would use a live HTTP transport.
        """
        http_request = args[0] if args else kwargs.get("request")
        if http_request is None or _uses_live_http_transport(
            client, http_request
        ):
            raise RuntimeError(
                "HTTP requests are disabled for default pytest runs. "
                "Mark the test with @pytest.mark.network to opt in."
            )
        return await _REAL_ASYNC_SEND(client, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "send", blocked_send)
    monkeypatch.setattr(httpx.AsyncClient, "send", blocked_async_send)

    def blocked_loop_create_connection(*args: Any, **kwargs: Any) -> Any:
        """Raise for async socket connection attempts in offline tests.

        Args:
            *args: Ignored positional loop arguments.
            **kwargs: Ignored keyword loop arguments.

        Returns:
            Never returns; always raises RuntimeError.
        """
        raise RuntimeError(
            "External network access is disabled for default pytest runs. "
            "Mark the test with @pytest.mark.network to opt in."
        )

    def blocked_loop_getaddrinfo(*args: Any, **kwargs: Any) -> Any:
        """Raise for async DNS resolution attempts in offline tests.

        Args:
            *args: Ignored positional DNS arguments.
            **kwargs: Ignored keyword DNS arguments.

        Returns:
            Never returns; always raises RuntimeError.
        """
        raise RuntimeError(
            "External network access is disabled for default pytest runs. "
            "Mark the test with @pytest.mark.network to opt in."
        )

    monkeypatch.setattr(
        asyncio.base_events.BaseEventLoop,
        "create_connection",
        blocked_loop_create_connection,
    )
    monkeypatch.setattr(
        asyncio.base_events.BaseEventLoop,
        "getaddrinfo",
        blocked_loop_getaddrinfo,
    )

    yield


@pytest.fixture(scope="session")
def demo_data_dir() -> Path:
    """Return the absolute path to the committed demo_data/ directory.

    Returns:
        Absolute path to the repository's demo_data root.
    """
    return DEMO_DATA_DIR


@pytest.fixture
def citation_db_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Path]:
    """Provide one explicitly configured schema-v1 citation artifact."""
    path = create_valid_citation_database(tmp_path / "citation.sqlite")
    monkeypatch.setenv("CITATION_DB_PATH", str(path))
    resolve_citation_database_path.cache_clear()
    try:
        yield path
    finally:
        resolve_citation_database_path.cache_clear()


@pytest.fixture(scope="session")
def secret_scanner() -> ModuleType:
    """Load scripts/scan_secrets.py once as an importable module.

    The secret scanner ships as a standalone script rather than a
    package module, so tests load it via importlib. Anchoring the path
    on TEST_ROOT keeps a single, depth-independent source of truth for
    every test directory instead of a per-file ``parents[N]`` walk.

    Returns:
        The imported scan_secrets module object.
    """
    script_path = TEST_ROOT.parent / "scripts" / "scan_secrets.py"
    spec = importlib.util.spec_from_file_location("scan_secrets", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load scan_secrets.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["scan_secrets"] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def instant_retry_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Patch ``asyncio.sleep`` to a no-op so retry backoff is instant.

    Args:
        monkeypatch: Pytest monkeypatch fixture.
    """

    async def _no_sleep(*args: Any, **kwargs: Any) -> None:
        del args, kwargs

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)


def _build_scripted_client_class(
    behaviors: list[Any], calls: dict[str, int]
) -> type:
    """Return a scripted async HTTP client class shared by both fixtures.

    The class is an async context manager whose ``post`` replays one
    scripted behavior per call: an exception instance is raised,
    anything else is returned. ``calls["n"]`` counts POST attempts.
    """
    script = list(behaviors)

    class _FakeClient:
        """Async context-manager HTTP client stub."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            """Ignore client construction arguments."""
            del args, kwargs

        async def __aenter__(self) -> Self:
            """Enter the async context."""
            return self

        async def __aexit__(self, *args: Any) -> None:
            """Exit the async context."""
            del args

        async def post(self, *args: Any, **kwargs: Any) -> Any:
            """Replay the next scripted behavior for one POST."""
            del args, kwargs
            calls["n"] += 1
            behavior = script.pop(0)
            if isinstance(behavior, BaseException):
                raise behavior
            return behavior

        async def request(self, *args: Any, **kwargs: Any) -> Any:
            """Replay one status-classifying bound request attempt."""
            response = await self.post(*args, **kwargs)
            if isinstance(response, httpx.Response):
                response.raise_for_status()
            return response

    return _FakeClient


@pytest.fixture
def fake_client_factory() -> Callable[[list[Any], dict[str, int]], type]:
    """Return a builder for a scripted fake async HTTP client.

    The built class is an async context manager whose ``post`` replays
    one scripted behavior per call: an exception instance is raised,
    anything else is returned. ``calls["n"]`` counts POST attempts.

    Returns:
        ``make(behaviors, calls) -> type`` client-class builder.
    """

    def _make(behaviors: list[Any], calls: dict[str, int]) -> type:
        return _build_scripted_client_class(behaviors, calls)

    return _make


@pytest.fixture(name="outbound_runtime")
async def _outbound_runtime() -> AsyncIterator[Any]:
    """Publish a real outbound runtime backed by a recording transport."""
    transport = QueueTransport()
    resources = RecordingResources(transport=transport)
    runtime = await init_outbound_runtime(
        ServerConfig(),
        factories=resources.factories(),
    )
    try:
        yield SimpleNamespace(
            runtime=runtime,
            transport=transport,
            resources=resources,
        )
    finally:
        await aclose_outbound_runtime()


@pytest.fixture
async def api_client(
    monkeypatch: pytest.MonkeyPatch,
    outbound_runtime: Any,
    tasks_db_path: str,
) -> AsyncIterator[httpx.AsyncClient]:
    """Yield an httpx client wired to the FastAPI app over ASGI.

    The shared ASGI helper restores the real request method because
    ``httpx.ASGITransport`` dispatches in-process and never opens a socket.

    Args:
        monkeypatch: Pytest monkeypatch used to restore the real request.

    Returns:
        Async iterator yielding the bound httpx client.
    """
    monkeypatch.setenv(
        "PHYTOMNI_API_KEYS_DB",
        str(Path(tasks_db_path).with_name("api-keys.sqlite")),
    )
    monkeypatch.setenv("TEMP_DIR", str(Path(tasks_db_path).parent / "temp"))
    del outbound_runtime, tasks_db_path
    async with open_asgi_client(
        monkeypatch, create_app(), base_url="http://api.test"
    ) as client:
        yield client


@pytest.fixture
async def a2ui_client_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[httpx.AsyncClient, httpx.AsyncClient]]:
    """Yield two independent ASGI clients for one shared app state."""
    async with AsyncExitStack() as stack:
        first = await stack.enter_async_context(
            open_asgi_client(
                monkeypatch, create_app(), base_url="http://api.first"
            )
        )
        second = await stack.enter_async_context(
            open_asgi_client(
                monkeypatch, create_app(), base_url="http://api.second"
            )
        )
        yield first, second


@pytest.fixture
def issued_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Point the API key store at a temp db and return a fresh key.

    Args:
        tmp_path: Pytest temp directory for the throwaway SQLite store.
        monkeypatch: Used to set the store-path environment variable.

    Returns:
        A usable plaintext API key bound to user ``u1``.
    """
    db = str(tmp_path / "keys.sqlite")
    monkeypatch.setenv("PHYTOMNI_API_KEYS_DB", db)
    return ApiKeyStore(db).create(user_id="u1").api_key


@pytest.fixture
def chat_completion() -> Callable[..., Any]:
    """Return an async helper posting one chat completion request.

    The client is passed in at call time rather than injected, so this
    fixture does not shadow the ``api_client`` fixture.

    Returns:
        ``post(client, key, *, model, messages, content, **extra)``
        coroutine factory issuing the authenticated POST.
    """

    async def _post(
        client: httpx.AsyncClient,
        key: str,
        *,
        model: str = "phyto-chat",
        messages: Any = None,
        content: str = "hi",
        **extra: Any,
    ) -> httpx.Response:
        """Issue one authenticated chat completion request."""
        if messages is None:
            messages = [{"role": "user", "content": content}]
        body = {"model": model, "messages": messages, **extra}
        return await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json=body,
        )

    return _post


@pytest.fixture(name="tasks_db_path")
def _tasks_db_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """Point the handlers' local task registry at a temp SQLite file.

    Shared by the submit-recording and GetTaskStatus suites so they do
    not duplicate the same ``resolve_tasks_db_path`` monkeypatch idiom
    (root conftest per the one-conftest-per-test-root convention).

    Args:
        monkeypatch: Pytest monkeypatch fixture.
        tmp_path: Pytest temp directory fixture.

    Returns:
        The temp database path the handlers will resolve.
    """
    db_path = str(tmp_path / "tasks.db")
    monkeypatch.setenv("PHYTOMNI_TASKS_DB", db_path)
    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.submit_recorder.resolve_tasks_db_path",
        lambda: db_path,
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.runtime.task_reconcile.resolve_tasks_db_path",
        lambda: db_path,
    )
    monkeypatch.setattr(
        "mcp_server_phytomni.api.app.resolve_tasks_db_path",
        lambda: db_path,
    )
    return db_path


@pytest.fixture(name="cache_db")
def cache_db_fixture(tmp_path: Path) -> Iterator[str]:
    """Yield a temporary func_cache database path and close its singleton.

    Shared by ``tests/unit/func_cache/test_cli.py`` and
    ``tests/unit/func_cache/test_maintenance.py`` (root conftest per
    the one-conftest-per-test-root convention).

    Args:
        tmp_path: Temporary directory provided by pytest.

    Yields:
        Path string for the test's ephemeral SQLite cache.
    """
    db_path = str(tmp_path / "cache.sqlite")
    yield db_path
    Storage.get_instance(db_path).close()


@pytest.fixture(name="cache_db_alpha_one_expired")
def cache_db_alpha_one_expired_fixture(cache_db: str) -> str:
    """Pre-seed ``cache_db`` with alpha k1 expired (``ttl=0``) and k2 live.

    The purge-expired tests in both ``test_cli`` and
    ``test_maintenance`` share the same seed: one expired row and one
    open-ended row under the same func.

    Args:
        cache_db: Temporary cache database path.

    Returns:
        The same ``cache_db`` path, seeded with the two-row mix.
    """
    storage = Storage.get_instance(cache_db)
    storage.set("alpha", "k1", b"v", ttl=0)
    storage.set("alpha", "k2", b"v")
    return cache_db


@pytest.fixture(name="cache_db_two_funcs")
def cache_db_two_funcs_fixture(cache_db: str) -> str:
    """Pre-seed ``cache_db`` with alpha={k1,k2} and beta={k1}.

    Repeated across the stats / purge / reexpire tests in both
    ``test_cli`` and ``test_maintenance``; centralising the seed keeps
    every "two funcs, three live entries" assertion driven by one
    source of truth.

    Args:
        cache_db: Temporary cache database path.

    Returns:
        The same ``cache_db`` path, populated with three entries.
    """
    storage = Storage.get_instance(cache_db)
    storage.set("alpha", "k1", b"v")
    storage.set("alpha", "k2", b"v")
    storage.set("beta", "k1", b"v")
    return cache_db


def _build_fake_obs_client() -> Any:
    """Return a fresh OBS SDK stand-in class with class-level capture state.

    Two fixtures share this helper: ``fake_obs_client_factory`` exposes
    it raw for unit tests that want to control creation timing, and
    ``fake_obs_client`` patches ``storage.obs_relay_ops.ObsClient`` for
    server tests that exercise the relay SDK seam. Each call yields a new
    class so capture state never leaks
    between cases.
    """

    class _FakeStreamReader:
        """Chunked reader stand-in for ``getObject`` stream mode.

        Walks the seeded object bytes in ``read(size)``-sized slices so a
        relay download test exercises the streaming path without a real
        OBS connection.
        """

        def __init__(self, data: bytes) -> None:
            self._data = data
            self._pos = 0
            self.closed = False

        def read(self, size: int = -1) -> bytes:
            """Return up to ``size`` bytes from the current position."""
            if size is None or size < 0:
                chunk = self._data[slice(self._pos, None)]
                self._pos = len(self._data)
                return chunk
            chunk = self._data[slice(self._pos, self._pos + size)]
            self._pos += len(chunk)
            return chunk

        def close(self) -> None:
            """Mark the stream closed (the SDK closes the connection)."""
            self.closed = True

    class _FakeObsClient:
        """Capture-only OBS SDK stand-in for the SDK fallback path.

        Supports ``putContent`` (used by the upload write seam),
        ``getObject`` (writes seeded ``objects`` bytes to ``downloadPath``,
        or streams them through ``body.response`` when loaded out of
        memory), ``getObjectMetadata`` (reports the seeded byte length),
        and ``listObjects`` (returns seeded ``pages`` in order). Tests seed
        ``objects`` / ``pages`` before exercising the download/list ops.
        Class-level state is intentional: each fixture call returns a fresh
        class so one simulated OBS lifecycle can retain objects, page order,
        and captured SDK kwargs across client instances.
        """

        captured: dict[str, Any] = {}
        objects: dict[str, bytes] = {}
        pages: list[Any] = []

        def __init__(self, **kwargs: Any) -> None:
            _FakeObsClient.captured = {"init": kwargs}

        @classmethod
        def reset_state(cls) -> None:
            """Clear captured calls and seeded OBS objects between tests."""
            cls.captured = {}
            cls.objects = {}
            cls.pages = []

        def __getattr__(self, name: str) -> Any:
            """Map OBS SDK camelCase methods to snake-case fakes."""
            sdk_ops = {
                "putContent": self._put_content,
                "getObject": self._get_object,
                "getObjectMetadata": self._get_object_metadata,
                "listObjects": self._list_objects,
            }
            if name in sdk_ops:
                return sdk_ops[name]
            raise AttributeError(name)

        def _put_content(self, **kwargs: Any) -> Any:
            _FakeObsClient.captured["put_content"] = kwargs
            return SimpleNamespace(
                status=200,
                requestId="request-id",
                errorCode=None,
            )

        def _get_object(self, **kwargs: Any) -> Any:
            _FakeObsClient.captured["get_object"] = kwargs
            buffer = _FakeObsClient.objects.get(kwargs["objectKey"], b"")
            download_path = kwargs.get("downloadPath")
            if download_path:
                Path(download_path).write_bytes(buffer)
                return SimpleNamespace(
                    status=200,
                    body=SimpleNamespace(buffer=buffer),
                    requestId="request-id",
                )
            return SimpleNamespace(
                status=200,
                body=SimpleNamespace(response=_FakeStreamReader(buffer)),
                requestId="request-id",
            )

        def _get_object_metadata(self, **kwargs: Any) -> Any:
            _FakeObsClient.captured["get_object_metadata"] = kwargs
            buffer = _FakeObsClient.objects.get(kwargs["objectKey"], b"")
            return SimpleNamespace(
                status=200,
                body=SimpleNamespace(contentLength=len(buffer)),
                requestId="request-id",
            )

        def _list_objects(self, **kwargs: Any) -> Any:
            calls = _FakeObsClient.captured.setdefault("list_calls", [])
            calls.append(kwargs)
            return SimpleNamespace(
                status=200,
                body=_FakeObsClient.pages.pop(0),
                requestId="request-id",
            )

    _FakeObsClient.reset_state()
    return _FakeObsClient


@pytest.fixture
def fake_obs_client_factory() -> Callable[..., Any]:
    """Expose ``_build_fake_obs_client`` as a per-test factory.

    Tests bind the returned class with
    ``monkeypatch.setattr(module, "ObsClient", fake)`` and then read
    ``fake.captured`` (a dict) to assert OBS init kwargs and
    ``putContent`` call arguments. The return type is ``Any`` so static
    checkers do not lose ``captured`` to the bare ``type`` upcast.

    Returns:
        Factory returning a new class on each call.
    """
    return _build_fake_obs_client


@pytest.fixture
def fake_obs_client() -> Any:
    """Return a capturing fake for the runtime-owned OBS client.

    Yields the fake class so tests can inspect ``.captured`` for
    OBS call arguments. Defined in
    conftest (not the test file) so test parameters of the same name
    do not redefine this fixture.

    Args:
    Returns:
        The fake OBS client class.
    """
    return _build_fake_obs_client()
