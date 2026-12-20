# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic harnesses, barriers, and fake transports for C5 egress tests."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypedDict, Unpack

import httpx
import pytest

from mcp_server_phytomni.common.http import JsonPostRetry
from mcp_server_phytomni.config.defaults import ServerConfig
from mcp_server_phytomni.config.settings import get_sensitive_config
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    InMemoryWitnessCustodian,
    TestAuthorityRegistry,
    configure_budget,
    open_workspace,
)
from mcp_server_phytomni.experiments.dispatch import (
    EgressController,
    egress_control_scope,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from tests.support.c5_budget import make_policy, setup_authority
from tests.support.c5_witness import (
    BATCH_ID,
    PRODUCER_ID,
    make_dispatch_attempt,
    make_stream_key,
    make_witness_plan,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS
from tests.support.outbound_fakes import (
    RecordingResources,
    all_capacities,
    bounded_await,
    recording_outbound_runtime,
)
from tests.support.relay_fakes import build_relay_app, relay_key_factory

__all__ = [
    "BarrierGaussPool",
    "BarrierPair",
    "BlockedStreamBody",
    "EgressCaseResult",
    "EgressHarness",
    "HarnessOptions",
    "MutableClock",
    "NO_RETRY",
    "RoutingTransport",
    "SAMPLE_RICE_ROWS",
    "configure_relay_env",
    "css_ok_response",
    "decode_json_request",
    "harness_boundary",
    "make_egress_harness",
    "make_gateway_attempt",
    "ok_json_handler",
    "open_controlled_runtime",
    "rerank_scores_response",
]

NO_RETRY = JsonPostRetry(
    timeout=5.0,
    max_retries=0,
    retriable_codes=(500, 502, 503, 504),
    message="request failed",
    network_message="network failed",
)


def ok_json_handler(_req: httpx.Request) -> httpx.Response:
    """Return a minimal synthetic HTTP 200 JSON response."""
    return httpx.Response(200, json={"ok": True})


SAMPLE_RICE_ROWS: tuple[dict[str, str], ...] = (
    {
        "gene_id": "Os01g0100100",
        "msu_gene_id": "LOC_Os01g01010",
        "mapping_version": "rice-id-map-2026.01",
    },
    {
        "gene_id": "Os02g0100200",
        "msu_gene_id": "LOC_Os02g01020",
        "mapping_version": "rice-id-map-2026.01",
    },
)

BOUNDARY_STREAMS: tuple[tuple[str, str], ...] = (
    ("s-http", "direct_http"),
    ("s-css", "direct_css"),
    ("s-nl2sql", "direct_nl2sql"),
    ("s-db", "direct_db"),
    ("s-rcss", "relay_css"),
    ("s-rfwd", "relay_forward"),
    ("s-rbi", "relay_bi"),
    ("s-gw", "relay_gateway"),
)


class HarnessOptions(TypedDict, total=False):
    """Optional overrides for ``make_egress_harness``."""

    turn_cap: int
    scenario_cap: int
    deadline_ts: str | None
    allow_in_process_relay: bool
    trusted_relay_transports: tuple[Any, ...]
    witness_wrapper: Callable[[InMemoryWitnessCustodian], Any] | None


def harness_boundary(
    harness: EgressHarness,
    *,
    metering_boundary: str = "direct_http",
    **extra: Any,
) -> Row:
    """Build a frozen ``authorize_send`` boundary bound to ``harness``."""
    return freeze_row(
        {
            "metering_boundary": metering_boundary,
            "workspace": harness.workspace,
            "witness": harness.witness,
            "grant": harness.grant,
            "scope": harness.scope,
            "clock": harness.clock,
            **extra,
        }
    )


def make_gateway_attempt(call_id: str) -> Row:
    """Build one non-charging ``relay_gateway`` attempt row."""
    return make_dispatch_attempt(
        call_id,
        cell_id="cell-1",
        stream_id="s-gw",
        metering_boundary="relay_gateway",
        call_category="relay_gateway",
        counts_against_tool_budget=False,
    )


@dataclass(frozen=True, slots=True)
class EgressCaseResult:
    """Compact outcome summary for one C5 egress verification scenario."""

    final_sends: int
    charged: int
    gateway_observed: int = 0
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class BarrierPair:
    """Bounded enter/release event pair for async test synchronization."""

    entered: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)


class MutableClock:
    """Mutable UTC millisecond clock supporting explicit deadline jumps."""

    def __init__(self, initial_ts: str = NOW_TS) -> None:
        self._current_ts = initial_ts

    def __call__(self) -> str:
        return self._current_ts

    def advance(self, new_ts: str) -> None:
        """Advance clock to ``new_ts`` for deadline-expiration tests."""
        self._current_ts = new_ts


@dataclass(frozen=True, slots=True)
class AuthorityBundle:
    """Grouped authority registry, grant, scope, and clock for tests."""

    registry: TestAuthorityRegistry
    grant: Row
    scope: Row
    clock: MutableClock


@dataclass
class EgressHarness:
    """Isolated workspace, authority, witness, and egress controller."""

    root: Path
    auth: AuthorityBundle
    witness: InMemoryWitnessCustodian
    workspace: Any
    controller: EgressController
    cell_id: str = "cell-1"

    @property
    def registry(self) -> TestAuthorityRegistry:
        """Return the test authority registry."""
        return self.auth.registry

    @property
    def grant(self) -> Row:
        """Return the active holder grant row."""
        return self.auth.grant

    @property
    def scope(self) -> Row:
        """Return the active authority scope row."""
        return self.auth.scope

    @property
    def clock(self) -> MutableClock:
        """Return the mutable UTC clock."""
        return self.auth.clock


class RoutingTransport(httpx.AsyncBaseTransport):
    """In-process transport dispatching relay paths to ASGI and upstream."""

    def __init__(
        self,
        relay_transport: httpx.AsyncBaseTransport,
        upstream_transport: httpx.AsyncBaseTransport,
        *,
        relay_host: str = "relay.test",
    ) -> None:
        self._relay = relay_transport
        self._upstream = upstream_transport
        self._relay_host = relay_host

    async def handle_async_request(
        self, request: httpx.Request
    ) -> httpx.Response:
        """Route relay URLs to ASGI and all other URLs to fake upstream."""
        if request.url.host == self._relay_host:
            return await self._relay.handle_async_request(request)
        return await self._upstream.handle_async_request(request)

    async def aclose(self) -> None:
        """Close both underlying synthetic transports."""
        await self._relay.aclose()
        await self._upstream.aclose()


class BlockedStreamBody(httpx.AsyncByteStream):
    """Stream body that signals entry and waits on a bounded release gate."""

    def __init__(
        self,
        chunks: tuple[bytes, ...],
        *,
        entered: asyncio.Event,
        release: asyncio.Event,
        timeout_seconds: float = 10.0,
    ) -> None:
        self._chunks = chunks
        self._entered = entered
        self._release = release
        self._timeout = timeout_seconds

    async def __aiter__(self) -> AsyncIterator[bytes]:
        self._entered.set()
        await bounded_await(
            self._release.wait(), timeout_seconds=self._timeout
        )
        for chunk in self._chunks:
            yield chunk


@dataclass
class BarrierGaussPool:
    """Offline fake asyncpg pool with optional acquire/fetch sync barriers."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    acquire_gate: BarrierPair | None = None
    fetch_gate: BarrierPair | None = None
    acquire_count: int = 0
    fetch_count: int = 0
    queries: list[str] = field(default_factory=list)
    fetch_error: BaseException | None = None

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[Any]:
        """Yield a fake connection after optional bounded acquire barrier."""
        self.acquire_count += 1
        if self.acquire_gate is not None:
            self.acquire_gate.entered.set()
            await bounded_await(
                self.acquire_gate.release.wait(),
                timeout_seconds=10.0,
            )

        pool_self = self

        class _Conn:
            """Minimal fake asyncpg connection supporting transaction/fetch."""

            @asynccontextmanager
            async def transaction(
                self, *, readonly: bool = True
            ) -> AsyncIterator[None]:
                """No-op read-only transaction context."""
                assert readonly is True
                yield None

            async def fetch(
                self, sql: str, **kwargs: Any
            ) -> list[dict[str, Any]]:
                """Record fetch call and wait on optional fetch barrier."""
                del kwargs
                pool_self.fetch_count += 1
                pool_self.queries.append(sql)
                if pool_self.fetch_gate is not None:
                    pool_self.fetch_gate.entered.set()
                    await bounded_await(
                        pool_self.fetch_gate.release.wait(),
                        timeout_seconds=10.0,
                    )
                if pool_self.fetch_error is not None:
                    raise pool_self.fetch_error
                return list(pool_self.rows)

        yield _Conn()

    async def close(self) -> None:
        """No-op close for fake pool."""


def configure_relay_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    *,
    relay_mode: bool,
    relay_key: str | None = None,
) -> str:
    """Configure isolated synthetic env vars for CSS, BI, and Relay routes."""
    key = relay_key or relay_key_factory(
        tmp_path, monkeypatch, user_id="c5-user"
    )("*")
    monkeypatch.setenv(
        "PHYTOMNI_RELAY_AUDIT_DB_PATH",
        str(tmp_path / "relay-audit.sqlite"),
    )
    monkeypatch.setenv("RELAY_BASE_URL", "http://relay.test")
    monkeypatch.setenv("PHYTOMNI_RELAY_BASE_URL", "http://relay.test")
    monkeypatch.setenv("PHYTOMNI_RELAY_API_KEY", key)
    monkeypatch.setenv("CSS_URL", "https://css.upstream.test")
    monkeypatch.setenv("PHYTOMNI_CSS_URL", "https://css.upstream.test")
    monkeypatch.setenv("CSS_USERNAME", "css-user")
    monkeypatch.setenv("PHYTOMNI_CSS_USERNAME", "css-user")
    monkeypatch.setenv("CSS_PASSWORD", "css-secret")
    monkeypatch.setenv("PHYTOMNI_CSS_KB_ID", "kb-alpha,kb-beta")
    monkeypatch.setenv("CSS_RERANK_URL", "https://rerank.upstream.test")
    monkeypatch.setenv(
        "PHYTOMNI_CSS_RERANK_URL", "https://rerank.upstream.test"
    )
    monkeypatch.setenv("CSS_RERANK_MODEL", "rerank-model-v1")
    monkeypatch.setenv("PHYTOMNI_CSS_RERANK_MODEL", "rerank-model-v1")
    monkeypatch.setenv("BASE_URL", "https://llm.upstream.test/v1")
    monkeypatch.setenv("API_KEY", "sk-operator-llm-secret")
    monkeypatch.setenv("MODEL_ID", "operator-bound-llm-v2")
    monkeypatch.setenv("DATABASE_URL", "https://nl2sql.upstream.test/query")
    monkeypatch.setenv(
        "PHYTOMNI_DATABASE_URL", "https://nl2sql.upstream.test/query"
    )
    monkeypatch.setenv("PHYTOMNI_MAX_RETRIES", "1")
    monkeypatch.setenv("PHYTOMNI_TIMEOUT", "5.0")
    if relay_mode:
        monkeypatch.setenv("RELAY_MODE", "1")
        monkeypatch.setenv("PHYTOMNI_RELAY_MODE", "1")
    else:
        monkeypatch.delenv("PHYTOMNI_RELAY_MODE", raising=False)
        monkeypatch.delenv("RELAY_MODE", raising=False)
    get_sensitive_config.cache_clear()
    return key


@asynccontextmanager
async def make_egress_harness(
    tmp_path: Path,
    *,
    name: str,
    **options: Unpack[HarnessOptions],
) -> AsyncIterator[EgressHarness]:
    """Open an isolated workspace, authority, witness, and egress gate."""
    root = tmp_path / name
    reg, grant, scope = setup_authority()
    clock = MutableClock(NOW_TS)
    streams = tuple(
        make_stream_key(sid, "cell-1", metering_boundary=mb)
        for sid, mb in BOUNDARY_STREAMS
    )
    base_witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref=f"wit-{name}",
        assigned_cell_ids=("cell-1",),
        initial_streams=streams,
    )
    wrapper = options.get("witness_wrapper")
    effective_witness = (
        wrapper(base_witness) if wrapper is not None else base_witness
    )
    with open_workspace(
        root, make_witness_plan(("cell-1",)), authority=(grant, scope)
    ) as ws:
        configure_budget(
            ws,
            make_policy(
                cell_id="cell-1",
                turn_tool_cap=options.get("turn_cap", 4),
                scenario_tool_cap=options.get("scenario_cap", 4),
                deadline_ts=options.get("deadline_ts"),
            ),
        )
        controller = EgressController(
            workspace=ws,
            witness=effective_witness,
            experiment_id=EXP_ID,
            batch_id=BATCH_ID,
            cell_id="cell-1",
            turn_id="turn-1",
            turn_seq=1,
            producer_id=PRODUCER_ID,
            grant=grant,
            scope=scope,
            clock=clock,
            stream_map={mb: sid for sid, mb in BOUNDARY_STREAMS},
            allow_in_process_relay=options.get("allow_in_process_relay", True),
            trusted_relay_transports=options.get(
                "trusted_relay_transports", ()
            ),
        )
        harness = EgressHarness(
            root=root,
            auth=AuthorityBundle(
                registry=reg, grant=grant, scope=scope, clock=clock
            ),
            witness=base_witness,
            workspace=ws,
            controller=controller,
        )
        with egress_control_scope(controller):
            yield harness


def _build_capacity_config(
    pool_overrides: dict[str, int] | None,
) -> ServerConfig:
    caps = all_capacities(**(pool_overrides or {}))
    update = {
        f"OUTBOUND_{pool.name}_CONCURRENCY": cap
        for pool, cap in caps.items()
        if isinstance(pool, OutboundPoolName)
    }
    return ServerConfig().model_copy(update=update)


@asynccontextmanager
async def open_controlled_runtime(
    upstream_handler: Callable[[httpx.Request], httpx.Response],
    *,
    with_asgi_relay: bool = True,
    pool_overrides: dict[str, int] | None = None,
) -> AsyncIterator[tuple[Any, RoutingTransport | httpx.MockTransport]]:
    """Open an isolated outbound runtime backed by mock upstream + ASGI."""
    upstream = httpx.MockTransport(upstream_handler)
    if with_asgi_relay:
        relay_asgi = httpx.ASGITransport(app=build_relay_app())
        router: RoutingTransport | httpx.MockTransport = RoutingTransport(
            relay_asgi, upstream
        )
        transports: Any = {
            "trusted": router,
            "direct_upstream": upstream,
            "css": upstream,
        }
    else:
        router = upstream
        transports = upstream

    config = _build_capacity_config(pool_overrides)
    resources = RecordingResources(transport=transports)
    async with recording_outbound_runtime(
        config=config, resources=resources
    ) as runtime:
        yield runtime, router


def css_ok_response(kb_id: str) -> httpx.Response:
    """Return one synthetic 200 CSS search response for ``kb_id``."""
    return httpx.Response(
        200,
        json={
            "total_num": 1,
            "result_list": [{"kb_id": kb_id, "text": f"hit-{kb_id}"}],
            "rerank_applied": True,
        },
    )


def rerank_scores_response(doc_count: int) -> httpx.Response:
    """Return one synthetic 200 external rerank response."""
    return httpx.Response(
        200,
        json={
            "data": [
                {"index": idx, "score": 0.9 - (idx * 0.1)}
                for idx in range(doc_count)
            ]
        },
    )


def decode_json_request(request: httpx.Request) -> dict[str, Any]:
    """Decode one JSON request body from a synthetic HTTP request."""
    data = json.loads(request.content.decode("utf-8"))
    assert isinstance(data, dict)
    return data
