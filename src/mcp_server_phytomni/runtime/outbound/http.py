# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Fixed HTTP profiles bound to logical outbound request pools."""

from __future__ import annotations

import asyncio
import ssl
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from functools import partial
from typing import Any

import httpx

from ...config.defaults import ServerConfig
from ..async_utils import log_task_failure
from ..cleanup import run_bounded_cleanup
from ._egress_gate import (
    EgressLease,
    HttpLeafRequest,
    check_client_implicit_retries,
    current_egress_gate,
    finish_http_response,
    reserve_http_boundary_leaf,
    settle_http_leaf_error,
)
from .models import OutboundHttpProfile, OutboundPoolName
from .registry import OutboundPoolRegistry

type VerifyArg = bool | ssl.SSLContext
type AsyncClientFactory = Callable[..., httpx.AsyncClient]


def _resolve_verify(config: ServerConfig) -> VerifyArg:
    """Return the centrally configured HTTPX TLS verification argument."""
    if not config.TLS_VERIFY:
        return False
    if config.CA_BUNDLE:
        return ssl.create_default_context(cafile=config.CA_BUNDLE)
    return True


def _resolve_css_verify(config: ServerConfig) -> VerifyArg:
    """Return the CSS HTTPX TLS verification argument."""
    if not config.CSS_TLS_VERIFY:
        return False
    if config.CSS_CA_BUNDLE:
        return ssl.create_default_context(cafile=config.CSS_CA_BUNDLE)
    return True


@dataclass(frozen=True, slots=True)
class OutboundHttpFactories:
    """Construction seams for the three process-owned HTTP profiles."""

    trusted: AsyncClientFactory = httpx.AsyncClient
    direct_upstream: AsyncClientFactory = httpx.AsyncClient
    css: AsyncClientFactory = httpx.AsyncClient


class BoundAsyncRequestClient:
    """Bind every buffered or streamed attempt to one logical pool."""

    _c5_deferred_egress_admit = True

    def __init__(
        self,
        pools: OutboundPoolRegistry,
        pool: OutboundPoolName,
        profile_client: httpx.AsyncClient,
    ) -> None:
        self._pools = pools
        self._pool = pool
        self._profile_client = profile_client

    @property
    def profile_client(self) -> httpx.AsyncClient:
        """Expose the owned profile client for identity-only diagnostics."""
        return self._profile_client

    async def request(
        self,
        method: str,
        url: str,
        **kwargs: Any,
    ) -> httpx.Response:
        """Run one fully buffered, status-classified leased attempt."""
        gate = current_egress_gate()
        lease: EgressLease | None = None
        owned = False
        if gate is not None:
            check_client_implicit_retries(
                gate,
                self._profile_client,
                request_kwargs=kwargs,
                pool_capacity=self._pools.snapshot(self._pool).capacity,
            )
            lease, owned = reserve_http_boundary_leaf(
                gate,
                HttpLeafRequest(
                    method=method,
                    url=url,
                    default_service=self._pool.value,
                    payload_extra={"pool": self._pool.value},
                    reuse_active=True,
                ),
            )
        headers_received = False
        status_code: int | None = None
        try:
            request = self._profile_client.build_request(method, url, **kwargs)
            async with self._pools.lease(self._pool):
                if gate is not None and lease is not None:
                    gate.admit_leaf(lease)
                response = await self._profile_client.send(
                    request,
                    stream=True,
                )
                headers_received = True
                status_code = response.status_code
                try:
                    await response.aread()
                    response.raise_for_status()
                finally:
                    await run_bounded_cleanup(
                        response.aclose(),
                        operation="response_close",
                    )
        except BaseException as exc:
            if gate is not None and lease is not None:
                if owned:
                    conf = settle_http_leaf_error(
                        gate,
                        lease,
                        exc,
                        headers_received=headers_received,
                        status_code=status_code,
                    )
                    if conf == "send_unknown" and not isinstance(
                        exc, asyncio.CancelledError
                    ):
                        gate.raise_send_unknown()
                elif headers_received:
                    lease.mark_headers_received(status_code)
            raise
        if owned:
            finish_http_response(gate, lease, status_code=response.status_code)
        return response


class OutboundHttpRuntime:
    """Own three HTTPX profiles and bind them to typed pools."""

    def __init__(
        self,
        pools: OutboundPoolRegistry,
        *,
        trusted: httpx.AsyncClient,
        direct_upstream: httpx.AsyncClient,
        css: httpx.AsyncClient | None = None,
    ) -> None:
        self._pools = pools
        self.trusted = trusted
        self.direct_upstream = direct_upstream
        self.css = css if css is not None else direct_upstream
        self._owns_css = css is not None
        self._close_task: asyncio.Task[None] | None = None

    def _profile_client(
        self, profile: OutboundHttpProfile
    ) -> httpx.AsyncClient:
        """Return the fixed client selected by a typed profile."""
        if profile is OutboundHttpProfile.TRUSTED:
            return self.trusted
        if profile is OutboundHttpProfile.DIRECT_UPSTREAM:
            return self.direct_upstream
        if profile is OutboundHttpProfile.CSS:
            return self.css
        raise ValueError(f"unsupported outbound HTTP profile: {profile}")

    def for_pool(
        self,
        pool: OutboundPoolName,
        *,
        profile: OutboundHttpProfile = OutboundHttpProfile.TRUSTED,
    ) -> BoundAsyncRequestClient:
        """Bind one fixed HTTP profile to one service pool."""
        return BoundAsyncRequestClient(
            self._pools,
            pool,
            self._profile_client(profile),
        )

    @asynccontextmanager
    async def stream(
        self,
        pool: OutboundPoolName,
        method: str,
        url: str,
        *,
        profile: OutboundHttpProfile = OutboundHttpProfile.TRUSTED,
        **kwargs: Any,
    ) -> AsyncIterator[httpx.Response]:
        """Hold one typed lease through a streaming response lifetime."""
        gate = current_egress_gate()
        lease: EgressLease | None = None
        if gate is not None:
            check_client_implicit_retries(
                gate,
                self._profile_client(profile),
                request_kwargs=kwargs,
                pool_capacity=self._pools.snapshot(pool).capacity,
            )
            lease, _ = reserve_http_boundary_leaf(
                gate,
                HttpLeafRequest(
                    method=method,
                    url=url,
                    default_service=pool.value,
                    payload_extra={"pool": pool.value},
                ),
            )
        stream_state: list[int | None] = [None]
        try:
            response_context = self._profile_client(profile).stream(
                method,
                url,
                **kwargs,
            )
            async with AsyncExitStack() as stack:
                await stack.enter_async_context(self._pools.lease(pool))
                if gate is not None and lease is not None:
                    gate.admit_leaf(lease)
                response = await stack.enter_async_context(response_context)
                stream_state[0] = response.status_code
                yield response
        except BaseException as exc:
            if gate is not None and lease is not None:
                conf = settle_http_leaf_error(
                    gate,
                    lease,
                    exc,
                    headers_received=stream_state[0] is not None,
                    status_code=stream_state[0],
                )
                if conf == "send_unknown" and not isinstance(
                    exc, asyncio.CancelledError
                ):
                    gate.raise_send_unknown()
            raise
        finish_http_response(gate, lease, status_code=stream_state[0])

    async def _close_resources(self) -> None:
        """Close fixed profiles in reverse construction order."""
        try:
            if self._owns_css:
                await self.css.aclose()
        finally:
            try:
                await self.direct_upstream.aclose()
            finally:
                await self.trusted.aclose()

    async def aclose(self) -> None:
        """Close all owned profiles exactly once."""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_resources())
            self._close_task.add_done_callback(
                partial(log_task_failure, operation="http_shutdown")
            )
        await asyncio.wait({self._close_task})
        self._close_task.result()


def build_outbound_http_runtime(
    config: ServerConfig,
    pools: OutboundPoolRegistry,
    stack: AsyncExitStack,
    *,
    factories: OutboundHttpFactories | None = None,
) -> OutboundHttpRuntime:
    """Construct all profiles privately and register reverse cleanup."""
    resolved_factories = factories or OutboundHttpFactories()
    limits = httpx.Limits(
        max_connections=config.HTTP_MAX_CONNECTIONS,
        max_keepalive_connections=config.HTTP_MAX_KEEPALIVE,
    )
    common = {
        "verify": _resolve_verify(config),
        "timeout": None,
        "limits": limits,
    }
    common_css = {
        "verify": _resolve_css_verify(config),
        "timeout": None,
        "limits": limits,
    }
    trusted: httpx.AsyncClient | None = None
    direct_upstream: httpx.AsyncClient | None = None
    css: httpx.AsyncClient | None = None
    runtime: OutboundHttpRuntime | None = None

    async def close_resources() -> None:
        """Close partial construction or the published runtime."""
        if runtime is not None:
            await runtime.aclose()
            return
        if css is not None:
            await css.aclose()
        if direct_upstream is not None:
            await direct_upstream.aclose()
        if trusted is not None:
            await trusted.aclose()

    stack.push_async_callback(close_resources)
    trusted = resolved_factories.trusted(**common)
    direct_upstream = resolved_factories.direct_upstream(
        **common,
        trust_env=False,
    )
    css = resolved_factories.css(
        **common_css,
        trust_env=False,
    )
    runtime = OutboundHttpRuntime(
        pools,
        trusted=trusted,
        direct_upstream=direct_upstream,
        css=css,
    )
    return runtime
