# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial B1-B6 and M1-M3 test runners for C5 egress gating."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.shared.gauss import (
    _GAUSS_POOL_STATE,
    gauss_query,
)
from mcp_server_phytomni.agents.shared.rice_gene_ids import (
    build_rice_gene_inline_artifact,
    build_rice_gene_mapping_payload,
    resolve_many,
)
from mcp_server_phytomni.api.relay.routes import create_relay_router
from mcp_server_phytomni.auth import iam as auth_iam
from mcp_server_phytomni.common import http as common_http
from mcp_server_phytomni.common.css import CssSearchRequest
from mcp_server_phytomni.common.css_transport import direct_css_search
from mcp_server_phytomni.common.http import (
    JsonPostRequest,
    JsonPostRetry,
    request_response_with_retries,
)
from mcp_server_phytomni.common.relay_client import (
    RelayRequestOptions,
    current_relay_client,
)
from mcp_server_phytomni.contracts.bot_run_config import freeze_row
from mcp_server_phytomni.contracts.canonical_json import CanonicalJsonError
from mcp_server_phytomni.experiments import (
    EgressController,
    ExperimentError,
    authorize_send,
    budget_summary,
    confirm_in_flight_cleared_for_workspace,
    reconcile_in_flight,
)
from mcp_server_phytomni.experiments import _egress_ops as egress_ops_mod
from mcp_server_phytomni.experiments.budget import bind_authority
from mcp_server_phytomni.runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
)
from mcp_server_phytomni.runtime.outbound._egress_gate import (
    canonical_payload_digest,
    extract_transport_for_client,
    relay_gateway_hop,
)
from mcp_server_phytomni.runtime.outbound.http import BoundAsyncRequestClient
from mcp_server_phytomni.runtime.outbound.registry import OutboundPoolRegistry
from tests.support.c5_budget import EXP_ID, NOW_TS
from tests.support.c5_egress_cases import patch_fake_gauss
from tests.support.c5_egress_fakes import (
    NO_RETRY,
    SAMPLE_RICE_ROWS,
    BarrierGaussPool,
    configure_relay_env,
    css_ok_response,
    harness_boundary,
    make_egress_harness,
    make_gateway_attempt,
    ok_json_handler,
    open_controlled_runtime,
)
from tests.support.c5_witness import (
    BATCH_ID,
    PRODUCER_ID,
    FaultyWitnessObserver,
    make_dispatch_attempt,
)
from tests.support.outbound_fakes import all_capacities

__all__ = [
    "run_b1_platform_nl2sql_iam_case",
    "run_b2_cached_real_pool_case",
    "run_b3_witness_and_settle_faults_case",
    "run_b4_send_unknown_no_backoff_case",
    "run_b5_unwired_routes_and_mounts_case",
    "run_b6_closed_schema_and_hardening_case",
    "run_m1_m2_http_and_digest_hardening_case",
    "run_m3_relay_retry_suite",
    "run_m3_rice_gene_extra_coverage",
]

_TWO_RETRY = JsonPostRetry(
    timeout=5.0,
    max_retries=2,
    retriable_codes=(500, 502, 503, 504),
    message="request failed",
    network_message="network failed",
)


def _clear_iam_token_cache() -> None:
    cache = getattr(auth_iam, "_TOKEN_CACHE", None)
    if isinstance(cache, dict):
        cache.clear()


class _FailingBodyStream(httpx.AsyncByteStream):
    """Stream that yields headers first, then raises during ``aread()``."""

    def __init__(
        self, exc: BaseException, chunks: tuple[bytes, ...] = ()
    ) -> None:
        self._exc = exc
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk
        raise self._exc


class _NonRaisingStatusClient:
    """Minimal request client returning a fixed status without raising."""

    def __init__(self, status_code: int) -> None:
        self._status_code = status_code

    async def request(self, *_args: Any, **_kwargs: Any) -> httpx.Response:
        """Return a synthetic HTTP response with ``status_code``."""
        return httpx.Response(self._status_code)

    async def aclose(self) -> None:
        """No-op close hook matching client protocol shape."""


class _IncompleteWitness:
    """Fake witness implementing hooks but omitting ``dispatch_records``."""

    def verify_stream_registered(self, _key: Any) -> None:
        """No-op stream check."""

    def record_send_intent(self, _row: Any) -> None:
        """No-op intent hook."""

    def record_send_outcome(self, _row: Any) -> None:
        """No-op outcome hook."""


async def run_b1_platform_nl2sql_iam_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1: platform relay IAM get_token does not double-charge or swallow."""
    configure_relay_env(monkeypatch, tmp_path / "env-b1", relay_mode=True)
    monkeypatch.setenv("DATABASE_URL", "https://nl2sql.upstream.test/query")
    iam_host = httpx.URL(auth_iam.SERVER_CONFIG.TOKEN_URL).host
    counts = {"iam": 0, "nl2sql": 0}

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == iam_host:
            counts["iam"] += 1
            return httpx.Response(
                201,
                headers={"X-Subject-Token": "fake-iam-token"},
                json={"token": {"id": "ok"}},
            )
        if req.url.host == "nl2sql.upstream.test":
            counts["nl2sql"] += 1
            assert req.headers.get("x-auth-token") == "fake-iam-token"
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                json={"sql": "SELECT 1", "rows": []},
            )
        return httpx.Response(404, request=req)

    async with open_controlled_runtime(_handler, with_asgi_relay=True) as (
        _rt,
        router,
    ):
        relay = current_relay_client()
        async with make_egress_harness(
            tmp_path,
            name="b1-cap1",
            turn_cap=1,
            scenario_cap=1,
            trusted_relay_transports=(router,),
        ) as h1:
            res = await relay.post_json(
                "database/nl2sql",
                {"question": "count rice genes"},
                pool=OutboundPoolName.NL2SQL,
                options=RelayRequestOptions(message="nl2sql failed"),
            )
            assert res["sql"] == "SELECT 1"
            assert counts["iam"] == 1 and counts["nl2sql"] == 1
            assert (
                int(
                    budget_summary(h1.workspace, h1.cell_id)["scenario_actual"]
                )
                == 1
            )
            nl2sql_leaves = [
                r
                for r in h1.controller.leaf_records
                if r["metering_boundary"] == "relay_forward"
            ]
            assert len(nl2sql_leaves) == 1
            assert nl2sql_leaves[0]["call_category"] == "nl2sql"
            assert nl2sql_leaves[0]["charged"] is True

        _clear_iam_token_cache()
        counts["iam"] = counts["nl2sql"] = 0
        async with make_egress_harness(
            tmp_path,
            name="b1-cap0",
            turn_cap=0,
            scenario_cap=0,
            trusted_relay_transports=(router,),
        ) as h0:
            with pytest.raises(ExperimentError) as exc0:
                await relay.post_json(
                    "database/nl2sql",
                    {"question": "blocked"},
                    pool=OutboundPoolName.NL2SQL,
                    options=RelayRequestOptions(message="nl2sql failed"),
                )
            assert exc0.value.code == "scenario_budget_exhausted"
            assert counts["iam"] == 1 and counts["nl2sql"] == 0
            assert (
                int(
                    budget_summary(h0.workspace, h0.cell_id)["scenario_actual"]
                )
                == 0
            )
            assert all(
                not r["counts_against_tool_budget"]
                for r in h0.controller.leaf_records
            )

        _clear_iam_token_cache()
        counts["iam"] = counts["nl2sql"] = 0
        async with make_egress_harness(
            tmp_path,
            name="b1-iam-ctrl",
            turn_cap=2,
            scenario_cap=2,
            trusted_relay_transports=(router,),
        ) as h_rev:
            h_rev.registry.halt_dispatch(EXP_ID, "bot", generation=1)
            with pytest.raises(ExperimentError) as exc_rev:
                await relay.post_json(
                    "database/nl2sql",
                    {"question": "revoked"},
                    pool=OutboundPoolName.NL2SQL,
                    options=RelayRequestOptions(message="nl2sql failed"),
                )
            assert exc_rev.value.code in (
                "dispatch_halted",
                "authority_halt_version_mismatch",
            )
            assert counts["iam"] == 0 and counts["nl2sql"] == 0


async def run_b2_cached_real_pool_case(tmp_path: Path) -> None:
    """B2: cached real asyncpg-module pool on loop must fail closed."""
    calls = {"acquire": 0, "fetch": 0}

    class _FakeRealPool:
        """Fake object masquerading as a cached real asyncpg.Pool."""

        def acquire(self) -> Any:
            """Fail immediately if acquire is reached."""
            calls["acquire"] += 1
            raise AssertionError("acquire must never be called")

        async def close(self) -> None:
            """No-op close for cached real pool fake."""

    _FakeRealPool.__module__ = "asyncpg.pool"
    loop = asyncio.get_running_loop()
    prior = _GAUSS_POOL_STATE.get(loop)
    _GAUSS_POOL_STATE[loop] = _FakeRealPool()
    try:
        async with make_egress_harness(
            tmp_path, name="b2-cached-real", turn_cap=2, scenario_cap=2
        ):
            with pytest.raises(ExperimentError) as exc:
                await gauss_query("SELECT gene_id FROM id_table")
            assert exc.value.code == "unsupported_control_path"
            assert calls["acquire"] == 0 and calls["fetch"] == 0
    finally:
        if prior is None:
            _GAUSS_POOL_STATE.pop(loop, None)
        else:
            _GAUSS_POOL_STATE[loop] = prior


async def _run_pre_send_witness_fault(tmp_path: Path, canary: str) -> None:
    async with (
        open_controlled_runtime(
            lambda _r: css_ok_response("kb-pre"), with_asgi_relay=False
        ) as (rt, _router),
        make_egress_harness(
            tmp_path,
            name="b3-pre",
            turn_cap=2,
            scenario_cap=2,
            witness_wrapper=lambda w: FaultyWitnessObserver(
                w, fail_pre_send=OSError(f"pre {canary}")
            ),
        ) as h_pre,
    ):
        client = rt.http.for_pool(
            OutboundPoolName.CSS_SEARCH,
            profile=OutboundHttpProfile.DIRECT_UPSTREAM,
        )
        with pytest.raises(ExperimentError) as exc:
            await client.request("POST", "https://upstream.test/pre")
        assert exc.value.code == "witness_record_failed"
        assert canary not in str(exc.value)
        assert h_pre.controller.is_halted is True
        assert h_pre.registry.query_state(EXP_ID, "bot")["halt_version"] > 0
        with pytest.raises(ExperimentError) as exc2:
            await client.request("POST", "https://upstream.test/pre2")
        assert exc2.value.code == "dispatch_halted"


async def _run_post_send_witness_fault(tmp_path: Path, canary: str) -> None:
    async with (
        open_controlled_runtime(ok_json_handler, with_asgi_relay=False) as (
            rt,
            _router,
        ),
        make_egress_harness(
            tmp_path,
            name="b3-post",
            turn_cap=2,
            scenario_cap=2,
            witness_wrapper=lambda w: FaultyWitnessObserver(
                w, fail_post_send=OSError(f"post {canary}")
            ),
        ) as h_post,
    ):
        client = rt.http.for_pool(
            OutboundPoolName.CSS_SEARCH,
            profile=OutboundHttpProfile.DIRECT_UPSTREAM,
        )
        with pytest.raises(ExperimentError) as exc:
            await client.request("POST", "https://upstream.test/post")
        assert exc.value.code == "witness_record_failed"
        assert canary not in str(exc.value)
        assert h_post.controller.active_in_flight_count() == 1
        assert h_post.controller.is_halted is True
        assert h_post.registry.query_state(EXP_ID, "bot")["halt_version"] > 0
        with pytest.raises(ExperimentError) as h_exc:
            confirm_in_flight_cleared_for_workspace(
                h_post.workspace,
                h_post.registry,
                partition=(EXP_ID, "bot", 1),
                witness=h_post.witness,
                controller=h_post.controller,
            )
        assert h_exc.value.code == "in_flight_unreconciled"


async def _run_settle_fault(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: str
) -> None:
    async with (
        open_controlled_runtime(ok_json_handler, with_asgi_relay=False) as (
            rt,
            _router,
        ),
        make_egress_harness(
            tmp_path, name="b3-settle-fail", turn_cap=2, scenario_cap=2
        ) as h_s,
    ):

        def _boom_settle(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError(f"sqlite {canary}")

        with monkeypatch.context() as mp:
            mp.setattr(egress_ops_mod, "budget_settle", _boom_settle)
            client = rt.http.for_pool(
                OutboundPoolName.CSS_SEARCH,
                profile=OutboundHttpProfile.DIRECT_UPSTREAM,
            )
            with pytest.raises(ExperimentError) as s_exc:
                await client.request("POST", "https://upstream.test/settle")
            assert s_exc.value.code == "budget_settle_failed"
            assert canary not in str(s_exc.value)
            assert h_s.controller.active_in_flight_count() == 1
            assert h_s.controller.is_halted is True
            assert h_s.registry.query_state(EXP_ID, "bot")["halt_version"] == 1
            rec_s = h_s.witness.dispatch_records[-1]
            assert rec_s["outcome"] == "succeeded"
            assert rec_s["error_code"] is None


async def run_b3_witness_and_settle_faults_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B3: pre/post witness and settle faults halt and keep in-flight."""
    canary = "WITNESS_FAULT_CANARY_XYZ"
    await _run_pre_send_witness_fault(tmp_path, canary)
    await _run_post_send_witness_fault(tmp_path, canary)
    await _run_settle_fault(tmp_path, monkeypatch, canary)


async def run_b4_send_unknown_no_backoff_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B4: send_unknown halts with 0 sleep/retry on direct and relay."""
    sleep_calls = 0

    async def _forbid_sleep(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        raise AssertionError("asyncio.sleep must not run after send_unknown")

    monkeypatch.setattr(common_http.asyncio, "sleep", _forbid_sleep)
    for retry_cfg, label in ((NO_RETRY, "r0"), (_TWO_RETRY, "r2")):
        calls = 0

        def _timeout_handler(req: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            raise httpx.ReadTimeout("timeout after send", request=req)

        configure_relay_env(
            monkeypatch, tmp_path / f"env-b4-d-{label}", relay_mode=False
        )
        async with (
            open_controlled_runtime(_timeout_handler, with_asgi_relay=False),
            make_egress_harness(
                tmp_path, name=f"b4-direct-{label}", turn_cap=3, scenario_cap=3
            ) as hd,
        ):
            with pytest.raises(ExperimentError) as exc_d:
                await direct_css_search(
                    CssSearchRequest(query="unk", kb_id="kb-u"),
                    css_url="https://css.upstream.test",
                    username="css-user",
                    password="css-secret",
                    retry=retry_cfg,
                )
            assert exc_d.value.code == "dispatch_unknown_halted"
            assert calls == 1 and sleep_calls == 0
            assert isinstance(hd.controller.retry_events, tuple)
            assert not hd.controller.retry_events
            assert (
                int(reconcile_in_flight(hd.workspace)["pending_unknown"]) == 1
            )

        calls = 0
        configure_relay_env(
            monkeypatch, tmp_path / f"env-b4-r-{label}", relay_mode=True
        )
        monkeypatch.setenv("PHYTOMNI_MAX_RETRIES", str(retry_cfg.max_retries))
        async with (
            open_controlled_runtime(
                _timeout_handler, with_asgi_relay=True
            ) as (
                _rt,
                router,
            ),
            make_egress_harness(
                tmp_path,
                name=f"b4-relay-{label}",
                turn_cap=3,
                scenario_cap=3,
                trusted_relay_transports=(router,),
            ) as hr,
        ):
            relay = current_relay_client()
            with pytest.raises(ExperimentError) as exc_r:
                await relay.post_json(
                    "llm/chat/completions",
                    {"model": "m", "messages": []},
                    pool=OutboundPoolName.LLM,
                    options=RelayRequestOptions(message="llm failed"),
                )
            assert exc_r.value.code == "dispatch_unknown_halted"
            assert calls == 1 and sleep_calls == 0
            assert isinstance(hr.controller.retry_events, tuple)
            assert not hr.controller.retry_events
            assert (
                int(reconcile_in_flight(hr.workspace)["pending_unknown"]) == 1
            )


async def _assert_mounted_remote_rejected() -> None:
    app = FastAPI()
    app.include_router(create_relay_router())
    remote = httpx.AsyncHTTPTransport()
    mounted_client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        mounts={"https://external.test": remote},
    )
    try:
        resolved = extract_transport_for_client(
            mounted_client,
            base_url="https://external.test/v1/relay/css/search",
        )
        assert resolved is remote
        with (
            pytest.raises(ExperimentError) as exc_m,
            relay_gateway_hop(
                base_url="https://external.test",
                relay_path="css/search",
                target_client=mounted_client,
                method="POST",
            ),
        ):
            pass
        assert exc_m.value.code == "untrusted_relay_path"
    finally:
        await mounted_client.aclose()


async def run_b5_unwired_routes_and_mounts_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B5: unwired routes fail closed and _mounts resolve per base_url."""
    configure_relay_env(monkeypatch, tmp_path / "env-b5", relay_mode=True)
    upstream_hits = 0

    def _hit(_req: httpx.Request) -> httpx.Response:
        nonlocal upstream_hits
        upstream_hits += 1
        return httpx.Response(200, json={"ok": True})

    async with (
        open_controlled_runtime(_hit, with_asgi_relay=True) as (_rt, router),
        make_egress_harness(
            tmp_path,
            name="b5-unwired",
            turn_cap=4,
            scenario_cap=4,
            trusted_relay_transports=(router,),
        ),
    ):
        relay = current_relay_client()
        for path in ("capabilities", "research-input/object-grants"):
            with pytest.raises(ExperimentError) as exc_u:
                await relay.post_json(
                    path,
                    {},
                    pool=OutboundPoolName.RELAY_CONTROL,
                    options=RelayRequestOptions(message="unwired"),
                )
            assert exc_u.value.code == "unsupported_control_path"
        with pytest.raises(ExperimentError) as exc_obs:
            await relay.get_obs_object_to_path(
                "bucket/file.txt", tmp_path / "out.txt", message="obs failed"
            )
        assert exc_obs.value.code == "unsupported_control_path"
        assert upstream_hits == 0
        await _assert_mounted_remote_rejected()


def _assert_b6_bad_boundaries(harness: Any, att: Any) -> None:
    bad_boundaries: tuple[tuple[dict[str, Any], Any, str], ...] = (
        (
            {
                "metering_boundary": "direct_http",
                "untrusted_headers_present": True,
            },
            att,
            "untrusted_relay_path",
        ),
        (
            {
                "metering_boundary": "direct_http",
                "untrusted_headers_present": "yes",
            },
            att,
            "invalid_type",
        ),
        (
            {"metering_boundary": "direct_http", "retry_layer": 123},
            att,
            "invalid_type",
        ),
        (
            {"metering_boundary": "direct_http", "bound_model": float("nan")},
            att,
            "invalid_type",
        ),
        (
            {"metering_boundary": "direct_http", "operation": "  "},
            att,
            "invalid_value",
        ),
        (
            {"metering_boundary": "direct_http", "relay_path": "a\nb"},
            att,
            "invalid_value",
        ),
        (
            {"metering_boundary": "direct_http", "phase": "preflight"},
            cast(Any, "not-a-map"),
            "invalid_type",
        ),
        (
            {
                "metering_boundary": "direct_http",
                "phase": "preflight",
                "grant": harness.grant,
            },
            freeze_row({}),
            "authority_scope_required",
        ),
        (
            {
                "metering_boundary": "direct_http",
                "phase": "preflight",
                "scope": harness.scope,
            },
            freeze_row({}),
            "authority_grant_required",
        ),
    )
    for b_dict, a_arg, expected_code in bad_boundaries:
        with pytest.raises(ExperimentError) as exc:
            authorize_send(freeze_row(b_dict), a_arg)
        assert exc.value.code == expected_code


def _assert_b6_controller_type_checks(harness: Any) -> None:
    with pytest.raises(ExperimentError) as bool_att:
        harness.controller.reserve_leaf(
            {"metering_boundary": "direct_http"}, {"attempt_no": True}
        )
    assert bool_att.value.code == "invalid_type"
    ctor: Any = EgressController
    for key in ("stream_map", "trusted_relay_transports"):
        with pytest.raises(ExperimentError) as bad_c:
            ctor(
                workspace=harness.workspace,
                witness=harness.witness,
                producer_id=PRODUCER_ID,
                turn_seq=1,
                turn_id="turn-1",
                cell_id="cell-1",
                batch_id=BATCH_ID,
                experiment_id=EXP_ID,
                **{key: "bad"},
            )
        assert bad_c.value.code == "invalid_type"


async def run_b6_closed_schema_and_hardening_case(tmp_path: Path) -> None:
    """B6: closed boundary fields, preflight, gateway halt, replay, types."""
    async with make_egress_harness(
        tmp_path, name="b6-hardening", turn_cap=2, scenario_cap=2
    ) as harness:
        att = make_dispatch_attempt(
            "call-b6-1",
            cell_id="cell-1",
            stream_id="s-http",
            metering_boundary="direct_http",
            call_category="tool",
        )
        _assert_b6_bad_boundaries(harness, att)

        bind_authority(harness.workspace, harness.grant, harness.scope)
        gw_att = make_gateway_attempt("call-b6-gw")
        gw_bound = freeze_row(
            {
                "metering_boundary": "relay_gateway",
                "transport_mode": "relay_in_process",
                "workspace": harness.workspace,
                "clock": harness.clock,
            }
        )
        assert authorize_send(gw_bound, gw_att)["authorized"] is True

        res1 = authorize_send(harness_boundary(harness, phase="reserve"), att)
        assert res1["authorized"] is True and res1["state"] == "reserved"
        authorize_send(
            harness_boundary(harness, phase="consume", permit=res1["permit"]),
            att,
        )
        replay = authorize_send(
            harness_boundary(harness, phase="reserve"), att
        )
        assert replay["authorized"] is False and replay["state"] == "consumed"

        harness.workspace.settle(
            freeze_row(
                {
                    "experiment_id": EXP_ID,
                    "dispatch_id": str(res1["dispatch_id"]),
                    "dispatch_confirmation": "send_unknown",
                    "reason": "test_cell_halt",
                    "now_ts": NOW_TS,
                }
            )
        )
        with pytest.raises(ExperimentError) as gw_halted:
            authorize_send(gw_bound, gw_att)
        assert gw_halted.value.code == "cell_dispatch_halted"

        with pytest.raises(ExperimentError) as bad_w:
            confirm_in_flight_cleared_for_workspace(
                harness.workspace,
                harness.registry,
                partition=(EXP_ID, "bot", 1),
                witness=_IncompleteWitness(),
            )
        assert bad_w.value.code == "invalid_type"
        _assert_b6_controller_type_checks(harness)


async def _assert_httpcore_pool_queue_rejected(tmp_path: Path) -> None:
    tight_client = httpx.AsyncClient(
        transport=httpx.AsyncHTTPTransport(
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1)
        )
    )
    try:
        async with make_egress_harness(
            tmp_path, name="m1-httpcore-cap", turn_cap=2, scenario_cap=2
        ):
            for cap in (2, 0):
                pools = OutboundPoolRegistry(
                    all_capacities(css_search=cap), wait_warn_seconds=1.0
                )
                bound_tight = BoundAsyncRequestClient(
                    pools, OutboundPoolName.CSS_SEARCH, tight_client
                )
                with pytest.raises(ExperimentError) as pool_exc:
                    await bound_tight.request(
                        "GET", "https://blocked.invalid/q"
                    )
                assert pool_exc.value.code == "unsupported_control_path"
    finally:
        await tight_client.aclose()


async def run_m1_m2_http_and_digest_hardening_case(tmp_path: Path) -> None:
    """M1+M2: stream redirects, aread fail, 5xx non-raising, pool cap, NaN."""
    with pytest.raises(CanonicalJsonError):
        canonical_payload_digest({"x": float("nan")})
    with pytest.raises((CanonicalJsonError, TypeError)):
        canonical_payload_digest({"bad": object()})

    sends = 0

    def _aread_fail_handler(req: httpx.Request) -> httpx.Response:
        nonlocal sends
        sends += 1
        return httpx.Response(
            200,
            request=req,
            stream=_FailingBodyStream(
                httpx.ReadTimeout("body timeout", request=req)
            ),
        )

    async with (
        open_controlled_runtime(
            _aread_fail_handler, with_asgi_relay=False
        ) as (
            rt,
            _router,
        ),
        make_egress_harness(
            tmp_path, name="m1-hard", turn_cap=4, scenario_cap=4
        ) as harness,
    ):
        with pytest.raises(ExperimentError) as redir_exc:
            async with rt.http.stream(
                OutboundPoolName.CSS_SEARCH,
                "GET",
                "https://upstream.test/redir",
                profile=OutboundHttpProfile.DIRECT_UPSTREAM,
                follow_redirects=True,
            ):
                pass
        assert redir_exc.value.code == "uncontrolled_implicit_retry"
        assert sends == 0

        client = rt.http.for_pool(
            OutboundPoolName.CSS_SEARCH,
            profile=OutboundHttpProfile.DIRECT_UPSTREAM,
        )
        with pytest.raises(httpx.ReadTimeout):
            await client.request("POST", "https://upstream.test/body-fail")
        assert sends == 1
        assert (
            int(reconcile_in_flight(harness.workspace)["pending_unknown"]) == 0
        )
        assert (
            int(budget_summary(harness.workspace, "cell-1")["scenario_actual"])
            == 1
        )

        resp_500 = await request_response_with_retries(
            cast(Any, _NonRaisingStatusClient(500)),
            JsonPostRequest(
                url="https://upstream.test/raw500", json_body={"a": 1}
            ),
            NO_RETRY,
        )
        assert resp_500.status_code == 500
        last_leaf = harness.controller.leaf_records[-1]
        assert last_leaf["outcome"] == "failed"
        assert last_leaf["error_code"] == "http_500"

    await _assert_httpcore_pool_queue_rejected(tmp_path)


async def run_m3_relay_retry_suite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: relay-mode 503 retry and cap-1 exhaustion."""
    configure_relay_env(
        monkeypatch, tmp_path / "env-m3-retry", relay_mode=True
    )
    monkeypatch.setenv("PHYTOMNI_CSS_KB_ID", "kb-r")
    attempts = 0

    def _flaky_relay(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(503, request=req)
        return css_ok_response("kb-r")

    async with (
        open_controlled_runtime(_flaky_relay, with_asgi_relay=True) as (
            _rt,
            router,
        ),
        make_egress_harness(
            tmp_path,
            name="m3-relay-503",
            turn_cap=2,
            scenario_cap=2,
            trusted_relay_transports=(router,),
        ) as h503,
    ):
        relay = current_relay_client()
        out = await relay.post_json(
            "css/search",
            {"query": "retry relay", "kb_id": "kb-r"},
            pool=OutboundPoolName.CSS_SEARCH,
            options=RelayRequestOptions(message="css relay failed"),
        )
        assert out["total_num"] == 1 and attempts == 2
        assert (
            int(budget_summary(h503.workspace, "cell-1")["scenario_actual"])
            == 2
        )

    async with (
        open_controlled_runtime(
            lambda req: httpx.Response(503, request=req), with_asgi_relay=True
        ) as (_rt2, router2),
        make_egress_harness(
            tmp_path,
            name="m3-relay-cap1",
            turn_cap=1,
            scenario_cap=1,
            trusted_relay_transports=(router2,),
        ) as h1,
    ):
        relay2 = current_relay_client()
        with pytest.raises(ExperimentError) as exc1:
            await relay2.post_json(
                "css/search",
                {"query": "cap1 relay", "kb_id": "kb-r"},
                pool=OutboundPoolName.CSS_SEARCH,
                options=RelayRequestOptions(message="css relay failed"),
            )
        assert exc1.value.code == "scenario_budget_exhausted"
        assert (
            int(budget_summary(h1.workspace, "cell-1")["scenario_actual"]) == 1
        )


async def run_m3_rice_gene_extra_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M3: exercise rice_gene_ids wired query_fn, backend error, fast path."""
    rows = [dict(r) for r in SAMPLE_RICE_ROWS]
    two_genes = [(0, "Os01g0100100"), (1, "Os02g0100200")]
    pool_plain = BarrierGaussPool(rows=rows)
    patch_fake_gauss(monkeypatch, pool_plain)
    plain_batch = await resolve_many(two_genes, retry=NO_RETRY, chunk_size=1)
    assert plain_batch.service_error is False and pool_plain.fetch_count == 2
    payload = build_rice_gene_mapping_payload(plain_batch, gene_column_index=0)
    assert payload["gene_column_index"] == 0
    desc, raw_bytes = build_rice_gene_inline_artifact(plain_batch)
    assert desc["media_type"] == "application/json" and json.loads(raw_bytes)

    empty_batch = await resolve_many([], retry=NO_RETRY)
    assert empty_batch.rows == ()
    with pytest.raises(ValueError):
        await resolve_many(two_genes, retry=NO_RETRY, chunk_size=0)

    async with make_egress_harness(
        tmp_path, name="m3-rice-wired", turn_cap=4, scenario_cap=4
    ):
        wired_calls = 0

        async def _wired_fn(_sql: str, _retry: JsonPostRetry) -> Any:
            nonlocal wired_calls
            wired_calls += 1
            return {"message": "ok", "data": rows}

        setattr(_wired_fn, "_c5_egress_wired", True)
        wired_batch = await resolve_many(
            two_genes, retry=NO_RETRY, chunk_size=1, query_fn=_wired_fn
        )
        assert wired_calls == 2 and wired_batch.service_error is False

        async def _failing_wired(_sql: str, _retry: JsonPostRetry) -> Any:
            raise McpError(
                common_http.ErrorData(
                    code=common_http.INTERNAL_ERROR, message="backend down"
                )
            )

        setattr(_failing_wired, "_c5_egress_wired", True)
        err_batch = await resolve_many(
            two_genes, retry=NO_RETRY, chunk_size=1, query_fn=_failing_wired
        )
        assert err_batch.service_error is True
