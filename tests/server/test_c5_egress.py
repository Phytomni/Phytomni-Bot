# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Server tests for C5 direct, relay fanout, retry, and BI per-send gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from tests.support.c5_egress_cases import (
    DEFAULT_RETRY,
    assert_in_flight_blocks_handover,
    run_bi_mode_suite,
    run_db_wait_case,
    run_http_wait_case,
    run_left_one_two_kb_relay,
    run_mirrored_proxy_single_leaf,
    run_rerank_mode_case,
    run_same_payload_twice,
    run_unsupported_remote_relay,
)
from tests.support.c5_egress_fakes import (
    SAMPLE_RICE_ROWS,
    configure_relay_env,
    css_ok_response,
    decode_json_request,
    harness_boundary,
    make_egress_harness,
    make_gateway_attempt,
    open_controlled_runtime,
)
from tests.support.c5_egress_hardening import (
    run_b1_platform_nl2sql_iam_case,
    run_b2_cached_real_pool_case,
    run_b3_witness_and_settle_faults_case,
    run_b4_send_unknown_no_backoff_case,
    run_b5_unwired_routes_and_mounts_case,
    run_b6_closed_schema_and_hardening_case,
    run_m1_m2_http_and_digest_hardening_case,
    run_m3_relay_retry_suite,
    run_m3_rice_gene_extra_coverage,
)
from tests.support.c5_egress_r2 import (
    run_r2_b1_no_reentrant_post_send_settlement,
    run_r2_m1_gauss_send_unknown_and_postgres_error,
)
from tests.support.c5_witness import (
    FaultyWitnessObserver,
    make_dispatch_attempt,
)

from mcp_server_phytomni.agents.shared.gauss import (
    _GAUSS_POOL_STATE,
    gauss_query,
)
from mcp_server_phytomni.agents.shared.rice_gene_ids import resolve_many
from mcp_server_phytomni.common import http as common_http
from mcp_server_phytomni.common.css import CssSearchRequest
from mcp_server_phytomni.common.css_transport import direct_css_search
from mcp_server_phytomni.common.http import (
    JsonPostRequest,
    JsonPostRetry,
    post_json_with_retries,
)
from mcp_server_phytomni.common.relay_client import (
    RelayRequestOptions,
    current_relay_client,
)
from mcp_server_phytomni.contracts.bot_run_config import freeze_row
from mcp_server_phytomni.experiments import (
    ExperimentError,
    authorize_send,
    budget_summary,
    reconcile_in_flight,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName

pytestmark = pytest.mark.server


def _patch_instant_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(common_http.asyncio, "sleep", _no_sleep)


async def test_budget_each_wire_send(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce per-wire-send budgeting across direct, relay, retry, and BI."""
    _patch_instant_sleep(monkeypatch)

    left_one = await run_left_one_two_kb_relay(tmp_path, monkeypatch)
    same_payload = await run_same_payload_twice(tmp_path, monkeypatch)
    mirrored = await run_mirrored_proxy_single_leaf(tmp_path, monkeypatch)
    unsupported = await run_unsupported_remote_relay(tmp_path, monkeypatch)

    assert left_one.final_sends == 1 and left_one.charged == 1
    assert same_payload.charged == 2 and mirrored.charged == 1
    assert unsupported.final_sends == 0


async def _assert_retry_503_cases(tmp_path: Path) -> None:
    attempts_503 = 0

    def _flaky_503(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_503
        attempts_503 += 1
        if attempts_503 == 1:
            return httpx.Response(503, request=req)
        return css_ok_response("kb-retry")

    async with (
        open_controlled_runtime(_flaky_503, with_asgi_relay=False),
        make_egress_harness(
            tmp_path, name="retry-503", turn_cap=2, scenario_cap=2
        ) as harness,
    ):
        res = await direct_css_search(
            CssSearchRequest(query="retry me", kb_id="kb-retry"),
            css_url="https://css.upstream.test",
            username="css-user",
            password="css-secret",
            retry=DEFAULT_RETRY,
        )
        assert res["total_num"] == 1 and attempts_503 == 2
        summary = budget_summary(harness.workspace, harness.cell_id)
        assert int(summary["scenario_actual"]) == 2
        assert len(harness.witness.dispatches) == 2
        assert harness.controller.retry_events[0]["retry_kind"] == (
            "outer_http_status"
        )

    attempts_low = 0

    def _always_503(req: httpx.Request) -> httpx.Response:
        nonlocal attempts_low
        attempts_low += 1
        return httpx.Response(503, request=req)

    async with (
        open_controlled_runtime(_always_503, with_asgi_relay=False),
        make_egress_harness(
            tmp_path, name="retry-cap1", turn_cap=1, scenario_cap=1
        ) as h_cap1,
    ):
        with pytest.raises(ExperimentError) as exc:
            await direct_css_search(
                CssSearchRequest(query="retry cap1", kb_id="kb-1"),
                css_url="https://css.upstream.test",
                username="css-user",
                password="css-secret",
                retry=DEFAULT_RETRY,
            )
        assert exc.value.code == "scenario_budget_exhausted"
        assert attempts_low == 1
        s_cap1 = budget_summary(h_cap1.workspace, h_cap1.cell_id)
        assert int(s_cap1["scenario_actual"]) == 1


async def _assert_connect_and_unknown_cases(tmp_path: Path) -> None:
    conn_calls = 0

    def _flaky_connect(req: httpx.Request) -> httpx.Response:
        nonlocal conn_calls
        conn_calls += 1
        if conn_calls == 1:
            raise httpx.ConnectError("refused", request=req)
        return css_ok_response("kb-conn")

    async with (
        open_controlled_runtime(_flaky_connect, with_asgi_relay=False),
        make_egress_harness(
            tmp_path, name="retry-conn", turn_cap=2, scenario_cap=2
        ) as h_conn,
    ):
        await direct_css_search(
            CssSearchRequest(query="connect retry", kb_id="kb-conn"),
            css_url="https://css.upstream.test",
            username="css-user",
            password="css-secret",
            retry=DEFAULT_RETRY,
        )
        assert conn_calls == 2
        assert h_conn.controller.retry_events[0]["retry_kind"] == (
            "connection_transport"
        )

    unk_calls = 0

    def _read_timeout(req: httpx.Request) -> httpx.Response:
        nonlocal unk_calls
        unk_calls += 1
        raise httpx.ReadTimeout("timed out after send", request=req)

    async with (
        open_controlled_runtime(_read_timeout, with_asgi_relay=False),
        make_egress_harness(
            tmp_path, name="retry-unknown", turn_cap=3, scenario_cap=3
        ) as h_unk,
    ):
        with pytest.raises(ExperimentError) as unk_exc:
            await direct_css_search(
                CssSearchRequest(query="timeout", kb_id="kb-unk"),
                css_url="https://css.upstream.test",
                username="css-user",
                password="css-secret",
                retry=DEFAULT_RETRY,
            )
        assert unk_exc.value.code in (
            "dispatch_unknown_halted",
            "cell_dispatch_halted",
            "unsettled_dispatch_pending",
        )
        assert unk_calls == 1
        inflight = reconcile_in_flight(h_unk.workspace, cell_id=h_unk.cell_id)
        assert int(inflight["pending_unknown"]) == 1


async def test_direct_and_relay_retries_and_unknown_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Track outer HTTP 503 retries, connect retries, and unknown halt."""
    _patch_instant_sleep(monkeypatch)
    configure_relay_env(monkeypatch, tmp_path / "env-retry", relay_mode=False)
    await _assert_retry_503_cases(tmp_path)
    await _assert_connect_and_unknown_cases(tmp_path)
    await run_m3_relay_retry_suite(tmp_path, monkeypatch)


async def test_rerank_bisection_direct_and_relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rerank HTTP 400 bisection charges initial and sub-batches."""
    _patch_instant_sleep(monkeypatch)
    await run_rerank_mode_case(tmp_path, monkeypatch, mode="direct")
    await run_rerank_mode_case(tmp_path, monkeypatch, mode="relay")


async def test_bi_resolve_many_direct_and_relay_and_witness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """BI resolve_many->bi_query->gauss_query enforces zero/1/same-payload."""
    _patch_instant_sleep(monkeypatch)
    rows = [dict(r) for r in SAMPLE_RICE_ROWS]
    await run_bi_mode_suite(tmp_path, monkeypatch, mode="direct", rows=rows)
    await run_bi_mode_suite(tmp_path, monkeypatch, mode="relay", rows=rows)

    two_genes = [(0, "Os01g0100100"), (1, "Os02g0100200")]
    async with make_egress_harness(
        tmp_path, name="bi-unwired", turn_cap=2, scenario_cap=2
    ):
        custom_calls = 0

        async def _unwired_fn(_sql: str, _retry: JsonPostRetry) -> Any:
            nonlocal custom_calls
            custom_calls += 1
            return {"message": "ok", "data": []}

        with pytest.raises(ExperimentError) as exc_unwired:
            await resolve_many(
                two_genes, retry=DEFAULT_RETRY, query_fn=_unwired_fn
            )
        assert exc_unwired.value.code == "unsupported_control_path"
        assert custom_calls == 0

        monkeypatch.undo()
        _GAUSS_POOL_STATE.clear()
        with pytest.raises(ExperimentError) as exc_real:
            await gauss_query("SELECT 1")
        assert exc_real.value.code == "unsupported_control_path"


async def test_relay_forward_model_binding_and_implicit_retry_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Relay forward binds operator model + witness; implicit retries block."""
    configure_relay_env(monkeypatch, tmp_path / "env-fwd", relay_mode=True)
    seen_upstream_models: list[str] = []

    def _upstream(req: httpx.Request) -> httpx.Response:
        if req.url.host == "llm.upstream.test":
            body = decode_json_request(req)
            seen_upstream_models.append(str(body["model"]))
            return httpx.Response(
                200,
                headers={"content-type": "application/json"},
                content=json.dumps(
                    {
                        "id": "cmpl-1",
                        "model": "upstream-reported-v2",
                        "choices": [{"message": {"content": "ok"}}],
                    }
                ).encode("utf-8"),
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            json={"data": [[1]], "header": [{"caption": "n"}]},
        )

    async with (
        open_controlled_runtime(_upstream, with_asgi_relay=True) as (
            _rt,
            router,
        ),
        make_egress_harness(
            tmp_path,
            name="relay-fwd",
            turn_cap=1,
            scenario_cap=1,
            trusted_relay_transports=(router,),
        ) as harness,
    ):
        relay = current_relay_client()
        llm_resp = await relay.post_json(
            "llm/chat/completions",
            {
                "model": "caller-requested-llm",
                "messages": [{"role": "user", "content": "hi"}],
            },
            pool=OutboundPoolName.LLM,
            options=RelayRequestOptions(message="llm relay failed"),
        )
        assert llm_resp["model"] == "upstream-reported-v2"
        assert seen_upstream_models == ["operator-bound-llm-v2"]
        s_fwd = budget_summary(harness.workspace, harness.cell_id)
        assert int(s_fwd["scenario_actual"]) == 0
        assert len(harness.witness.dispatches) == 1
        llm_leaf = harness.controller.leaf_records[0]
        assert llm_leaf["metering_boundary"] == "relay_forward"
        assert llm_leaf["configured_model"] == "caller-requested-llm"
        assert llm_leaf["bound_model"] == "operator-bound-llm-v2"
        assert llm_leaf["reported_model"] == "upstream-reported-v2"

        implicit_client = httpx.AsyncClient(
            transport=httpx.AsyncHTTPTransport(retries=2)
        )
        try:
            with pytest.raises(ExperimentError) as imp_exc:
                await post_json_with_retries(
                    cast(Any, implicit_client),
                    JsonPostRequest(
                        url="https://blocked.invalid/test",
                        json_body={"q": 1},
                    ),
                    DEFAULT_RETRY,
                )
            assert imp_exc.value.code == "uncontrolled_implicit_retry"
        finally:
            await implicit_client.aclose()


def _assert_authorize_send_negatives(harness: Any, leaf_attempt: Any) -> None:
    """Assert closed-schema, boundary, phase, and witness fault rejections."""
    canary = "SECRET_UNTRUSTED_TOKEN_CANARY"
    bad_cases: tuple[tuple[Any, Any, str], ...] = (
        (cast(Any, "not-a-map"), leaf_attempt, "invalid_type"),
        (
            freeze_row({"metering_boundary": canary}),
            leaf_attempt,
            "invalid_metering_boundary",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "relay_gateway",
                    "transport_mode": "bad_mode",
                }
            ),
            leaf_attempt,
            "invalid_value",
        ),
        (
            freeze_row(
                {"metering_boundary": "relay_gateway", "is_leaf": True}
            ),
            leaf_attempt,
            "invalid_value",
        ),
        (
            freeze_row({"metering_boundary": "direct_http", "phase": "bogus"}),
            leaf_attempt,
            "invalid_value",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "relay_gateway",
                    "phase": "reserve",
                }
            ),
            leaf_attempt,
            "invalid_value",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "direct_http",
                    "phase": "observe_gateway",
                }
            ),
            leaf_attempt,
            "invalid_value",
        ),
        (
            freeze_row(
                {"metering_boundary": "direct_http", "permit": "bad-permit"}
            ),
            leaf_attempt,
            "invalid_type",
        ),
        (
            freeze_row({"metering_boundary": "direct_http", "grant": "bad"}),
            leaf_attempt,
            "invalid_type",
        ),
        (
            freeze_row({"metering_boundary": "direct_http", "clock": 123}),
            leaf_attempt,
            "invalid_type",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "direct_http",
                    "trusted_authority_channel": False,
                }
            ),
            leaf_attempt,
            "untrusted_relay_path",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "direct_css",
                    "workspace": harness.workspace,
                    "witness": harness.witness,
                }
            ),
            leaf_attempt,
            "boundary_mismatch",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "direct_http",
                    "witness": harness.witness,
                }
            ),
            leaf_attempt,
            "workspace_required",
        ),
        (
            freeze_row(
                {
                    "metering_boundary": "direct_http",
                    "phase": "consume",
                    "workspace": harness.workspace,
                    "witness": harness.witness,
                }
            ),
            leaf_attempt,
            "permit_required",
        ),
    )
    for boundary_arg, attempt_arg, expected_code in bad_cases:
        with pytest.raises(ExperimentError) as exc:
            authorize_send(boundary_arg, attempt_arg)
        assert exc.value.code == expected_code
        assert canary not in str(exc.value)


def _assert_faulty_witness_pre_send(harness: Any) -> None:
    canary = "SECRET_UNTRUSTED_TOKEN_CANARY"
    faulty = FaultyWitnessObserver(
        harness.witness, fail_pre_send=OSError(f"boom {canary}")
    )
    with pytest.raises(ExperimentError) as wf_exc:
        authorize_send(
            freeze_row(
                {
                    "metering_boundary": "direct_http",
                    "workspace": harness.workspace,
                    "witness": faulty,
                    "grant": harness.grant,
                    "scope": harness.scope,
                    "clock": harness.clock,
                }
            ),
            make_dispatch_attempt(
                "call-faulty-wit",
                cell_id="cell-1",
                stream_id="s-http",
                metering_boundary="direct_http",
                call_category="tool",
            ),
        )
    assert wf_exc.value.code == "witness_record_failed"
    assert canary not in str(wf_exc.value)


async def test_authorize_send_contract_and_non_experiment_invariance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify authorize_send public API and unchanged non-experiment paths."""
    async with make_egress_harness(
        tmp_path, name="auth-api", turn_cap=1, scenario_cap=1
    ) as harness:
        gw_attempt = make_gateway_attempt("call-gw-api")
        gw_res = authorize_send(
            freeze_row(
                {
                    "metering_boundary": "relay_gateway",
                    "transport_mode": "relay_in_process",
                    "trusted_authority_channel": True,
                    "workspace": harness.workspace,
                    "witness": harness.witness,
                    "grant": harness.grant,
                    "scope": harness.scope,
                }
            ),
            gw_attempt,
        )
        assert gw_res["authorized"] is True
        assert gw_res["is_leaf"] is False
        assert gw_res["charged"] is False
        assert gw_res["dispatch_id"] is None

        leaf_attempt = make_dispatch_attempt(
            "call-leaf-api",
            cell_id="cell-1",
            stream_id="s-http",
            metering_boundary="direct_http",
            call_category="tool",
        )
        leaf_res = authorize_send(harness_boundary(harness), leaf_attempt)
        assert leaf_res["authorized"] is True
        assert leaf_res["is_leaf"] is True
        assert leaf_res["charged"] is True
        assert leaf_res["dispatch_id"] in harness.witness.dispatches

        with pytest.raises(ExperimentError) as cap_exc:
            authorize_send(
                harness_boundary(harness),
                make_dispatch_attempt(
                    "call-leaf-api-2",
                    cell_id="cell-1",
                    stream_id="s-http",
                    metering_boundary="direct_http",
                    call_category="tool",
                ),
            )
        assert cap_exc.value.code == "scenario_budget_exhausted"

        _assert_authorize_send_negatives(harness, leaf_attempt)

    async with make_egress_harness(
        tmp_path, name="auth-api-fault", turn_cap=1, scenario_cap=1
    ) as h_fault:
        _assert_faulty_witness_pre_send(h_fault)

    configure_relay_env(monkeypatch, tmp_path / "env-plain", relay_mode=True)
    seen_headers: list[dict[str, str]] = []

    def _plain_upstream(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        if req.url.host == "llm.upstream.test":
            return httpx.Response(
                401,
                content=b"echo sk-operator-llm-secret",
                headers={"content-type": "text/plain"},
            )
        return css_ok_response("kb-plain")

    async with open_controlled_runtime(_plain_upstream, with_asgi_relay=True):
        relay = current_relay_client()
        ok = await relay.post_json(
            "css/search",
            {"query": "plain", "kb_id": "kb-plain"},
            pool=OutboundPoolName.CSS_SEARCH,
            options=RelayRequestOptions(message="plain css failed"),
        )
        assert ok["total_num"] == 1
        with pytest.raises(McpError):
            await relay.post_json(
                "llm/chat/completions",
                {"model": "x", "messages": []},
                pool=OutboundPoolName.LLM,
                options=RelayRequestOptions(message="plain llm failed"),
            )
        assert any(
            h.get("authorization") == "Bearer sk-operator-llm-secret"
            for h in seen_headers
        )


async def test_revoked_while_waiting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Revoke/deadline/halt while blocked at acquire yields 0 sends."""
    for kind in ("buffered", "stream"):
        for mutation in ("revoke", "deadline", "halt"):
            await run_http_wait_case(tmp_path, kind=kind, mutation=mutation)
    for mutation in ("revoke", "deadline", "halt"):
        await run_db_wait_case(tmp_path, monkeypatch, mutation=mutation)
    await assert_in_flight_blocks_handover(tmp_path, monkeypatch)


async def test_b1_b2_platform_iam_and_cached_real_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B1+B2: platform IAM non-tool scope and cached real asyncpg rejection."""
    await run_b1_platform_nl2sql_iam_case(tmp_path, monkeypatch)
    await run_b2_cached_real_pool_case(tmp_path)


async def test_b3_b4_witness_faults_and_send_unknown_halt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B3+B4: witness/settle fault halts and zero-backoff send_unknown halt."""
    await run_b3_witness_and_settle_faults_case(tmp_path, monkeypatch)
    await run_b4_send_unknown_no_backoff_case(tmp_path, monkeypatch)


async def test_b5_b6_unwired_routes_mounts_and_closed_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B5+B6: unwired routes, mount resolution, and closed schema checks."""
    await run_b5_unwired_routes_and_mounts_case(tmp_path, monkeypatch)
    await run_b6_closed_schema_and_hardening_case(tmp_path)


async def test_m1_m2_m3_http_digest_and_rice_gene_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """M1-M3: stream redirects, aread fail, pool cap, NaN digest, rice IDs."""
    await run_m1_m2_http_and_digest_hardening_case(tmp_path)
    await run_m3_rice_gene_extra_coverage(tmp_path, monkeypatch)


async def test_r2_post_send_fault_and_gauss_send_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-B1/M1: no re-entrant post-send settle and GaussDB send_unknown."""
    await run_r2_b1_no_reentrant_post_send_settlement(tmp_path, monkeypatch)
    await run_r2_m1_gauss_send_unknown_and_postgres_error(
        tmp_path, monkeypatch
    )
