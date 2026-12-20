# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Reusable C5 egress test scenarios and bounded barrier helpers."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import pytest

from mcp_server_phytomni.agents.shared import gauss as gauss_mod
from mcp_server_phytomni.agents.shared.gauss import (
    _GAUSS_POOL_STATE,
    gauss_query,
)
from mcp_server_phytomni.agents.shared.rice_gene_ids import resolve_many
from mcp_server_phytomni.agents.shared.sql import bi_query
from mcp_server_phytomni.common.css import CssSearchRequest
from mcp_server_phytomni.common.css_transport import (
    direct_css_rerank_batch,
    direct_css_search,
    rerank_documents_with_bisection,
)
from mcp_server_phytomni.common.http import JsonPostRetry
from mcp_server_phytomni.common.relay_client import (
    RelayRequestOptions,
    current_relay_client,
)
from mcp_server_phytomni.experiments import (
    ExperimentError,
    budget_summary,
    mint_process_identity,
    reconcile_in_flight,
)
from mcp_server_phytomni.experiments.dispatch import (
    confirm_in_flight_cleared_for_workspace,
)
from mcp_server_phytomni.runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
)
from tests.support.c5_budget import LATER_TS_1, PAST_DEADLINE_TS
from tests.support.c5_egress_fakes import (
    BarrierGaussPool,
    BarrierPair,
    BlockedStreamBody,
    EgressCaseResult,
    EgressHarness,
    configure_relay_env,
    css_ok_response,
    decode_json_request,
    make_egress_harness,
    open_controlled_runtime,
    rerank_scores_response,
)
from tests.support.c5_witness import make_cutoff
from tests.support.c5_workspace import EXP_ID
from tests.support.outbound_fakes import (
    bounded_await,
    bounded_wait_for_event,
    managed_async_task,
)

__all__ = [
    "DEFAULT_RETRY",
    "assert_in_flight_blocks_handover",
    "patch_fake_gauss",
    "run_bi_mode_suite",
    "run_db_wait_case",
    "run_http_wait_case",
    "run_left_one_two_kb_relay",
    "run_mirrored_proxy_single_leaf",
    "run_rerank_mode_case",
    "run_same_payload_twice",
    "run_unsupported_remote_relay",
]

DEFAULT_RETRY = JsonPostRetry(
    timeout=5.0,
    max_retries=1,
    retriable_codes=(503,),
    message="controlled egress request failed",
)
_WAIT_ERROR_CODES = {
    "revoke": ("authority_revoked", "permit_revoked"),
    "deadline": ("permit_expired",),
    "halt": ("dispatch_halted", "halt_version_mismatch"),
}


def patch_fake_gauss(
    monkeypatch: pytest.MonkeyPatch, pool: BarrierGaussPool
) -> None:
    """Replace ``asyncpg.create_pool`` with ``pool`` and clear loop cache."""

    async def _create_fake_pool(*_args: Any, **_kwargs: Any) -> Any:
        return pool

    monkeypatch.setattr(gauss_mod.asyncpg, "create_pool", _create_fake_pool)
    _GAUSS_POOL_STATE.clear()


async def run_left_one_two_kb_relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> EgressCaseResult:
    """Two-KB fanout through in-process relay with budget=1 stops at KB 1."""
    configure_relay_env(monkeypatch, tmp_path / "env-left1", relay_mode=True)
    upstream_kbs: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        kb = str(decode_json_request(req)["kb_id"])
        upstream_kbs.append(kb)
        return css_ok_response(kb)

    async with (
        open_controlled_runtime(_handler, with_asgi_relay=True) as (
            _rt,
            router,
        ),
        make_egress_harness(
            tmp_path,
            name="left-one-relay",
            turn_cap=1,
            scenario_cap=1,
            trusted_relay_transports=(router,),
        ) as harness,
    ):
        with pytest.raises(ExperimentError) as exc:
            await current_relay_client().post_json(
                "css/search",
                {"query": "rice yield", "kb_id": ["kb-1", "kb-2"]},
                pool=OutboundPoolName.CSS_SEARCH,
                options=RelayRequestOptions(message="css relay failed"),
            )
        summary = budget_summary(harness.workspace, harness.cell_id)
        assert exc.value.code == "scenario_budget_exhausted"
        assert upstream_kbs == ["kb-1"]
        assert len(harness.witness.dispatches) == 1
        assert len(harness.controller.gateway_observations) == 1
        assert harness.controller.gateway_observations[0]["charged"] is False
        assert harness.controller.leaf_records[0]["parent_call_id"] == (
            harness.controller.gateway_observations[0]["call_id"]
        )
        return EgressCaseResult(
            final_sends=len(upstream_kbs),
            charged=int(summary["scenario_actual"]),
            gateway_observed=len(harness.controller.gateway_observations),
            error_code=exc.value.code,
        )


async def run_same_payload_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> EgressCaseResult:
    """Two independent sends with identical payload charge 2 distinct IDs."""
    configure_relay_env(monkeypatch, tmp_path / "env-same", relay_mode=False)
    wire_count = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal wire_count
        wire_count += 1
        return css_ok_response(str(decode_json_request(req)["kb_id"]))

    async with (
        open_controlled_runtime(_handler, with_asgi_relay=False),
        make_egress_harness(
            tmp_path, name="same-payload", turn_cap=4, scenario_cap=4
        ) as harness,
    ):
        req = CssSearchRequest(query="identical query", kb_id="kb-same")
        for _ in range(2):
            await direct_css_search(
                req,
                css_url="https://css.upstream.test",
                username="css-user",
                password="css-secret",
                retry=DEFAULT_RETRY,
            )
        summary = budget_summary(harness.workspace, harness.cell_id)
        assert len(set(harness.witness.dispatches)) == 2
        return EgressCaseResult(
            final_sends=wire_count,
            charged=int(summary["scenario_actual"]),
        )


async def run_mirrored_proxy_single_leaf(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> EgressCaseResult:
    """Proxy entry + leaf double observation charges only the single leaf."""
    configure_relay_env(monkeypatch, tmp_path / "env-mirror", relay_mode=True)
    wire_count = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal wire_count
        wire_count += 1
        return css_ok_response(str(decode_json_request(req)["kb_id"]))

    async with (
        open_controlled_runtime(_handler, with_asgi_relay=True) as (
            _rt,
            router,
        ),
        make_egress_harness(
            tmp_path,
            name="mirrored-relay",
            turn_cap=3,
            scenario_cap=3,
            trusted_relay_transports=(router,),
        ) as harness,
    ):
        payload = await current_relay_client().post_json(
            "css/search",
            {"query": "mirror check", "kb_id": "kb-only"},
            pool=OutboundPoolName.CSS_SEARCH,
            options=RelayRequestOptions(message="css relay failed"),
        )
        assert payload["total_num"] == 1
        summary = budget_summary(harness.workspace, harness.cell_id)
        assert len(harness.controller.gateway_observations) == 1
        assert len(harness.controller.leaf_records) == 1
        assert len(harness.witness.dispatches) == 1
        return EgressCaseResult(
            final_sends=wire_count,
            charged=int(summary["scenario_actual"]),
            gateway_observed=len(harness.controller.gateway_observations),
        )


async def run_unsupported_remote_relay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> EgressCaseResult:
    """Untrusted remote relay (even with forged headers) fails closed at 0."""
    configure_relay_env(monkeypatch, tmp_path / "env-unsup", relay_mode=True)
    wire_count = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal wire_count
        wire_count += 1
        return css_ok_response("should-never-run")

    async with (
        open_controlled_runtime(_handler, with_asgi_relay=False),
        make_egress_harness(
            tmp_path,
            name="unsupported-remote",
            turn_cap=3,
            scenario_cap=3,
            allow_in_process_relay=False,
        ) as harness,
    ):
        with pytest.raises(ExperimentError) as exc:
            await current_relay_client().post_json(
                "css/search",
                {"query": "forged header", "kb_id": "kb-1"},
                pool=OutboundPoolName.CSS_SEARCH,
                options=RelayRequestOptions(
                    message="css relay failed",
                    extra_headers={
                        "X-C5-Permit": "forged-permit",
                        "X-C5-Trusted-Relay": "1",
                    },
                ),
            )
        summary = budget_summary(harness.workspace, harness.cell_id)
        assert exc.value.code == "untrusted_relay_path"
        assert not harness.witness.dispatches
        return EgressCaseResult(
            final_sends=wire_count,
            charged=int(summary["scenario_actual"]),
            error_code=exc.value.code,
        )


async def run_rerank_mode_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str
) -> None:
    """Verify rerank HTTP 400 bisection and low-budget halt in one mode."""
    configure_relay_env(
        monkeypatch,
        tmp_path / f"env-rerank-{mode}",
        relay_mode=(mode == "relay"),
    )
    seen_sizes: list[int] = []

    def _rerank_handler(req: httpx.Request) -> httpx.Response:
        docs = decode_json_request(req)["text_2"]
        seen_sizes.append(len(docs))
        if len(docs) > 1:
            return httpx.Response(
                400,
                text=(
                    "maximum context length is 512 tokens, "
                    "requested 900 tokens"
                ),
                request=req,
            )
        return rerank_scores_response(len(docs))

    async def _score(query: str, docs: list[str]) -> Any:
        if mode == "direct":
            return await direct_css_rerank_batch(
                query,
                docs,
                rerank_url="https://rerank.upstream.test",
                model="rerank-model-v1",
                retry=DEFAULT_RETRY,
            )
        return await current_relay_client().post_json(
            "css/rerank",
            {"model": "rerank-model-v1", "text_1": query, "text_2": docs},
            pool=OutboundPoolName.CSS_RERANK,
            options=RelayRequestOptions(message="css rerank relay failed"),
        )

    async with open_controlled_runtime(
        _rerank_handler, with_asgi_relay=(mode == "relay")
    ) as (_rt, router):
        trusted = (router,) if mode == "relay" else ()
        async with make_egress_harness(
            tmp_path,
            name=f"rerank-full-{mode}",
            turn_cap=3,
            scenario_cap=3,
            trusted_relay_transports=trusted,
        ) as harness:
            scores = await rerank_documents_with_bisection(
                "rice drought",
                ["doc-a", "doc-b"],
                batch_size=2,
                score_batch=_score,
            )
            assert len(scores) == 2 and seen_sizes == [2, 1, 1]
            summary = budget_summary(harness.workspace, harness.cell_id)
            assert int(summary["scenario_actual"]) == 3
            assert len(set(harness.witness.dispatches)) == 3
            assert all(
                rec["bound_model"] == "rerank-model-v1"
                for rec in harness.controller.leaf_records
            )

        seen_sizes.clear()
        async with make_egress_harness(
            tmp_path,
            name=f"rerank-low-{mode}",
            turn_cap=2,
            scenario_cap=2,
            trusted_relay_transports=trusted,
        ) as h_low:
            with pytest.raises(ExperimentError) as exc:
                await rerank_documents_with_bisection(
                    "rice drought",
                    ["doc-a", "doc-b"],
                    batch_size=2,
                    score_batch=_score,
                )
            assert exc.value.code == "scenario_budget_exhausted"
            assert seen_sizes == [2, 1]
            low_sum = budget_summary(h_low.workspace, h_low.cell_id)
            assert int(low_sum["scenario_actual"]) == 2


def _unexpected_http_handler(_req: httpx.Request) -> httpx.Response:
    return httpx.Response(500)


async def _run_bi_zero_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
    rows: list[dict[str, Any]],
    trusted: tuple[Any, ...],
) -> None:
    pool_zero = BarrierGaussPool(rows=rows)
    patch_fake_gauss(monkeypatch, pool_zero)
    two_genes = [(0, "Os01g0100100"), (1, "Os02g0100200")]
    async with make_egress_harness(
        tmp_path,
        name=f"bi-zero-{mode}",
        turn_cap=0,
        scenario_cap=0,
        trusted_relay_transports=trusted,
    ) as h0:
        with pytest.raises(ExperimentError) as exc0:
            await resolve_many(two_genes, retry=DEFAULT_RETRY, chunk_size=1)
        assert exc0.value.code == "scenario_budget_exhausted"
        assert pool_zero.fetch_count == 0 and pool_zero.acquire_count == 0
        assert h0.witness.close_boundary(make_cutoff())["zero_call_cells"] == (
            "cell-1",
        )


async def _run_bi_left_one_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
    rows: list[dict[str, Any]],
    trusted: tuple[Any, ...],
) -> None:
    pool_one = BarrierGaussPool(rows=rows)
    patch_fake_gauss(monkeypatch, pool_one)
    two_genes = [(0, "Os01g0100100"), (1, "Os02g0100200")]
    async with make_egress_harness(
        tmp_path,
        name=f"bi-one-{mode}",
        turn_cap=1,
        scenario_cap=1,
        trusted_relay_transports=trusted,
    ) as h1:
        with pytest.raises(ExperimentError) as exc1:
            await resolve_many(two_genes, retry=DEFAULT_RETRY, chunk_size=1)
        assert exc1.value.code == "scenario_budget_exhausted"
        assert pool_one.fetch_count == 1
        s1 = budget_summary(h1.workspace, h1.cell_id)
        assert int(s1["scenario_actual"]) == 1
        assert len(h1.witness.dispatches) == 1
        if mode == "relay":
            gw_obs = h1.controller.gateway_observations
            assert len(gw_obs) == 2
            assert all(item["charged"] is False for item in gw_obs)


async def _run_bi_same_payload_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
    rows: list[dict[str, Any]],
    trusted: tuple[Any, ...],
) -> None:
    pool_same = BarrierGaussPool(rows=rows)
    patch_fake_gauss(monkeypatch, pool_same)
    async with make_egress_harness(
        tmp_path,
        name=f"bi-same-{mode}",
        turn_cap=3,
        scenario_cap=3,
        trusted_relay_transports=trusted,
    ) as h2:
        sql = "SELECT gene_id FROM id_table WHERE species_code = 'osa'"
        await bi_query(sql, retry=DEFAULT_RETRY)
        await bi_query(sql, retry=DEFAULT_RETRY)
        assert pool_same.fetch_count == 2
        s2 = budget_summary(h2.workspace, h2.cell_id)
        assert int(s2["scenario_actual"]) == 2
        assert len(set(h2.witness.dispatches)) == 2


async def _run_bi_two_chunks_ok_case(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
    rows: list[dict[str, Any]],
    trusted: tuple[Any, ...],
) -> None:
    pool_ok = BarrierGaussPool(rows=rows)
    patch_fake_gauss(monkeypatch, pool_ok)
    two_genes = [(0, "Os01g0100100"), (1, "Os02g0100200")]
    async with make_egress_harness(
        tmp_path,
        name=f"bi-two-ok-{mode}",
        turn_cap=2,
        scenario_cap=2,
        trusted_relay_transports=trusted,
    ) as h_ok:
        batch = await resolve_many(
            two_genes, retry=DEFAULT_RETRY, chunk_size=1
        )
        assert batch.service_error is False
        assert batch.mapping_version == "rice-id-map-2026.01"
        assert len(batch.rows) == 2
        assert pool_ok.fetch_count == 2
        s_ok = budget_summary(h_ok.workspace, h_ok.cell_id)
        assert int(s_ok["scenario_actual"]) == 2
        assert len(h_ok.witness.dispatches) == 2
        if mode == "direct":
            parents = {
                r["parent_call_id"] for r in h_ok.controller.leaf_records
            }
            assert len(parents) == 1 and None not in parents
        else:
            gw_parents = {
                r["parent_call_id"]
                for r in h_ok.controller.gateway_observations
            }
            assert len(gw_parents) == 1 and None not in gw_parents


async def run_bi_mode_suite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    mode: str,
    rows: list[dict[str, Any]],
) -> None:
    """Verify BI zero, left-one, 2-chunk ok, and same-payload retry."""
    configure_relay_env(
        monkeypatch,
        tmp_path / f"env-bi-{mode}",
        relay_mode=(mode == "relay"),
    )
    async with open_controlled_runtime(
        _unexpected_http_handler, with_asgi_relay=(mode == "relay")
    ) as (_rt, router):
        trusted = (router,) if mode == "relay" else ()
        await _run_bi_zero_case(
            tmp_path, monkeypatch, mode=mode, rows=rows, trusted=trusted
        )
        await _run_bi_left_one_case(
            tmp_path, monkeypatch, mode=mode, rows=rows, trusted=trusted
        )
        await _run_bi_two_chunks_ok_case(
            tmp_path, monkeypatch, mode=mode, rows=rows, trusted=trusted
        )
        await _run_bi_same_payload_case(
            tmp_path, monkeypatch, mode=mode, rows=rows, trusted=trusted
        )


def _apply_wait_mutation(harness: EgressHarness, mutation: str) -> None:
    if mutation == "revoke":
        harness.registry.halt_dispatch(EXP_ID, "bot", generation=1)
        harness.registry.revoke_permits(EXP_ID, "bot", generation=1)
    elif mutation == "deadline":
        harness.clock.advance(PAST_DEADLINE_TS)
    elif mutation == "halt":
        harness.registry.halt_dispatch(EXP_ID, "bot", generation=1)


def _assert_unsent_released(harness: EgressHarness) -> None:
    snap = reconcile_in_flight(harness.workspace, cell_id=harness.cell_id)
    assert int(snap["reserved"]) == 0 and int(snap["consumed"]) == 0
    summary = budget_summary(harness.workspace, harness.cell_id)
    assert int(summary["scenario_actual"]) == 0
    assert int(summary["scenario_pending"]) == 0
    assert harness.witness.dispatches == ()
    assert harness.witness.close_boundary(make_cutoff())[
        "zero_call_cells"
    ] == ("cell-1",)


async def _wait_for_reserved_permit(
    harness: EgressHarness, rt: Any = None
) -> None:
    for _ in range(50):
        reserved_ok = (
            int(reconcile_in_flight(harness.workspace)["reserved"]) == 1
        )
        waiting_ok = (
            rt is None
            or rt.pools.snapshot(OutboundPoolName.CSS_SEARCH).waiting == 1
        )
        if reserved_ok and waiting_ok:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("permit was not reserved while waiting on pool")


async def run_http_wait_case(
    tmp_path: Path, *, kind: str, mutation: str
) -> None:
    """Block buffered or streaming HTTP on pool lease, mutate, release."""
    blocker = BarrierPair(entered=asyncio.Event(), release=asyncio.Event())
    target_sends = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal target_sends
        if req.url.path == "/blocker":
            return httpx.Response(
                200,
                stream=BlockedStreamBody(
                    (b"hold",),
                    entered=blocker.entered,
                    release=blocker.release,
                ),
            )
        target_sends += 1
        return httpx.Response(200, json={"ok": True})

    async with open_controlled_runtime(
        _handler, with_asgi_relay=False, pool_overrides={"css_search": 1}
    ) as (rt, _router):

        async def _hold_slot() -> None:
            async with rt.http.stream(
                OutboundPoolName.CSS_SEARCH,
                "GET",
                "https://upstream.test/blocker",
                profile=OutboundHttpProfile.DIRECT_UPSTREAM,
            ) as resp:
                async for _chunk in resp.aiter_bytes():
                    pass

        async def _target_call(ready: asyncio.Event) -> None:
            ready.set()
            if kind == "buffered":
                client = rt.http.for_pool(
                    OutboundPoolName.CSS_SEARCH,
                    profile=OutboundHttpProfile.DIRECT_UPSTREAM,
                )
                await client.request(
                    "POST", "https://upstream.test/target", json={"q": 1}
                )
            else:
                async with rt.http.stream(
                    OutboundPoolName.CSS_SEARCH,
                    "POST",
                    "https://upstream.test/target",
                    profile=OutboundHttpProfile.DIRECT_UPSTREAM,
                    json={"q": 1},
                ) as resp:
                    await resp.aread()

        async with managed_async_task(
            _hold_slot(),
            release_events=(blocker.release,),
            timeout_seconds=10.0,
        ) as holder_task:
            await bounded_wait_for_event(
                blocker.entered, task=holder_task, timeout_seconds=10.0
            )
            ready = asyncio.Event()
            async with (
                make_egress_harness(
                    tmp_path,
                    name=f"wait-{kind}-{mutation}",
                    turn_cap=2,
                    scenario_cap=2,
                    deadline_ts=LATER_TS_1 if mutation == "deadline" else None,
                ) as harness,
                managed_async_task(
                    _target_call(ready),
                    release_events=(blocker.release,),
                    timeout_seconds=10.0,
                ) as target_task,
            ):
                await bounded_wait_for_event(
                    ready, task=target_task, timeout_seconds=10.0
                )
                await _wait_for_reserved_permit(harness, rt)
                assert (
                    rt.pools.snapshot(OutboundPoolName.CSS_SEARCH).waiting == 1
                )
                _apply_wait_mutation(harness, mutation)
                blocker.release.set()
                with pytest.raises(ExperimentError) as exc:
                    await bounded_await(target_task, timeout_seconds=10.0)
                assert exc.value.code in _WAIT_ERROR_CODES[mutation]
                assert target_sends == 0
                _assert_unsent_released(harness)
            await bounded_await(holder_task, timeout_seconds=10.0)


async def run_db_wait_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mutation: str
) -> None:
    """Block DB pool.acquire() at barrier, mutate authority, then release."""
    acq_entered = asyncio.Event()
    acq_release = asyncio.Event()
    pool = BarrierGaussPool(
        rows=[{"gene_id": "Os01g0100100"}],
        acquire_gate=BarrierPair(entered=acq_entered, release=acq_release),
    )
    patch_fake_gauss(monkeypatch, pool)
    async with (
        make_egress_harness(
            tmp_path,
            name=f"wait-db-{mutation}",
            turn_cap=2,
            scenario_cap=2,
            deadline_ts=LATER_TS_1 if mutation == "deadline" else None,
        ) as harness,
        managed_async_task(
            gauss_query("SELECT gene_id FROM id_table"),
            release_events=(acq_release,),
            timeout_seconds=10.0,
        ) as db_task,
    ):
        await bounded_wait_for_event(
            acq_entered, task=db_task, timeout_seconds=10.0
        )
        assert int(reconcile_in_flight(harness.workspace)["reserved"]) == 1
        _apply_wait_mutation(harness, mutation)
        acq_release.set()
        with pytest.raises(ExperimentError) as exc:
            await bounded_await(db_task, timeout_seconds=10.0)
        assert exc.value.code in _WAIT_ERROR_CODES[mutation]
        assert pool.fetch_count == 0
        _assert_unsent_released(harness)


def _assert_handover_rejected_then_allowed(
    harness: EgressHarness,
    *,
    expect_rejected: bool,
    new_proc: str,
) -> None:
    if expect_rejected:
        with pytest.raises(ExperimentError) as clear_exc:
            confirm_in_flight_cleared_for_workspace(
                harness.workspace,
                harness.registry,
                partition=(EXP_ID, "bot", 1),
                witness=harness.witness,
                controller=harness.controller,
            )
        assert clear_exc.value.code == "in_flight_unreconciled"
        with pytest.raises(ExperimentError) as xfer_exc:
            harness.registry.transfer_holder(
                EXP_ID, "bot", "holder-2", new_proc, expected_generation=1
            )
        assert xfer_exc.value.code == "in_flight_unreconciled"
        return
    confirm_in_flight_cleared_for_workspace(
        harness.workspace,
        harness.registry,
        partition=(EXP_ID, "bot", 1),
        witness=harness.witness,
        controller=harness.controller,
    )
    next_rec = harness.registry.transfer_holder(
        EXP_ID, "bot", "holder-2", new_proc, expected_generation=1
    )
    assert int(next_rec["generation"]) == 2


async def _assert_inflight_http_handover(
    tmp_path: Path, *, kind: str = "buffered"
) -> None:
    gate = BarrierPair(entered=asyncio.Event(), release=asyncio.Event())

    def _stream_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=BlockedStreamBody(
                (b'{"ok":true}',), entered=gate.entered, release=gate.release
            ),
        )

    async with (
        open_controlled_runtime(_stream_handler, with_asgi_relay=False) as (
            rt,
            _router,
        ),
        make_egress_harness(
            tmp_path,
            name=f"inflight-http-{kind}",
            turn_cap=2,
            scenario_cap=2,
        ) as harness,
    ):

        async def _call() -> int:
            if kind == "buffered":
                client = rt.http.for_pool(
                    OutboundPoolName.CSS_SEARCH,
                    profile=OutboundHttpProfile.DIRECT_UPSTREAM,
                )
                resp = await client.request("POST", "https://upstream.test/go")
                return resp.status_code
            async with rt.http.stream(
                OutboundPoolName.CSS_SEARCH,
                "POST",
                "https://upstream.test/go",
                profile=OutboundHttpProfile.DIRECT_UPSTREAM,
            ) as resp:
                await resp.aread()
                return resp.status_code

        async with managed_async_task(
            _call(),
            release_events=(gate.release,),
            timeout_seconds=10.0,
        ) as task:
            await bounded_wait_for_event(
                gate.entered, task=task, timeout_seconds=10.0
            )
            assert int(reconcile_in_flight(harness.workspace)["consumed"]) == 1
            assert harness.controller.active_in_flight_count() == 1
            harness.registry.halt_dispatch(EXP_ID, "bot", generation=1)
            harness.registry.revoke_permits(EXP_ID, "bot", generation=1)
            proc_b = mint_process_identity(f"host-{kind}")
            _assert_handover_rejected_then_allowed(
                harness, expect_rejected=True, new_proc=proc_b
            )
            gate.release.set()
            assert await bounded_await(task, timeout_seconds=10.0) == 200
            assert int(reconcile_in_flight(harness.workspace)["consumed"]) == 0
            assert harness.controller.active_in_flight_count() == 0
            summary = budget_summary(harness.workspace, harness.cell_id)
            assert int(summary["scenario_actual"]) == 1
            _assert_handover_rejected_then_allowed(
                harness, expect_rejected=False, new_proc=proc_b
            )


async def _assert_inflight_db_handover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    gate = BarrierPair(entered=asyncio.Event(), release=asyncio.Event())
    pool = BarrierGaussPool(
        rows=[{"gene_id": "Os01g0100100"}],
        fetch_gate=gate,
    )
    patch_fake_gauss(monkeypatch, pool)
    async with (
        make_egress_harness(
            tmp_path, name="inflight-db", turn_cap=2, scenario_cap=2
        ) as h_db,
        managed_async_task(
            gauss_query("SELECT gene_id FROM id_table"),
            release_events=(gate.release,),
            timeout_seconds=10.0,
        ) as db_task,
    ):
        await bounded_wait_for_event(
            gate.entered, task=db_task, timeout_seconds=10.0
        )
        assert int(reconcile_in_flight(h_db.workspace)["consumed"]) == 1
        h_db.registry.halt_dispatch(EXP_ID, "bot", generation=1)
        h_db.registry.revoke_permits(EXP_ID, "bot", generation=1)
        proc_c = mint_process_identity("host-c")
        _assert_handover_rejected_then_allowed(
            h_db, expect_rejected=True, new_proc=proc_c
        )
        gate.release.set()
        await bounded_await(db_task, timeout_seconds=10.0)
        assert pool.fetch_count == 1
        _assert_handover_rejected_then_allowed(
            h_db, expect_rejected=False, new_proc=proc_c
        )


async def assert_in_flight_blocks_handover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Once admitted & in-flight, handover/takeover fails until settled."""
    await _assert_inflight_http_handover(tmp_path, kind="buffered")
    await _assert_inflight_http_handover(tmp_path, kind="stream")
    await _assert_inflight_db_handover(tmp_path, monkeypatch)
