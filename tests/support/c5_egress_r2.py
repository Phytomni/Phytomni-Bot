# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Round-2 runners for post-send re-entry and GaussDB send_unknown."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import asyncpg
import httpx
import pytest
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.shared.gauss import gauss_query
from mcp_server_phytomni.agents.shared.rice_gene_ids import resolve_many
from mcp_server_phytomni.agents.shared.sql import bi_query
from mcp_server_phytomni.common.css import CssSearchRequest
from mcp_server_phytomni.common.css_transport import direct_css_search
from mcp_server_phytomni.experiments import (
    ExperimentError,
    confirm_in_flight_cleared_for_workspace,
    reconcile_in_flight,
)
from mcp_server_phytomni.experiments import _egress_ops as egress_ops_mod
from mcp_server_phytomni.runtime.outbound import (
    OutboundHttpProfile,
    OutboundPoolName,
)
from tests.support.c5_budget import EXP_ID
from tests.support.c5_egress_cases import patch_fake_gauss
from tests.support.c5_egress_fakes import (
    NO_RETRY,
    BarrierGaussPool,
    configure_relay_env,
    css_ok_response,
    make_egress_harness,
    ok_json_handler,
    open_controlled_runtime,
)

__all__ = [
    "run_r2_b1_no_reentrant_post_send_settlement",
    "run_r2_m1_gauss_send_unknown_and_postgres_error",
]


class _TransientSecondOutcomeWitness:
    """Witness wrapper whose second ``record_send_outcome`` fails once."""

    def __init__(self, inner: Any, err: Exception) -> None:
        self._inner = inner
        self._err = err
        self._outcome_calls = 0
        self._failed_once = False

    @property
    def dispatch_records(self) -> Any:
        """Expose underlying dispatch records for handover checks."""
        return self._inner.dispatch_records

    def verify_stream_registered(self, key: Any) -> Any:
        """Delegate stream registration verification."""
        return self._inner.verify_stream_registered(key)

    def record_send_intent(self, row: Any) -> Any:
        """Delegate pre-send intent recording."""
        return self._inner.record_send_intent(row)

    def mark_observer_fault(self, cell_id: str) -> Any:
        """Delegate observer fault marking."""
        return self._inner.mark_observer_fault(cell_id)

    def record_send_outcome(self, row: Any) -> Any:
        """Fail once on the second outcome write, then delegate."""
        self._outcome_calls += 1
        if self._outcome_calls == 2 and not self._failed_once:
            self._failed_once = True
            raise self._err
        return self._inner.record_send_outcome(row)


async def _run_r2_transient_witness_case(tmp_path: Path, canary: str) -> None:
    async with (
        make_egress_harness(
            tmp_path,
            name="r2-b1-transient-2nd",
            turn_cap=2,
            scenario_cap=2,
            witness_wrapper=lambda w: _TransientSecondOutcomeWitness(
                w, OSError(f"transient {canary}")
            ),
        ) as h_tr,
        open_controlled_runtime(ok_json_handler, with_asgi_relay=False) as (
            rt,
            _router,
        ),
    ):
        client = rt.http.for_pool(
            OutboundPoolName.CSS_SEARCH,
            profile=OutboundHttpProfile.DIRECT_UPSTREAM,
        )
        with pytest.raises(ExperimentError) as exc_tr:
            await client.request("POST", "https://upstream.test/tr")
        assert exc_tr.value.code == "witness_record_failed"
        assert canary not in str(exc_tr.value)
        assert h_tr.controller.active_in_flight_count() == 1
        assert h_tr.registry.query_state(EXP_ID, "bot")["halt_version"] == 1
        rec_tr = h_tr.witness.dispatch_records[-1]
        assert rec_tr["outcome"] == "succeeded"
        assert rec_tr["error_code"] is None
        with pytest.raises(ExperimentError) as h_exc:
            confirm_in_flight_cleared_for_workspace(
                h_tr.workspace,
                h_tr.registry,
                partition=(EXP_ID, "bot", 1),
                witness=h_tr.witness,
                controller=h_tr.controller,
            )
        assert h_exc.value.code == "in_flight_unreconciled"


async def _run_r2_gauss_and_http_settle_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, canary: str
) -> None:
    def _boom_settle(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError(f"sqlite {canary}")

    pool = BarrierGaussPool(rows=[{"gene_id": "Os01g0100100"}])
    patch_fake_gauss(monkeypatch, pool)
    async with make_egress_harness(
        tmp_path, name="r2-b1-gauss-settle", turn_cap=2, scenario_cap=2
    ) as h_g:
        with monkeypatch.context() as mp:
            mp.setattr(egress_ops_mod, "budget_settle", _boom_settle)
            with pytest.raises(ExperimentError) as g_exc:
                await gauss_query("SELECT gene_id FROM id_table")
        assert g_exc.value.code == "budget_settle_failed"
        assert canary not in str(g_exc.value)
        assert h_g.controller.active_in_flight_count() == 1
        assert h_g.registry.query_state(EXP_ID, "bot")["halt_version"] == 1
        rec_g = h_g.witness.dispatch_records[-1]
        assert rec_g["dispatch_confirmation"] == "confirmed_sent"
        assert rec_g["outcome"] == "succeeded"
        assert rec_g["error_code"] is None

    configure_relay_env(
        monkeypatch, tmp_path / "env-r2-b1-http", relay_mode=False
    )
    async with (
        open_controlled_runtime(
            lambda _r: css_ok_response("kb-b1"), with_asgi_relay=False
        ),
        make_egress_harness(
            tmp_path, name="r2-b1-http-settle", turn_cap=2, scenario_cap=2
        ) as h_h,
    ):
        with monkeypatch.context() as mp:
            mp.setattr(egress_ops_mod, "budget_settle", _boom_settle)
            with pytest.raises(ExperimentError) as h_http_exc:
                await direct_css_search(
                    CssSearchRequest(query="settle", kb_id="kb-b1"),
                    css_url="https://css.upstream.test",
                    username="css-user",
                    password="css-secret",
                    retry=NO_RETRY,
                )
        assert h_http_exc.value.code == "budget_settle_failed"
        assert canary not in str(h_http_exc.value)
        assert h_h.controller.active_in_flight_count() == 1
        assert h_h.registry.query_state(EXP_ID, "bot")["halt_version"] == 1
        rec_h = h_h.witness.dispatch_records[-1]
        assert rec_h["dispatch_confirmation"] == "confirmed_sent"
        assert rec_h["outcome"] == "succeeded"
        assert rec_h["error_code"] is None


async def run_r2_b1_no_reentrant_post_send_settlement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-B1: post-send settle/witness faults never re-enter finish_leaf."""
    canary = "R2_B1_NO_REENTRY_CANARY"
    await _run_r2_transient_witness_case(tmp_path, canary)
    await _run_r2_gauss_and_http_settle_cases(tmp_path, monkeypatch, canary)


async def _assert_gauss_unknown_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, mode: str
) -> None:
    configure_relay_env(
        monkeypatch,
        tmp_path / f"env-r2-m1-{mode}",
        relay_mode=(mode == "relay"),
    )
    async with open_controlled_runtime(
        lambda _r: httpx.Response(500), with_asgi_relay=(mode == "relay")
    ) as (_rt, router):
        trusted = (router,) if mode == "relay" else ()

        for sub_name, coro_factory in (
            (
                "bi",
                lambda: bi_query(
                    "SELECT gene_id FROM id_table", retry=NO_RETRY
                ),
            ),
            (
                "resolve",
                lambda: resolve_many(
                    [(0, "Os01g0100100")], retry=NO_RETRY, chunk_size=1
                ),
            ),
        ):
            patch_fake_gauss(
                monkeypatch,
                BarrierGaussPool(fetch_error=TimeoutError("db fetch timeout")),
            )
            async with make_egress_harness(
                tmp_path,
                name=f"r2-m1-{mode}-{sub_name}",
                turn_cap=2,
                scenario_cap=2,
                trusted_relay_transports=trusted,
            ) as h_u:
                with pytest.raises(ExperimentError) as u_exc:
                    await coro_factory()
                assert u_exc.value.code == "dispatch_unknown_halted"
                assert (
                    int(reconcile_in_flight(h_u.workspace)["pending_unknown"])
                    == 1
                )
                if mode == "relay":
                    assert h_u.controller.gateway_observations[0][
                        "status"
                    ] == ("failed")

        pg_err = asyncpg.PostgresError("syntax or table error")
        patch_fake_gauss(monkeypatch, BarrierGaussPool(fetch_error=pg_err))
        async with make_egress_harness(
            tmp_path,
            name=f"r2-m1-{mode}-pg",
            turn_cap=2,
            scenario_cap=2,
            trusted_relay_transports=trusted,
        ) as h_pg:
            if mode == "direct":
                with pytest.raises(McpError):
                    await gauss_query("SELECT gene_id FROM id_table")
            else:
                res = await bi_query(
                    "SELECT gene_id FROM id_table", retry=NO_RETRY
                )
                assert res == {"message": "sql error", "data": []}
            assert (
                int(reconcile_in_flight(h_pg.workspace)["pending_unknown"])
                == 0
            )
            assert h_pg.witness.dispatch_records[-1]["outcome"] == "failed"
            assert (
                h_pg.witness.dispatch_records[-1]["error_code"]
                == "postgres_error"
            )


async def run_r2_m1_gauss_send_unknown_and_postgres_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R2-M1: GaussDB timeout halts via send_unknown; PostgresError intact."""
    await _assert_gauss_unknown_mode(tmp_path, monkeypatch, mode="direct")
    await _assert_gauss_unknown_mode(tmp_path, monkeypatch, mode="relay")
