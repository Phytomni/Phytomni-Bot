# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 DataAgent product chain, service version, and direct-path tests."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.data.agent import (
    DataAgent,
    DataAgentState,
    rewrite_nl2sql,
)
from mcp_server_phytomni.agents.data.nl2sql import (
    Nl2SqlRequest,
    execute_nl2sql_request,
)
from mcp_server_phytomni.agents.shared.profiles import current_controlled_hook
from mcp_server_phytomni.config.defaults import DataConfig
from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    budget_summary,
    cell_scope,
    data_service_fact,
    run_controlled_data_agent,
)
from mcp_server_phytomni.mcp.handlers import handle_data_agent
from mcp_server_phytomni.mcp.schemas import DataAgent as DataAgentSchema
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from tests.support.c5_data_fakes import (
    DEFAULT_DATA_SNAPSHOT_VERSION,
    DEFAULT_SERVICE_VERSION,
    DataArmSpec,
    DataPathSummary,
    DataServiceScript,
    DataTransportRecorder,
    assert_no_sensitive_leak,
    build_data_context,
    configure_data_env,
    default_data_question,
    isolated_data_caches,
    negative_data_service_fact_cases,
    open_data_runtime,
    patch_instant_rotation_backoff,
    project_data_fact,
)
from tests.support.c5_egress_fakes import make_egress_harness

pytestmark = pytest.mark.agent


def _sha256_text(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class _ScenarioRunOpts:
    """Options for running one offline synthetic DataAgent scenario."""

    tag: str
    spec: DataArmSpec
    script: DataServiceScript
    relay_mode: bool = False
    direct_original: bool = False
    max_retries: int = 1
    egress_cap: int | None = None


@dataclass(frozen=True, slots=True)
class _ScenarioRunResult:
    """Observed outputs captured from one synthetic DataAgent scenario."""

    summary: DataPathSummary
    snap: Row
    recorder: DataTransportRecorder
    llm_calls: list[dict[str, Any]]
    egress: tuple[Row, tuple[Row, ...]] | None


@pytest.fixture(autouse=True)
def _isolated_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Isolate caches, agent registry, and rotation backoff per test."""
    clear_agent_registry()
    patch_instant_rotation_backoff(monkeypatch)
    with isolated_data_caches(tmp_path, monkeypatch, "c5_data"):
        yield
    clear_agent_registry()


async def _invoke_data_entry(question: str, *, direct_original: bool) -> None:
    if direct_original:
        await run_controlled_data_agent(question, is_rewrite=False)
        return
    await handle_data_agent(DataAgentSchema(user_query=question))


async def _run_data_scenario(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    opts: _ScenarioRunOpts,
) -> _ScenarioRunResult:
    """Run one offline DataAgent scenario and return projected evidence."""
    configure_data_env(
        monkeypatch,
        tmp_path / opts.tag,
        relay_mode=opts.relay_mode,
        max_retries=opts.max_retries,
    )
    ctx, cell = build_data_context(opts.spec)
    observer = CellObserver()
    question = default_data_question()
    egress_snap: tuple[Row, tuple[Row, ...]] | None = None
    async with open_data_runtime(opts.script, with_relay=opts.relay_mode) as (
        recorder,
        llm_calls,
        router,
    ):
        if opts.egress_cap is not None:
            trusted = (router,) if router is not None else ()
            async with make_egress_harness(
                tmp_path / f"eg-{opts.tag}",
                name=opts.tag,
                turn_cap=opts.egress_cap,
                scenario_cap=opts.egress_cap,
                trusted_relay_transports=trusted,
            ) as harness:
                with cell_scope(ctx, cell=cell, observer=observer):
                    await _invoke_data_entry(
                        question, direct_original=opts.direct_original
                    )
                egress_snap = (
                    budget_summary(harness.workspace, harness.cell_id),
                    harness.controller.leaf_records,
                )
        else:
            with cell_scope(ctx, cell=cell, observer=observer):
                await _invoke_data_entry(
                    question, direct_original=opts.direct_original
                )
    snap = observer.snapshot()
    summary = project_data_fact(observer)
    assert_no_sensitive_leak(thaw_row(snap))
    assert_no_sensitive_leak(thaw_row(summary.fact))
    return _ScenarioRunResult(
        summary=summary,
        snap=snap,
        recorder=recorder,
        llm_calls=llm_calls,
        egress=egress_snap,
    )


async def _assert_low_budget_rotation_halts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify rotation halts before attempt 2 when tool budget cap is 1."""
    configure_data_env(
        monkeypatch, tmp_path / "rot-cap1", relay_mode=True, max_retries=2
    )
    ctx_cap1, cell_cap1 = build_data_context(
        {
            "experiment_id": "exp:rot-cap1",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
            "max_attempts": 3,
        }
    )
    async with (
        open_data_runtime(
            DataServiceScript(outcomes=(504,)), with_relay=True
        ) as (rec_cap1, _, router_cap1),
        make_egress_harness(
            tmp_path / "eg-rot-cap1",
            name="rot-cap1",
            turn_cap=1,
            scenario_cap=1,
            trusted_relay_transports=(router_cap1,),
        ) as h_cap1,
    ):
        with (
            cell_scope(ctx_cap1, cell=cell_cap1),
            pytest.raises(ExperimentError) as exc_cap1,
        ):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
        assert exc_cap1.value.code == "scenario_budget_exhausted"
        assert len(rec_cap1.nl2sql_requests) == 1
        bsum = budget_summary(h_cap1.workspace, h_cap1.cell_id)
        assert int(bsum["scenario_actual"]) == 1


async def _run_rotation_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original_version: str,
) -> DataPathSummary:
    """Verify conversation rotation in direct, relay, and low-budget modes."""
    rotated_direct: DataPathSummary | None = None
    for relay_mode in (False, True):
        tag = "rot-relay" if relay_mode else "rot-direct"
        res = await _run_data_scenario(
            tmp_path,
            monkeypatch,
            _ScenarioRunOpts(
                tag=tag,
                spec={
                    "experiment_id": f"exp:{tag}",
                    "evidence_mode": "none",
                    "workflow_profile": "data-direct-v1",
                    "max_attempts": 3,
                },
                script=DataServiceScript(outcomes=(504,)),
                relay_mode=relay_mode,
                direct_original=True,
                max_retries=2,
                egress_cap=2,
            ),
        )
        assert len(res.recorder.nl2sql_requests) == 2
        assert (
            res.recorder.nl2sql_requests[0]["dialog_id"]
            != res.recorder.nl2sql_requests[1]["dialog_id"]
        )
        assert res.summary.attempts == 2
        assert res.summary.service_version == original_version
        assert res.summary.service_version_verified is True
        assert any(
            ev.get("event_type") == "nl2sql_conversation_rotated"
            for ev in res.snap["events"]
        )
        assert res.egress is not None
        bsum, leaf_records = res.egress
        assert int(bsum["scenario_actual"]) == 2
        nl2sql_leaves = [
            rec for rec in leaf_records if rec["call_category"] == "nl2sql"
        ]
        assert len(nl2sql_leaves) == 2
        if not relay_mode:
            rotated_direct = res.summary

    await _assert_low_budget_rotation_halts(tmp_path, monkeypatch)
    assert rotated_direct is not None
    return rotated_direct


async def _run_empty_failure_and_version_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    original_version: str,
) -> DataPathSummary:
    """Verify empty table, failure, truncation, missing version, model swap."""
    empty_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="empty-table",
            spec={
                "experiment_id": "exp:data-empty",
                "evidence_mode": "none",
                "workflow_profile": "data-direct-v1",
            },
            script=DataServiceScript(rows=[], truncated=False),
            direct_original=True,
        ),
    )
    empty = empty_res.summary
    assert empty.status == "succeeded"
    assert empty.empty_table is True
    assert empty.display_truncated is False
    assert empty.full_result_verified is True
    assert empty.fact["full_row_count"] == 0
    assert empty.fact["full_result_digest"] is not None

    configure_data_env(
        monkeypatch, tmp_path / "svc-fail", relay_mode=False, max_retries=0
    )
    ctx_f, cell_f = build_data_context(
        {
            "experiment_id": "exp:data-fail",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
        }
    )
    obs_fail = CellObserver()
    async with open_data_runtime(DataServiceScript(outcomes=(500,))):
        with (
            cell_scope(ctx_f, cell=cell_f, observer=obs_fail),
            pytest.raises(McpError),
        ):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    fail_summary = project_data_fact(obs_fail)
    assert fail_summary.status == "failed"
    assert fail_summary.empty_table is False
    assert fail_summary.full_result_verified is False
    assert fail_summary.fact["full_result_digest"] is None

    trunc_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="truncated",
            spec={
                "experiment_id": "exp:data-trunc",
                "evidence_mode": "none",
                "workflow_profile": "data-direct-v1",
            },
            script=DataServiceScript(truncated=True, total_rows=250),
            direct_original=True,
        ),
    )
    truncated = trunc_res.summary
    assert truncated.display_truncated is True
    assert truncated.empty_table is False
    assert truncated.fact["full_result_digest"] is None
    assert truncated.fact["display_result_digest"] is not None
    assert truncated.fact["final_answer_digest"] is not None
    assert "display_result_truncated" in (
        truncated.fact["missing_evidence_reasons"]
    )

    missing_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="missing-ver",
            spec={
                "experiment_id": "exp:data-missing-ver",
                "evidence_mode": "none",
                "workflow_profile": "data-direct-v1",
            },
            script=DataServiceScript(
                service_version=None, data_snapshot_version=None
            ),
            direct_original=True,
        ),
    )
    missing_ver = missing_res.summary
    assert missing_ver.service_version is None
    assert missing_ver.service_version_verified is False
    assert missing_ver.data_snapshot_version is None
    assert missing_ver.data_snapshot_verified is False
    assert "service_version_unverified" in (
        missing_ver.fact["missing_evidence_reasons"]
    )
    assert "data_snapshot_unverified" in (
        missing_ver.fact["missing_evidence_reasons"]
    )

    swap_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="swap-rewrite-model",
            spec={
                "experiment_id": "exp:data-swap",
                "evidence_mode": "matched_retrieval_autonomous",
                "bound_model": "model-rewrite-b",
            },
            script=DataServiceScript(service_version=original_version),
            direct_original=False,
        ),
    )
    assert len(swap_res.llm_calls) == 1
    assert swap_res.llm_calls[0]["model"] == "model-rewrite-b"
    assert len(swap_res.recorder.nl2sql_requests) == 1
    assert swap_res.summary.rewrite_model == "model-rewrite-b-srv"
    assert swap_res.summary.service_version == original_version
    assert swap_res.summary.service_version_verified is True
    return truncated


async def test_data_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover direct, rewrite, rotation, empty, trunc, missing-ver, swap."""
    original_version = DEFAULT_SERVICE_VERSION
    rw_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="rewrite-baseline",
            spec={
                "experiment_id": "exp:data-rewrite",
                "evidence_mode": "matched_retrieval_autonomous",
                "execution_mode": "product_baseline",
            },
            script=DataServiceScript(service_version=original_version),
            direct_original=False,
        ),
    )
    rewritten = rw_res.summary
    assert len(rw_res.recorder.css_requests) == 1
    assert len(rw_res.llm_calls) == 1
    assert len(rw_res.recorder.nl2sql_requests) == 1
    assert any(
        st["stage_key"] == "retrieve_scenarios" for st in rw_res.snap["stages"]
    )
    assert any(
        st["stage_key"] == "rewrite_post" for st in rw_res.snap["stages"]
    )
    assert rewritten.fact["retrieve_context_digest"] is not None
    assert rewritten.fact["final_answer_digest"] is not None
    assert rewritten.data_snapshot_version == DEFAULT_DATA_SNAPSHOT_VERSION
    assert rewritten.data_snapshot_verified is True

    dir_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="direct-original",
            spec={
                "experiment_id": "exp:data-direct",
                "evidence_mode": "none",
                "workflow_profile": "data-direct-v1",
            },
            script=DataServiceScript(service_version=original_version),
            direct_original=True,
        ),
    )
    direct = dir_res.summary
    assert len(dir_res.recorder.css_requests) == 0
    assert len(dir_res.llm_calls) == 0
    assert len(dir_res.recorder.nl2sql_requests) == 1
    assert direct.fact["retrieve_context_digest"] is None

    rotated = await _run_rotation_checks(
        tmp_path, monkeypatch, original_version
    )
    truncated = await _run_empty_failure_and_version_checks(
        tmp_path, monkeypatch, original_version
    )

    assert rewritten.source == "rewrite" and direct.source == "original"
    assert (
        rotated.attempts == 2 and rotated.service_version == original_version
    )
    assert truncated.full_result_verified is False


async def _assert_direct_runner_guards(question: str) -> None:
    """Verify direct original-question runner fails closed outside scope."""
    with pytest.raises(ExperimentError) as exc_unscoped:
        await run_controlled_data_agent(question, is_rewrite=False)
    assert exc_unscoped.value.code == "controlled_scope_required"

    ctx_base, cell_base = build_data_context(
        {
            "experiment_id": "exp:baseline-no-direct",
            "execution_mode": "product_baseline",
        }
    )
    with (
        cell_scope(ctx_base, cell=cell_base),
        pytest.raises(ExperimentError) as exc_base,
    ):
        await run_controlled_data_agent(question, is_rewrite=False)
    assert exc_base.value.code == "product_baseline_direct_forbidden"

    ctx_ctrl, cell_ctrl = build_data_context(
        {
            "experiment_id": "exp:bad-input",
            "evidence_mode": "none",
        }
    )
    with (
        cell_scope(ctx_ctrl, cell=cell_ctrl),
        pytest.raises(ExperimentError) as exc_bad_locale,
    ):
        await run_controlled_data_agent(
            question, is_rewrite=False, locale=cast(Any, "fr-FR")
        )
    assert exc_bad_locale.value.code == "invalid_input"


async def test_data_actual_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compare real NL2SQL wire payloads without inferring from profile."""
    question = default_data_question()

    # Deliberately misleading workflow profile names: observed wire payloads
    # must determine source and actual_request_digest, never profile names.
    dir_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="actual-direct",
            spec={
                "experiment_id": "exp:actual-direct",
                "workflow_profile": "data-looks-like-rewrite-v1",
                "evidence_mode": "none",
            },
            script=DataServiceScript(),
            direct_original=True,
        ),
    )
    rw_res = await _run_data_scenario(
        tmp_path,
        monkeypatch,
        _ScenarioRunOpts(
            tag="actual-rewrite",
            spec={
                "experiment_id": "exp:actual-rewrite",
                "workflow_profile": "data-looks-like-direct-v1",
                "evidence_mode": "matched_retrieval_autonomous",
                "bound_model": "model-rewrite-a",
            },
            script=DataServiceScript(),
            direct_original=False,
        ),
    )

    direct_wire = dir_res.recorder.nl2sql_requests[0]
    rewrite_wire = rw_res.recorder.nl2sql_requests[0]
    assert direct_wire["message_content"] == question
    assert rewrite_wire["message_content"] != question
    assert rewrite_wire["message_content"].startswith("REWRITTEN_FOR_SQL:")

    for key in ("subject_id", "need_insight", "simplify_response"):
        assert direct_wire[key] == rewrite_wire[key]
    assert dir_res.recorder.nl2sql_meta[0][0] == (
        rw_res.recorder.nl2sql_meta[0][0]
    )
    assert (
        dir_res.recorder.nl2sql_meta[0][1]["x-workspace-id"]
        == rw_res.recorder.nl2sql_meta[0][1]["x-workspace-id"]
    )

    assert dir_res.summary.source == "original"
    assert rw_res.summary.source == "rewrite"
    assert dir_res.summary.fact["original_question_digest"] == _sha256_text(
        question
    )
    assert dir_res.summary.fact["actual_request_digest"] == _sha256_text(
        direct_wire["message_content"]
    )
    assert rw_res.summary.fact["original_question_digest"] == _sha256_text(
        question
    )
    assert rw_res.summary.fact["actual_request_digest"] == _sha256_text(
        rewrite_wire["message_content"]
    )
    assert (
        rw_res.summary.fact["actual_request_digest"]
        != rw_res.summary.fact["original_question_digest"]
    )
    await _assert_direct_runner_guards(question)


def _nl2sql_cache_key_digest(req: Nl2SqlRequest) -> str:
    """Compute the exact ``_execute_nl2sql_cached`` key digest for ``req``."""
    real_nl2sql = importlib.import_module(
        "mcp_server_phytomni.agents.data.nl2sql"
    )
    cached_fn = getattr(real_nl2sql, "_execute_nl2sql_cached")
    kb = cached_fn.cache_info.__self__.key_builder
    key_cls = getattr(real_nl2sql, "_Nl2SqlCacheKey")
    payload = req.payload_data
    ckey = key_cls(
        message_content=payload["message_content"],
        subject_id=payload["subject_id"],
        workspace_id=req.workspace_id,
        database_url=req.database_url,
        need_insight=payload["need_insight"],
        simplify_response=payload["simplify_response"],
    )
    return str(kb.build_key((), {"cache_key": ckey, "request": req}))


async def test_non_experiment_data_invariance_and_cache_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ordinary Data calls preserve kwargs, cache keys, and return values."""
    configure_data_env(
        monkeypatch, tmp_path / "biz", relay_mode=False, max_retries=0
    )
    assert current_controlled_hook() is None
    req = Nl2SqlRequest.from_kwargs(
        "ordinary count query",
        {
            "database_url": (
                "https://nl2sql-secret-host.upstream.test/v1/query"
            ),
            "workspace_id": "ws-data-01",
            "subject_id": "subj-data-01",
            "need_insight": False,
            "simplify_response": True,
        },
    )
    digest_before = _nl2sql_cache_key_digest(req)

    async with open_data_runtime(DataServiceScript()) as (
        recorder,
        llm_calls,
        _,
    ):
        first = await handle_data_agent(
            DataAgentSchema(user_query="ordinary rice query")
        )
        second = await handle_data_agent(
            DataAgentSchema(user_query="ordinary rice query")
        )
        direct_1 = await execute_nl2sql_request(req)
        direct_2 = await execute_nl2sql_request(req)
        wrapper_res = await rewrite_nl2sql(
            "ordinary wrapper query",
            is_rewrite=False,
            database_url=req.database_url,
            workspace_id=req.workspace_id,
            subject_id=req.payload_data["subject_id"],
            max_retries=0,
        )

    assert current_controlled_hook() is None
    assert first == second
    assert direct_1 == direct_2
    assert isinstance(wrapper_res, dict)
    assert len(recorder.nl2sql_requests) == 3
    assert len(llm_calls) == 1
    assert _nl2sql_cache_key_digest(req) == digest_before


def test_data_service_fact_closed_schema_and_negatives() -> None:
    """Verify closed schema, leakage rejection, and contradiction checks."""
    digests = (
        _sha256_text("q1"),
        _sha256_text("q1-rewritten"),
        _sha256_text("full-table"),
        _sha256_text("disp-table"),
        _sha256_text("final-answer"),
    )
    q_dig, rw_dig, full_dig, disp_dig, ans_dig = digests
    ok = data_service_fact(
        freeze_row(
            {
                "source": "rewrite",
                "is_rewrite": True,
                "service_code": "nl2sql-primary",
                "request_code": "req-01",
                "transport_mode": "direct",
                "original_question_digest": q_dig,
                "actual_request_digest": rw_dig,
                "rewrite_model": "model-rewrite-a",
            }
        ),
        freeze_row(
            {
                "status": "succeeded",
                "attempts": 1,
                "service_version": DEFAULT_SERVICE_VERSION,
                "service_version_verified": True,
                "data_snapshot_version": DEFAULT_DATA_SNAPSHOT_VERSION,
                "data_snapshot_verified": True,
                "empty_table": False,
                "full_row_count": 2,
                "display_row_count": 2,
                "column_count": 2,
                "display_truncated": False,
                "full_result_verified": True,
                "full_result_digest": full_dig,
                "display_result_digest": disp_dig,
                "final_answer_digest": ans_dig,
            }
        ),
    )
    assert ok["source"] == "rewrite"
    assert ok["attributable"] is True
    assert ok["full_result_verified"] is True

    for bad_req, bad_resp, expected_code in negative_data_service_fact_cases(
        digests
    ):
        with pytest.raises(ExperimentError) as exc:
            data_service_fact(cast(Row, bad_req), cast(Row, bad_resp))
        assert exc.value.code == expected_code

    cached_fact = data_service_fact(
        freeze_row(
            {
                "is_rewrite": False,
                "original_question_digest": q_dig,
                "actual_request_digest": q_dig,
                "cache_hit": True,
            }
        ),
        freeze_row(
            {
                "status": "succeeded",
                "attempts": 0,
                "service_version": DEFAULT_SERVICE_VERSION,
                "service_version_verified": True,
                "data_snapshot_version": DEFAULT_DATA_SNAPSHOT_VERSION,
                "data_snapshot_verified": True,
                "full_result_verified": False,
                "full_result_digest": None,
                "display_result_digest": disp_dig,
            }
        ),
    )
    assert cached_fact["source"] == "original"
    assert cached_fact["attempts"] == 0
    assert cached_fact["cache_hit"] is True
    assert cached_fact["full_result_verified"] is False
    assert "full_result_unverified" in cached_fact["missing_evidence_reasons"]


async def _assert_rewrite_fail_and_cancel_edges(ctx: Any, cell: Row) -> None:
    """Verify rewrite failure, search cancellation, and runner rewrite."""
    obs_err = CellObserver()
    agent = DataAgent(data_config=DataConfig())
    with cell_scope(ctx, cell=cell, observer=obs_err):
        with pytest.raises(McpError):
            await agent.rewrite_post_node(
                cast(
                    DataAgentState,
                    {"user_query": "q-fail", "chat_response": {}},
                )
            )
        async with open_data_runtime(
            DataServiceScript(outcomes=(asyncio.CancelledError(),))
        ):
            with pytest.raises(asyncio.CancelledError):
                await agent.search_node(
                    cast(
                        DataAgentState,
                        {
                            "user_query": "cancelled query",
                            "is_rewrite": False,
                            "dialog_id": None,
                        },
                    )
                )
    err_snap = obs_err.snapshot()
    assert any(
        st.get("stage_key") == "rewrite_post"
        and st.get("stage_status") == "failed"
        for st in err_snap["stages"]
    )
    assert any(
        st.get("stage_key") == "nl2sql"
        and st.get("stage_status") == "cancelled"
        for st in err_snap["stages"]
    )
    assert any(
        att.get("call_category") == "nl2sql"
        and att.get("outcome") == "cancelled"
        for att in err_snap["attempts"]
    )


async def test_data_cache_hit_metadata_and_failure_edges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cover controlled cache hit, nested metadata, rewrite fail, cancel."""
    configure_data_env(
        monkeypatch, tmp_path / "edges", relay_mode=False, max_retries=0
    )
    ctx_c, cell_c = build_data_context(
        {
            "experiment_id": "exp:data-cache-hit",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
            "bypass_cache": False,
        }
    )
    obs_c = CellObserver()
    nested_payload: dict[str, Any] = {
        "headers": ["gene_code"],
        "rows": [["GENE_001"]],
        "result_complete": False,
        "answer": "1 row preview only",
        "metadata": {
            "service_version": DEFAULT_SERVICE_VERSION,
            "data_snapshot_version": DEFAULT_DATA_SNAPSHOT_VERSION,
            "total_rows": 50,
            "truncated": True,
        },
        "rice_gene_id_mapping": {"mapping_version": "rice-map-v1"},
    }
    async with open_data_runtime(
        DataServiceScript(outcomes=(nested_payload,))
    ) as (recorder, _, _):
        with cell_scope(ctx_c, cell=cell_c, observer=obs_c):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    assert len(recorder.nl2sql_requests) == 1
    snap_c = obs_c.snapshot()
    stages = [st for st in snap_c["stages"] if st.get("stage_key") == "nl2sql"]
    assert len(stages) == 2
    first_fact = data_service_fact(
        stages[0]["request_fact"], stages[0]["response_fact"]
    )
    second_fact = data_service_fact(
        stages[1]["request_fact"], stages[1]["response_fact"]
    )
    assert first_fact["attempts"] == 1
    assert first_fact["service_version"] == DEFAULT_SERVICE_VERSION
    assert first_fact["data_snapshot_version"] == DEFAULT_DATA_SNAPSHOT_VERSION
    assert first_fact["display_truncated"] is True
    assert first_fact["full_result_verified"] is False
    assert second_fact["cache_hit"] is True
    assert second_fact["attempts"] == 0
    assert any(
        ev.get("event_type") == "nl2sql_cache_hit" for ev in snap_c["events"]
    )

    await _assert_rewrite_fail_and_cancel_edges(ctx_c, cell_c)
    await _assert_runner_explicit_rewrite()


async def _assert_runner_explicit_rewrite() -> None:
    """Verify controlled runner also supports explicit ``is_rewrite=True``."""
    ctx_rw, cell_rw = build_data_context(
        {
            "experiment_id": "exp:data-runner-rw",
            "evidence_mode": "matched_retrieval_autonomous",
            "bound_model": "model-rewrite-a",
        }
    )
    obs_rw = CellObserver()
    async with open_data_runtime(DataServiceScript()) as (rec_rw, llm_rw, _):
        with cell_scope(ctx_rw, cell=cell_rw, observer=obs_rw):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=True
            )
    assert len(rec_rw.css_requests) == 1
    assert len(llm_rw) == 1
    assert project_data_fact(obs_rw).source == "rewrite"
