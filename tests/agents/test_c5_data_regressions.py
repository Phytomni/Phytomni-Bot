# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial regression tests for C5 DataAgent boundaries and evidence."""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import os
import subprocess
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from mcp_server_phytomni.agents.data import agent as data_agent_module
from mcp_server_phytomni.agents.data._c5_data import resolve_nl2sql_max_retries
from mcp_server_phytomni.agents.data.agent import DataAgent, DataAgentState
from mcp_server_phytomni.agents.shared.rice_gene_ids import (
    RiceGeneIdBatch,
    RiceGeneIdRow,
)
from mcp_server_phytomni.common.http import UpstreamTimeoutError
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
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from tests.support.c5_data_fakes import (
    DEFAULT_DATA_SNAPSHOT_VERSION,
    DEFAULT_SERVICE_VERSION,
    DataServiceScript,
    assert_no_sensitive_leak,
    build_data_context,
    configure_data_env,
    default_data_question,
    isolated_data_caches,
    open_data_runtime,
    patch_instant_rotation_backoff,
    project_data_fact,
)
from tests.support.c5_egress_fakes import make_egress_harness

pytestmark = pytest.mark.agent

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SENTINEL_VERSIONS: tuple[str, ...] = (
    "unknown",
    "UNKNOWN",
    "unverified",
    "Unverified",
    "none",
    "None",
    "null",
    "NULL",
    "na",
    "NA",
    "n/a",
    "N/A",
)


def _sha(text: str) -> str:
    """Compute hex SHA-256 of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture(autouse=True)
def _isolated_regression_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[None]:
    """Isolate caches, agent registry, and rotation backoff per test."""
    clear_agent_registry()
    patch_instant_rotation_backoff(monkeypatch)
    with isolated_data_caches(tmp_path, monkeypatch, "c5_data_reg"):
        yield
    clear_agent_registry()


def test_experiments_import_in_stripped_env_has_no_cache_side_effect(
    tmp_path: Path,
) -> None:
    """Importing ``experiments`` in stripped env needs no DataConfig/cache."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PHYTOMNI_TESTING": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}",
    }
    probe = (
        "import sys; "
        "import mcp_server_phytomni.experiments as exp; "
        "assert hasattr(exp, 'data_service_fact'); "
        "assert hasattr(exp, 'run_controlled_data_agent'); "
        "assert 'mcp_server_phytomni.agents.data.agent' not in sys.modules; "
        "assert 'mcp_server_phytomni.mcp.handlers' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", probe],
        cwd=str(tmp_path),
        check=False,
        capture_output=True,
        encoding="utf-8",
        timeout=20,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stderr == ""
    assert not (tmp_path / ".cache").exists()


@dataclass(frozen=True, slots=True)
class _PreSendCase:
    """Parameters for one pre-send egress block scenario."""

    tag: str
    relay_mode: bool
    egress_cap: int
    trust_router: bool
    expected_code: str


async def _assert_pre_send_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    case: _PreSendCase,
) -> None:
    """Assert pre-send egress blocks keep attempts=0 and emit 0 attempts."""
    configure_data_env(
        monkeypatch,
        tmp_path / case.tag,
        relay_mode=case.relay_mode,
        max_retries=1,
    )
    ctx, cell = build_data_context(
        {
            "experiment_id": f"exp:{case.tag}",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
            "max_attempts": 2,
        }
    )
    obs = CellObserver()
    async with open_data_runtime(
        DataServiceScript(), with_relay=case.relay_mode
    ) as (recorder, _, router):
        trusted = (
            (router,) if (case.trust_router and router is not None) else ()
        )
        async with make_egress_harness(
            tmp_path / f"eg-{case.tag}",
            name=case.tag,
            turn_cap=case.egress_cap,
            scenario_cap=case.egress_cap,
            trusted_relay_transports=trusted,
        ):
            with (
                cell_scope(ctx, cell=cell, observer=obs),
                pytest.raises(ExperimentError) as exc_info,
            ):
                await run_controlled_data_agent(
                    default_data_question(), is_rewrite=False
                )
    assert exc_info.value.code == case.expected_code
    assert len(recorder.nl2sql_requests) == 0
    snap = obs.snapshot()
    assert not [
        att for att in snap["attempts"] if att.get("call_category") == "nl2sql"
    ]
    assert any(
        ev.get("event_type") == "nl2sql_attempt_blocked"
        and ev.get("reason_code") == case.expected_code
        for ev in snap["events"]
    )
    summary = project_data_fact(obs)
    assert summary.attempts == 0 and summary.status == "failed"
    assert summary.fact["error_code"] == case.expected_code
    assert summary.fact["http_status"] is None


async def _assert_direct_mid_rotation_budget_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assert direct-path cap=1 halts attempt 2 with observer attempts==1."""
    configure_data_env(
        monkeypatch, tmp_path / "direct-cap1", relay_mode=False, max_retries=2
    )
    ctx, cell = build_data_context(
        {
            "experiment_id": "exp:direct-cap1",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
            "max_attempts": 3,
        }
    )
    obs = CellObserver()
    async with (
        open_data_runtime(
            DataServiceScript(outcomes=(504,)), with_relay=False
        ) as (recorder, _, _),
        make_egress_harness(
            tmp_path / "eg-direct-cap1",
            name="direct-cap1",
            turn_cap=1,
            scenario_cap=1,
        ) as harness,
    ):
        with (
            cell_scope(ctx, cell=cell, observer=obs),
            pytest.raises(ExperimentError) as exc_info,
        ):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
        bsum = budget_summary(harness.workspace, harness.cell_id)
        assert int(bsum["scenario_actual"]) == 1
    assert exc_info.value.code == "scenario_budget_exhausted"
    assert len(recorder.nl2sql_requests) == 1
    snap = obs.snapshot()
    data_attempts = [
        att for att in snap["attempts"] if att.get("stage_key") == "nl2sql"
    ]
    assert len(data_attempts) == 1
    assert data_attempts[0]["attempt_no"] == 1
    assert data_attempts[0]["http_status"] == 504
    egress_attempts = [
        att
        for att in snap["attempts"]
        if att.get("metering_boundary") == "direct_nl2sql"
    ]
    assert len(egress_attempts) == 1
    assert any(
        ev.get("event_type") == "nl2sql_attempt_blocked"
        for ev in snap["events"]
    )
    summary = project_data_fact(obs)
    assert summary.attempts == 1
    assert summary.status == "failed"
    assert summary.fact["http_status"] == 504


async def _assert_iam_failure_keeps_zero_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Assert IAM failure before wire send preserves attempts==0."""
    configure_data_env(
        monkeypatch, tmp_path / "iam-fail", relay_mode=False, max_retries=0
    )
    real_nl2sql = importlib.import_module(
        "mcp_server_phytomni.agents.data.nl2sql"
    )

    async def _fail_iam(**_kwargs: Any) -> str:
        raise McpError(
            ErrorData(code=INTERNAL_ERROR, message="IAM auth failed")
        )

    monkeypatch.setattr(real_nl2sql, "get_token", _fail_iam)
    ctx, cell = build_data_context(
        {
            "experiment_id": "exp:iam-fail",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
        }
    )
    obs = CellObserver()
    async with open_data_runtime(DataServiceScript()) as (recorder, _, _):
        with (
            cell_scope(ctx, cell=cell, observer=obs),
            pytest.raises(McpError),
        ):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    assert len(recorder.nl2sql_requests) == 0
    snap = obs.snapshot()
    assert not [
        att for att in snap["attempts"] if att.get("call_category") == "nl2sql"
    ]
    summary = project_data_fact(obs)
    assert summary.attempts == 0
    assert summary.status == "failed"
    assert summary.fact["http_status"] is None


async def test_pre_send_blocks_and_iam_failure_preserve_zero_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify cap=0, untrusted relay, direct cap=1, and IAM-fail attempts."""
    await _assert_pre_send_block(
        tmp_path,
        monkeypatch,
        _PreSendCase(
            tag="cap0-direct",
            relay_mode=False,
            egress_cap=0,
            trust_router=False,
            expected_code="scenario_budget_exhausted",
        ),
    )
    await _assert_pre_send_block(
        tmp_path,
        monkeypatch,
        _PreSendCase(
            tag="untrusted-relay",
            relay_mode=True,
            egress_cap=2,
            trust_router=False,
            expected_code="untrusted_relay_path",
        ),
    )
    await _assert_direct_mid_rotation_budget_block(tmp_path, monkeypatch)
    await _assert_iam_failure_keeps_zero_attempts(tmp_path, monkeypatch)


def _assert_sentinel_contract_tokens() -> None:
    """Verify ``data_service_fact`` rejects verified sentinels and nulls."""
    dig = _sha("sentinel-dig")
    base_req: Row = freeze_row(
        {
            "source": "original",
            "original_question_digest": dig,
            "actual_request_digest": dig,
        }
    )
    for token in _SENTINEL_VERSIONS:
        for v_key, ok_key in (
            ("service_version", "service_version_verified"),
            ("data_snapshot_version", "data_snapshot_verified"),
        ):
            with pytest.raises(ExperimentError) as ver_err:
                data_service_fact(
                    base_req,
                    freeze_row(
                        {
                            "status": "succeeded",
                            "attempts": 1,
                            v_key: token,
                            ok_key: True,
                            "full_result_digest": dig,
                        }
                    ),
                )
            assert ver_err.value.code == "invalid_version_verification"
        norm = data_service_fact(
            base_req,
            freeze_row(
                {
                    "status": "succeeded",
                    "attempts": 1,
                    "service_version": token,
                    "service_version_verified": False,
                    "data_snapshot_version": token,
                    "data_snapshot_verified": False,
                    "full_result_digest": dig,
                }
            ),
        )
        assert norm["service_version"] is None
        assert norm["service_version_verified"] is False
        assert norm["data_snapshot_version"] is None
        assert norm["data_snapshot_verified"] is False
        assert norm["attributable"] is False


async def test_sentinel_versions_and_nested_unverified_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Normalize sentinel versions and honor nested *_verified=False flags."""
    configure_data_env(
        monkeypatch, tmp_path / "sentinel", relay_mode=False, max_retries=0
    )
    payloads: tuple[
        tuple[str, dict[str, Any], str | None, str | None], ...
    ] = (
        (
            "top-sentinel",
            {
                "header": ["gene_id"],
                "data": [["GENE_01"]],
                "service_version": "unknown",
                "data_snapshot_version": "N/A",
            },
            None,
            None,
        ),
        (
            "nested-unverified",
            {
                "header": ["gene_id"],
                "data": [["GENE_01"]],
                "service_version_verified": True,
                "metadata": {
                    "service_version": DEFAULT_SERVICE_VERSION,
                    "service_version_verified": False,
                    "data_snapshot_version": DEFAULT_DATA_SNAPSHOT_VERSION,
                    "data_snapshot_verified": False,
                },
            },
            DEFAULT_SERVICE_VERSION,
            DEFAULT_DATA_SNAPSHOT_VERSION,
        ),
        (
            "nested-sentinel",
            {
                "header": ["gene_id"],
                "data": [["GENE_01"]],
                "service_metadata": {
                    "service_version": "UNVERIFIED",
                    "data_snapshot_version": "None",
                },
            },
            None,
            None,
        ),
    )
    for tag, payload, exp_svc, exp_snap in payloads:
        ctx, cell = build_data_context(
            {
                "experiment_id": f"exp:{tag}",
                "evidence_mode": "none",
                "workflow_profile": "data-direct-v1",
            }
        )
        obs = CellObserver()
        async with open_data_runtime(DataServiceScript(outcomes=(payload,))):
            with cell_scope(ctx, cell=cell, observer=obs):
                await run_controlled_data_agent(
                    default_data_question(), is_rewrite=False
                )
        summary = project_data_fact(obs)
        assert summary.service_version == exp_svc
        assert summary.service_version_verified is False
        assert summary.data_snapshot_version == exp_snap
        assert summary.data_snapshot_verified is False
        assert summary.fact["attributable"] is False
    _assert_sentinel_contract_tokens()


async def test_http_timeout_and_send_unknown_status_classification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Classify ReadTimeout as timed_out without gate and unknown with gate."""
    configure_data_env(
        monkeypatch, tmp_path / "timeout", relay_mode=False, max_retries=0
    )
    ctx_t, cell_t = build_data_context(
        {
            "experiment_id": "exp:timeout-plain",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
        }
    )
    obs_t = CellObserver()
    async with open_data_runtime(
        DataServiceScript(outcomes=(httpx.ReadTimeout("slow db"),))
    ):
        with (
            cell_scope(ctx_t, cell=cell_t, observer=obs_t),
            pytest.raises(UpstreamTimeoutError),
        ):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    sum_t = project_data_fact(obs_t)
    assert sum_t.status == "timed_out"
    assert sum_t.fact["error_code"] == "upstream_timeout"
    assert sum_t.attempts == 1
    assert sum_t.fact["http_status"] is None
    assert any(
        att.get("call_category") == "nl2sql"
        and att.get("outcome") == "timed_out"
        and att.get("error_code") == "upstream_timeout"
        for att in obs_t.snapshot()["attempts"]
    )

    ctx_u, cell_u = build_data_context(
        {
            "experiment_id": "exp:timeout-gate",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
        }
    )
    obs_u = CellObserver()
    async with (
        open_data_runtime(
            DataServiceScript(outcomes=(httpx.ReadTimeout("slow db"),))
        ),
        make_egress_harness(
            tmp_path / "eg-timeout-gate",
            name="timeout-gate",
            turn_cap=2,
            scenario_cap=2,
        ),
    ):
        with (
            cell_scope(ctx_u, cell=cell_u, observer=obs_u),
            pytest.raises(ExperimentError) as unk_err,
        ):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    assert unk_err.value.code == "dispatch_unknown_halted"
    sum_u = project_data_fact(obs_u)
    assert sum_u.status == "unknown"
    assert sum_u.fact["error_code"] == "dispatch_unknown_halted"
    assert sum_u.attempts == 1
    assert sum_u.fact["http_status"] is None
    assert any(
        att.get("call_category") == "nl2sql"
        and att.get("outcome") == "unknown"
        and att.get("error_code") == "dispatch_unknown_halted"
        for att in obs_u.snapshot()["attempts"]
    )


async def _run_rice_search(
    ctx: Any,
    cell: Row,
    payload: dict[str, Any],
    *,
    expect_exc: type[BaseException] | None = None,
) -> tuple[Any, BaseException | None]:
    """Run ``DataAgent.search_node`` on a rice payload and return summary."""
    agent = DataAgent(data_config=DataConfig())
    state = cast(
        DataAgentState,
        {
            "user_query": "rice gene lookup",
            "is_rewrite": False,
            "dialog_id": None,
        },
    )
    obs = CellObserver()
    caught: BaseException | None = None
    async with open_data_runtime(DataServiceScript(outcomes=(payload,))):
        with cell_scope(ctx, cell=cell, observer=obs):
            if expect_exc is not None:
                with pytest.raises(expect_exc) as exc_info:
                    await agent.search_node(state)
                caught = exc_info.value
            else:
                await agent.search_node(state)
    return project_data_fact(obs), caught


async def test_rice_enrichment_failure_preserves_succeeded_nl2sql_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep completed NL2SQL stage fact when rice enrichment fails/cancels."""
    configure_data_env(
        monkeypatch, tmp_path / "rice-enrich", relay_mode=False, max_retries=0
    )
    rice_payload: dict[str, Any] = {
        "header": [{"caption": "gene_id", "name": "gene_id"}],
        "data": [["LOC_Os01g01010"]],
        "service_version": DEFAULT_SERVICE_VERSION,
        "data_snapshot_version": DEFAULT_DATA_SNAPSHOT_VERSION,
    }
    ctx, cell = build_data_context(
        {
            "experiment_id": "exp:rice-enrich",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
        }
    )

    async def _fail_bi_budget(*_args: Any, **_kwargs: Any) -> Any:
        raise ExperimentError("scenario_budget_exhausted", "budget.scenario")

    monkeypatch.setattr(data_agent_module, "resolve_many", _fail_bi_budget)
    pre_sum, err_bi = await _run_rice_search(
        ctx, cell, rice_payload, expect_exc=ExperimentError
    )
    assert isinstance(err_bi, ExperimentError)
    assert err_bi.code == "scenario_budget_exhausted"
    assert pre_sum.status == "succeeded" and pre_sum.attempts == 1
    assert pre_sum.service_version == DEFAULT_SERVICE_VERSION
    assert pre_sum.full_result_verified is True
    assert pre_sum.fact["full_result_digest"] is not None

    async def _cancel_bi(*_args: Any, **_kwargs: Any) -> Any:
        raise asyncio.CancelledError

    monkeypatch.setattr(data_agent_module, "resolve_many", _cancel_bi)
    can_sum, _ = await _run_rice_search(
        ctx, cell, rice_payload, expect_exc=asyncio.CancelledError
    )
    assert can_sum.status == "succeeded"
    assert (
        can_sum.fact["full_result_digest"]
        == pre_sum.fact["full_result_digest"]
    )

    async def _ok_bi(*_args: Any, **_kwargs: Any) -> RiceGeneIdBatch:
        return RiceGeneIdBatch(
            mapping_version="rice-map-v2",
            rows=(
                RiceGeneIdRow(
                    row_index=0,
                    input_id="LOC_Os01g01010",
                    rap_db_ids=("Os01g0100100",),
                    rgap_msu_ids=("LOC_Os01g01010",),
                    mapping_version="rice-map-v2",
                    mapping_status="matched",
                ),
            ),
            service_error=False,
        )

    monkeypatch.setattr(data_agent_module, "resolve_many", _ok_bi)
    ok_sum, _ = await _run_rice_search(ctx, cell, rice_payload)
    assert ok_sum.status == "succeeded"
    assert (
        ok_sum.fact["final_answer_digest"]
        != pre_sum.fact["final_answer_digest"]
    )


def _assert_contract_empty_table_and_ip_rejections() -> None:
    """Verify contract rejects unverified empty_table and IPv4/IPv6 tokens."""
    dig = _sha("empty-table-dig")
    req: Row = freeze_row(
        {
            "source": "original",
            "original_question_digest": dig,
            "actual_request_digest": dig,
        }
    )
    for bad_resp in (
        {"status": "succeeded", "attempts": 1, "empty_table": True},
        {
            "status": "succeeded",
            "attempts": 1,
            "empty_table": True,
            "full_result_digest": dig,
            "full_result_verified": False,
        },
    ):
        with pytest.raises(ExperimentError) as emp_err:
            data_service_fact(req, freeze_row(bad_resp))
        assert emp_err.value.code == "invalid_empty_table_state"

    for ip_lit in (
        "10.0.0.1:5432",
        "2001:db8::1",
        "::1",
        "[::1]:5432",
        "[2001:db8::1]:8080",
    ):
        with pytest.raises(ExperimentError) as req_ip_err:
            data_service_fact(
                freeze_row({**thaw_row(req), "service_code": ip_lit}),
                freeze_row(
                    {
                        "status": "succeeded",
                        "attempts": 1,
                        "full_result_digest": dig,
                    }
                ),
            )
        assert req_ip_err.value.code == "invalid_value"
        with pytest.raises(ExperimentError) as resp_ip_err:
            data_service_fact(
                req,
                freeze_row(
                    {
                        "status": "succeeded",
                        "attempts": 1,
                        "service_version": ip_lit,
                        "full_result_digest": dig,
                    }
                ),
            )
        assert resp_ip_err.value.code == "invalid_value"


async def test_empty_response_empty_table_and_ip_literal_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce None digest on empty payload, empty_table full_ver, and IPv6."""
    configure_data_env(
        monkeypatch, tmp_path / "hardening", relay_mode=False, max_retries=0
    )
    ctx, cell = build_data_context(
        {
            "experiment_id": "exp:bare-empty",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
        }
    )
    obs = CellObserver()
    async with open_data_runtime(DataServiceScript(outcomes=({},))):
        with cell_scope(ctx, cell=cell, observer=obs):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    bare_sum = project_data_fact(obs)
    assert bare_sum.fact["final_answer_digest"] is None
    assert bare_sum.full_result_verified is False
    assert bare_sum.empty_table is False

    _assert_contract_empty_table_and_ip_rejections()

    obs_ip = CellObserver()
    monkeypatch.setenv("WORKSPACE_ID", "::1")
    async with open_data_runtime(
        DataServiceScript(
            outcomes=(
                {
                    "header": ["gene_id"],
                    "data": [["GENE_01"]],
                    "service_version": "2001:db8::1",
                    "data_snapshot_version": "10.0.0.1:5432",
                },
            )
        )
    ):
        with cell_scope(ctx, cell=cell, observer=obs_ip):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    ip_sum = project_data_fact(obs_ip)
    assert ip_sum.service_version is None
    assert ip_sum.service_version_verified is False
    assert ip_sum.data_snapshot_version is None
    assert ip_sum.data_snapshot_verified is False
    assert ip_sum.fact["workspace_code"] is None
    assert_no_sensitive_leak(
        thaw_row(ip_sum.fact),
        extra_canaries=("2001:db8::1", "10.0.0.1:5432"),
    )


async def test_rewrite_post_missing_model_not_backfilled_from_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not backfill missing phyto_response['model'] from chat_payload."""
    configure_data_env(
        monkeypatch, tmp_path / "rw-model", relay_mode=False, max_retries=0
    )
    ctx, cell = build_data_context(
        {
            "experiment_id": "exp:rw-model-none",
            "evidence_mode": "matched_retrieval_autonomous",
            "bound_model": "model-rewrite-a",
        }
    )
    obs = CellObserver()
    agent = DataAgent(data_config=DataConfig())
    with cell_scope(ctx, cell=cell, observer=obs):
        await agent.rewrite_post_node(
            cast(
                DataAgentState,
                {
                    "user_query": "original q",
                    "retrieve_prompt": "prompt",
                    "chat_payload": {
                        "chat_kwargs": {"model": "requested-payload-model"}
                    },
                    "chat_response": {
                        "choices": [
                            {"message": {"content": "rewritten sql query"}}
                        ]
                    },
                },
            )
        )
    rw_stages = [
        st
        for st in obs.snapshot()["stages"]
        if st.get("stage_key") == "rewrite_post"
    ]
    assert len(rw_stages) == 1
    assert rw_stages[0]["rewrite_model"] is None
    assert rw_stages[0]["bound_rewrite_model"] == "model-rewrite-a"


async def _assert_hard_constraint_retries() -> None:
    """Verify ``hard_constraints.max_attempts`` fallback and HTTP status."""
    ctx_hc, cell_hc = build_data_context(
        {
            "experiment_id": "exp:hc-retries",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
            "omit_retry_policy": True,
            "hard_constraints": {"max_attempts": 2},
        }
    )
    obs_hc = CellObserver()
    async with open_data_runtime(
        DataServiceScript(outcomes=(504, 500, 500))
    ) as (rec_hc, _, _):
        with cell_scope(ctx_hc, cell=cell_hc, observer=obs_hc):
            assert resolve_nl2sql_max_retries(5) == 1
            with pytest.raises(McpError):
                await run_controlled_data_agent(
                    default_data_question(), is_rewrite=False
                )
    assert len(rec_hc.nl2sql_requests) == 2
    hc_sum = project_data_fact(obs_hc)
    assert hc_sum.attempts == 2 and hc_sum.fact["http_status"] == 500
    hc_attempts = [
        att
        for att in obs_hc.snapshot()["attempts"]
        if att.get("call_category") == "nl2sql"
    ]
    assert [att["http_status"] for att in hc_attempts] == [504, 500]


async def _assert_service_metadata_and_nested_truncation() -> None:
    """Verify ``service_metadata``, cache hit http_status, nested flags."""
    ctx_meta, cell_meta = build_data_context(
        {
            "experiment_id": "exp:svc-meta-trunc",
            "evidence_mode": "none",
            "workflow_profile": "data-direct-v1",
            "bypass_cache": False,
            "max_attempts": 2,
        }
    )
    obs_meta = CellObserver()
    svc_meta_payload: dict[str, Any] = {
        "header": ["gene_id"],
        "data": [["GENE_01"]],
        "service_metadata": {
            "service_version": DEFAULT_SERVICE_VERSION,
            "data_snapshot_version": DEFAULT_DATA_SNAPSHOT_VERSION,
            "display_truncated": True,
            "total_rows": 40,
        },
    }
    async with open_data_runtime(
        DataServiceScript(outcomes=(504, svc_meta_payload))
    ):
        with cell_scope(ctx_meta, cell=cell_meta, observer=obs_meta):
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
            await run_controlled_data_agent(
                default_data_question(), is_rewrite=False
            )
    meta_stages = [
        st
        for st in obs_meta.snapshot()["stages"]
        if st.get("stage_key") == "nl2sql"
    ]
    assert len(meta_stages) == 2
    first = data_service_fact(
        meta_stages[0]["request_fact"], meta_stages[0]["response_fact"]
    )
    cached = data_service_fact(
        meta_stages[1]["request_fact"], meta_stages[1]["response_fact"]
    )
    assert first["attempts"] == 2 and first["http_status"] == 200
    assert first["display_truncated"] is True
    assert first["full_result_verified"] is False
    assert first["full_row_count"] == 40
    assert cached["cache_hit"] is True and cached["attempts"] == 0
    assert cached["http_status"] is None

    for container, flag_dict in (
        ("metadata", {"result_complete": False}),
        ("meta", {"display_only": True}),
        ("pagination", {"is_truncated": True}),
    ):
        ctx_t, cell_t = build_data_context(
            {
                "experiment_id": f"exp:trunc-{container}",
                "evidence_mode": "none",
                "workflow_profile": "data-direct-v1",
            }
        )
        obs_t = CellObserver()
        nested_p: dict[str, Any] = {
            "header": ["gene_id"],
            "data": [["GENE_01"]],
            container: flag_dict,
        }
        async with open_data_runtime(DataServiceScript(outcomes=(nested_p,))):
            with cell_scope(ctx_t, cell=cell_t, observer=obs_t):
                await run_controlled_data_agent(
                    default_data_question(), is_rewrite=False
                )
        t_sum = project_data_fact(obs_t)
        assert t_sum.display_truncated is True
        assert t_sum.full_result_verified is False


async def test_http_status_hard_constraint_retries_and_service_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify http_status capture, hard_constraints retries, service_meta."""
    configure_data_env(
        monkeypatch, tmp_path / "minor-checks", relay_mode=False, max_retries=5
    )
    await _assert_hard_constraint_retries()
    await _assert_service_metadata_and_nested_truncation()
