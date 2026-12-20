# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial regression tests for C5 scope, cache, and Chat call sites."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from mcp.shared.exceptions import McpError
from openai import APIStatusError

from mcp_server_phytomni.agents.chat import graph as chat_graph
from mcp_server_phytomni.agents.chat._c5_observe import (
    prompt_template_evidence,
    sha256_canonical,
)
from mcp_server_phytomni.agents.shared.profiles import (
    apply_evaluation_profile_to_retrieve_kwargs,
    apply_role_to_chat_kwargs,
    current_evaluation_profile,
    current_stage_role,
    current_template_meta,
    stage_role_scope,
    template_meta_scope,
)
from mcp_server_phytomni.config.defaults import ServerConfig
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_sha256,
)
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    RunContext,
    cell_scope,
    resolve_role,
)
from mcp_server_phytomni.func_cache import func_cache
from mcp_server_phytomni.func_cache.key_builder import (
    cache_isolation_scope,
    current_cache_isolation_scope,
)
from mcp_server_phytomni.runtime.agent_registry import (
    current_isolated_agent_registry,
)
from mcp_server_phytomni.runtime.outbound import OutboundPoolName
from mcp_server_phytomni.runtime.outbound.lifecycle import (
    EndpointDeploymentSummary,
)
from tests.support.c5_chat_fakes import (
    FakeChatCompletion,
    RawPayloadCompletion,
    build_chat_profiles,
    build_chat_projection,
    invoke_chat,
    is_follow_up_call,
    isolated_chat_cache_db_context,
    make_chat_context,
)
from tests.support.openai_errors import openai_status_error
from tests.support.outbound_fakes import (
    recording_openai_resources,
    recording_outbound_runtime,
)

pytestmark = pytest.mark.agent

_WAIT_TIMEOUT = 10.0


@pytest.fixture(autouse=True)
def _isolated_chat_cache_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Bind Chat's func_cache runtime to a fresh per-test SQLite file."""
    with isolated_chat_cache_db_context(
        tmp_path, monkeypatch, "chat_reg_cache.sqlite"
    ):
        yield


def _build_b1_guarded_fn(
    db_file: str,
    gates: dict[str, asyncio.Event],
    state: dict[str, int],
) -> Any:
    @func_cache(
        db_path=db_file,
        ttl=60,
        lock_timeout=1,
        cache_if=lambda _val: False,
    )
    async def guarded_compute(query: str) -> str:
        state["calls"] += 1
        call_no = state["calls"]
        state["active"] += 1
        state["max_active"] = max(state["max_active"], state["active"])
        try:
            if call_no == 1:
                gates["t1_in"].set()
                await asyncio.wait_for(
                    gates["t1_go"].wait(), timeout=_WAIT_TIMEOUT
                )
            elif call_no == 2:
                gates["t2_in"].set()
                await asyncio.wait_for(
                    gates["t2_go"].wait(), timeout=_WAIT_TIMEOUT
                )
            return f"val-{query}-{call_no}"
        finally:
            state["active"] -= 1

    return guarded_compute


async def test_b1_three_concurrent_scoped_async_cache_waiters_no_race(
    tmp_path: Path,
) -> None:
    """Three concurrent waiters on one scoped async key never break lock."""
    projection, allowed = build_chat_projection(
        {"experiment_id": "exp-b1-lock-race"}
    )
    context = make_chat_context(projection, allowed)
    gates = {
        "t1_in": asyncio.Event(),
        "t1_go": asyncio.Event(),
        "t2_in": asyncio.Event(),
        "t2_go": asyncio.Event(),
    }
    state = {"calls": 0, "active": 0, "max_active": 0}
    guarded = _build_b1_guarded_fn(
        str(tmp_path / "b1_async_cache.sqlite"), gates, state
    )

    async def waiter() -> str:
        with cell_scope(context, cell=projection["assigned_cells"][0]):
            return await guarded("same-key")

    t1 = asyncio.create_task(waiter())
    await asyncio.wait_for(gates["t1_in"].wait(), timeout=_WAIT_TIMEOUT)
    t2 = asyncio.create_task(waiter())
    await asyncio.sleep(0.02)
    gates["t1_go"].set()
    await asyncio.wait_for(gates["t2_in"].wait(), timeout=_WAIT_TIMEOUT)
    t3 = asyncio.create_task(waiter())
    await asyncio.sleep(0.02)
    assert state["active"] == 1 and state["max_active"] == 1
    gates["t2_go"].set()

    results = await asyncio.wait_for(
        asyncio.gather(t1, t2, t3), timeout=_WAIT_TIMEOUT
    )
    assert len(results) == 3 and state["max_active"] == 1
    assert not getattr(guarded.cache_info.__self__, "_async_locks")


async def test_b2_runtime_only_deployment_rejects_static_fallback_and_drift(
    tmp_path: Path,
) -> None:
    """Static deployment never verifies; runtime build_version works."""
    profiles = build_chat_profiles(
        {
            "extra_a": {
                "deployment_verified_version": "dep-static-only",
                "deployment_evidence_digest": canonical_sha256({"s": "only"}),
            }
        }
    )
    projection, allowed = build_chat_projection(
        {"experiment_id": "exp-b2-deploy", "profiles": profiles}
    )
    context = make_chat_context(projection, allowed)
    tasks_db = str(tmp_path / "tasks-b2.db")
    sent: list[dict[str, Any]] = []

    async def fake_create(**kwargs: Any) -> FakeChatCompletion:
        sent.append(dict(kwargs))
        return FakeChatCompletion("ok-b2", model="model_a-srv")

    obs_unverified = CellObserver()
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(fake_create),
    ):
        with cell_scope(context, cell="cell-a-r1", observer=obs_unverified):
            await invoke_chat("Check unverified", tasks_db)

        with (
            pytest.raises(ExperimentError) as exc_req,
            cell_scope(
                context,
                cell="cell-a-r1",
                hard_constraints={"require_verified_deployment": True},
            ),
        ):
            await invoke_chat("Must fail closed", tasks_db)

    assert exc_req.value.code == "unsatisfiable_constraint"
    assert len(sent) == 1
    att_u = obs_unverified.snapshot()["attempts"][0]
    assert att_u["deployment_verified_version"] is None
    assert att_u["deployment_evidence_status"] == "unknown"

    obs_verified = CellObserver()
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(fake_create),
    ) as runtime:
        runtime.deployment = EndpointDeploymentSummary(
            service_alias="llm",
            deployment_verified_version="build-runtime-2026",
            build_version="build-runtime-2026",
            deployment_digest=None,
            missing_evidence_reason=None,
        )
        with cell_scope(
            context,
            cell="cell-a-r1",
            observer=obs_verified,
            hard_constraints={"require_verified_deployment": True},
        ):
            await invoke_chat("Check runtime build_version", tasks_db)

    att_v = obs_verified.snapshot()["attempts"][0]
    assert att_v["deployment_verified_version"] == "build-runtime-2026"
    assert att_v["deployment_evidence_status"] == "verified"
    assert att_v["deployment_evidence_digest"] is not None
    assert "deployment_version_mismatch" in att_v["policy_deviation_codes"]


def test_b3_nested_cell_scope_suspends_and_restores_contextvars() -> None:
    """Nested baseline and controlled scopes never leak outer ContextVars."""
    projection, allowed = build_chat_projection(
        {
            "experiment_id": "exp-b3-nested",
            "execution_mode_a": "controlled_experiment",
            "execution_mode_b": "product_baseline",
        }
    )
    context = make_chat_context(projection, allowed)
    orig_retrieve = {"css_query_type": "lexical", "top_n": 3}

    with cell_scope(context, cell="cell-a-r1"):
        outer_eval = current_evaluation_profile()
        outer_reg = current_isolated_agent_registry()
        outer_cache = current_cache_isolation_scope()
        assert outer_eval is not None
        assert outer_reg is not None
        assert outer_cache is not None

        with (
            stage_role_scope("follow_up", "follow_up_generator"),
            template_meta_scope({"prompt_digest": "a" * 64}),
        ):
            with cell_scope(context, cell="cell-b-r1"):
                assert current_evaluation_profile() is None
                assert current_isolated_agent_registry() is None
                assert current_cache_isolation_scope() is None
                assert current_stage_role() is None
                assert current_template_meta() is None
                assert (
                    apply_evaluation_profile_to_retrieve_kwargs(orig_retrieve)
                    == orig_retrieve
                )

            assert current_evaluation_profile() is outer_eval
            assert current_isolated_agent_registry() is outer_reg
            assert current_cache_isolation_scope() is outer_cache
            assert current_stage_role() == (
                "follow_up",
                "follow_up_generator",
            )
            assert current_template_meta() == {"prompt_digest": "a" * 64}

            with cell_scope(context, cell="cell-a-r1"):
                assert current_stage_role() is None
                assert current_template_meta() is None
            assert current_stage_role() == (
                "follow_up",
                "follow_up_generator",
            )
            assert current_template_meta() == {"prompt_digest": "a" * 64}


async def test_b4_product_baseline_preserves_native_503_retry_and_rejects_hc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Product baseline keeps native 503 retry and rejects controlled HC."""
    projection, allowed = build_chat_projection(
        {
            "experiment_id": "exp-b4-baseline-retry",
            "execution_mode_a": "product_baseline",
        }
    )
    context = make_chat_context(projection, allowed)
    tasks_db = str(tmp_path / "tasks-b4.db")
    attempts = {"count": 0}

    async def flaky_create(**kwargs: Any) -> FakeChatCompletion:
        if is_follow_up_call(kwargs):
            return FakeChatCompletion('["Next?"]', model="default-srv")
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise openai_status_error(APIStatusError, 503, "transient")
        return FakeChatCompletion("baseline-recovered", model="default-srv")

    async def noop_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("asyncio.sleep", noop_sleep)
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(flaky_create),
    ):
        with cell_scope(context, cell="cell-a-r1"):
            env = await invoke_chat("Retry baseline test", tasks_db)
    assert env.formatted.answer == "baseline-recovered"
    assert attempts["count"] == 2

    with (
        pytest.raises(ExperimentError) as exc_hc,
        cell_scope(
            context,
            cell="cell-a-r1",
            hard_constraints={"require_cache_isolation": True},
        ),
    ):
        pass
    assert exc_hc.value.code == "unsatisfiable_constraint"


async def _assert_m1_sync_async_bypass(
    context: RunContext, db_file: str
) -> None:
    counts = {"sync": 0, "async": 0}

    @func_cache(db_path=db_file, ttl=60)
    def sync_fn(arg: str) -> str:
        counts["sync"] += 1
        return f"{arg}-{counts['sync']}"

    @func_cache(db_path=db_file, ttl=60)
    async def async_fn(arg: str) -> str:
        counts["async"] += 1
        return f"{arg}-{counts['async']}"

    obs_norm = CellObserver()
    with cell_scope(context, cell="cell-a-r1", observer=obs_norm):
        assert sync_fn("x") == "x-1" and sync_fn("x") == "x-1"
    ev_types = [e["event_type"] for e in obs_norm.snapshot()["events"]]
    assert "cache_resolution_computed" in ev_types
    assert "cache_resolution_direct_hit" in ev_types

    bp_profiles = build_chat_profiles({"bypass_cache": True})
    proj_bp, _ = build_chat_projection(
        {"experiment_id": "exp-m1-bp", "profiles": bp_profiles}
    )
    obs_bp = CellObserver()
    with cell_scope(
        make_chat_context(proj_bp, bp_profiles),
        cell="cell-a-r1",
        observer=obs_bp,
    ):
        assert sync_fn("x") == "x-2" and sync_fn("x") == "x-3"
        assert await async_fn("y") == "y-1" and await async_fn("y") == "y-2"
    bp_types = [e["event_type"] for e in obs_bp.snapshot()["events"]]
    assert bp_types.count("cache_resolution_bypassed") == 4


async def test_m1_require_cache_isolation_bypass_and_sync_telemetry(
    tmp_path: Path,
) -> None:
    """``require_cache_isolation`` enforces; bypass/sync telemetry emit."""
    projection, allowed = build_chat_projection(
        {"experiment_id": "exp-m1-cache"}
    )
    context = make_chat_context(projection, allowed)
    sent: list[dict[str, Any]] = []

    async def fake_create(**kwargs: Any) -> FakeChatCompletion:
        sent.append(dict(kwargs))
        return FakeChatCompletion("never", model="rep")

    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(fake_create),
    ):
        with (
            pytest.raises(ExperimentError) as exc_iso,
            cell_scope(
                context,
                cell="cell-a-r1",
                hard_constraints={"require_cache_isolation": True},
            ),
            cache_isolation_scope(None),
        ):
            await invoke_chat("No iso", str(tmp_path / "tasks-m1.db"))
    assert exc_iso.value.code == "unsatisfiable_constraint"
    assert not sent

    await _assert_m1_sync_async_bypass(
        context, str(tmp_path / "m1_sync_async.sqlite")
    )


async def test_m2_prepare_context_hashes_content_and_records_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``prepare_context_node`` hashes actual text and records failures."""
    projection, allowed = build_chat_projection(
        {"experiment_id": "exp-m2-prepare"}
    )
    context = make_chat_context(projection, allowed)
    payloads = iter(["AAAA", "BBBB"])

    async def fake_upload(
        _q: str, _files: list[str], _opts: Mapping[str, Any]
    ) -> str:
        return next(payloads)

    obs = CellObserver()
    with monkeypatch.context() as mp:
        mp.setattr(chat_graph, "_query_with_upload_context", fake_upload)
        with cell_scope(context, cell="cell-a-r1", observer=obs):
            await chat_graph.prepare_context_node(
                {
                    "user_query": "q",
                    "obs_file_list": ["obs://b/1.txt"],
                    "chat_kwargs": {},
                }
            )
            await chat_graph.prepare_context_node(
                {
                    "user_query": "q",
                    "obs_file_list": ["obs://b/2.txt"],
                    "chat_kwargs": {},
                }
            )

        async def fail_upload(
            _q: str, _files: list[str], _opts: Mapping[str, Any]
        ) -> str:
            raise RuntimeError("obs-down")

        mp.setattr(chat_graph, "_query_with_upload_context", fail_upload)
        with (
            pytest.raises(RuntimeError, match="obs-down"),
            cell_scope(context, cell="cell-a-r1", observer=obs),
        ):
            await chat_graph.prepare_context_node(
                {
                    "user_query": "q",
                    "obs_file_list": ["obs://b/3.txt"],
                    "chat_kwargs": {},
                }
            )

    stages = obs.snapshot()["stages"]
    assert len(stages) == 3
    assert stages[0]["stage_output_digest"] != stages[1]["stage_output_digest"]
    assert stages[2]["stage_status"] == "failed"
    assert stages[2]["stage_output_digest"] is None


async def _assert_same_task_retrieval_fails_closed(
    context: RunContext, tasks_db: str
) -> None:
    runtime_ref: dict[str, Any] = {}

    async def naughty_create(**_kwargs: Any) -> FakeChatCompletion:
        async with runtime_ref["rt"].pools.lease(OutboundPoolName.CSS_SEARCH):
            pass
        return FakeChatCompletion("naughty", model="model_a-srv")

    obs_bad = CellObserver()
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(naughty_create),
    ) as runtime2:
        runtime_ref["rt"] = runtime2
        with (
            pytest.raises(ExperimentError) as exc_ret,
            cell_scope(context, cell="cell-a-r1", observer=obs_bad),
        ):
            await invoke_chat("Leaks retrieval", tasks_db)
    assert exc_ret.value.code == "unsatisfiable_constraint"
    assert obs_bad.snapshot()["attempts"][0]["retrieval_calls"] == 1


async def test_m3_concurrent_business_retrieval_does_not_taint_controlled_chat(
    tmp_path: Path,
) -> None:
    """Concurrent business CSS_SEARCH leases do not taint controlled Chat."""
    projection, allowed = build_chat_projection(
        {"experiment_id": "exp-m3-retrieval"}
    )
    context = make_chat_context(projection, allowed)
    tasks_db = str(tmp_path / "tasks-m3.db")
    chat_entered, allow_finish = asyncio.Event(), asyncio.Event()

    async def slow_create(**_kwargs: Any) -> FakeChatCompletion:
        chat_entered.set()
        await asyncio.wait_for(allow_finish.wait(), timeout=_WAIT_TIMEOUT)
        return FakeChatCompletion("clean-chat", model="model_a-srv")

    obs_clean = CellObserver()
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(slow_create),
    ) as runtime:

        async def run_controlled_chat() -> Any:
            with cell_scope(context, cell="cell-a-r1", observer=obs_clean):
                return await invoke_chat("No retrieval", tasks_db)

        chat_task = asyncio.create_task(run_controlled_chat())
        await asyncio.wait_for(chat_entered.wait(), timeout=_WAIT_TIMEOUT)
        async with runtime.pools.lease(OutboundPoolName.CSS_SEARCH):
            pass
        async with runtime.pools.lease(OutboundPoolName.CSS_RERANK):
            pass
        allow_finish.set()
        env = await asyncio.wait_for(chat_task, timeout=_WAIT_TIMEOUT)

    assert env.formatted.answer == "clean-chat"
    att = obs_clean.snapshot()["attempts"][0]
    assert att["retrieval_calls"] == 0 and att["retrieval_verified"] is True
    assert att["retrieval_observation_status"] == "observed_none"

    await _assert_same_task_retrieval_fails_closed(context, tasks_db)


def test_m4_cross_stage_clearing_single_stage_and_strict_types() -> None:
    """Cross-stage clearing, single-stage baseline, and strict types hold."""
    prev_kwargs = {
        "model": "model_a",
        "bypass_cache": True,
        "deployment_version": "dep-gen-v1",
    }
    cleared = apply_role_to_chat_kwargs(
        prev_kwargs,
        {"bound_model": "model_fu", "bypass_cache": False},
    )
    assert cleared["model"] == "model_fu"
    assert cleared["bypass_cache"] is False
    assert "deployment_version" not in cleared

    proj_ss, prof_ss = build_chat_projection(
        {
            "experiment_id": "exp-m4-ss",
            "follow_a": True,
            "intervention_scope_a": "single_stage",
            "stage_key_a": "generate",
        }
    )
    with (
        pytest.raises(ExperimentError) as exc_ss,
        cell_scope(make_chat_context(proj_ss, prof_ss), cell="cell-a-r1"),
    ):
        pass
    assert exc_ss.value.code == "missing_field"

    bad_extras: list[dict[str, Any]] = [
        {"retry_policy": {"max_attempts": 0}},
        {"retry_policy": {"max_attempts": False}},
        {"generation_params": {"temperature": float("nan")}},
        {"generation_params": {"temperature": True}},
        {"generation_params": {"max_tokens": True}},
        {"dedup_enabled": "yes"},
        {"roles": {"generate:generator": {"enabled": "true"}}},
    ]
    for extra in bad_extras:
        bad_prof = build_chat_profiles({"extra_a": extra})
        proj_b, _ = build_chat_projection(
            {"experiment_id": "exp-m4-types", "profiles": bad_prof}
        )
        with (
            pytest.raises(ExperimentError),
            cell_scope(make_chat_context(proj_b, bad_prof), cell="cell-a-r1"),
        ):
            pass

    ok_proj, ok_prof = build_chat_projection({"experiment_id": "exp-m4-ok"})
    ok_ctx = make_chat_context(ok_proj, ok_prof)
    scope_fn: Any = cell_scope
    for bad_opt in ({"observer": "bad"}, {"registry": "bad"}):
        with (
            pytest.raises(ExperimentError) as exc_opt,
            scope_fn(ok_ctx, cell="cell-a-r1", **bad_opt),
        ):
            pass
        assert exc_opt.value.code == "invalid_type"


async def _assert_minor_completion_observations(
    context: RunContext, tasks_db: str
) -> None:
    float_payload = {
        "id": "chatcmpl-float",
        "model": "https://evil.invalid/model",
        "seed": 42.0,
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"role": "assistant", "content": "ok"},
            }
        ],
    }

    async def return_float(**_kwargs: Any) -> RawPayloadCompletion:
        return RawPayloadCompletion(float_payload)

    obs_f = CellObserver()
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(return_float),
    ):
        with cell_scope(context, cell="cell-b-r1", observer=obs_f):
            await invoke_chat("Float seed test", tasks_db)
    att_f = obs_f.snapshot()["attempts"][0]
    assert att_f["seed_echoed"] is False
    assert att_f["provider_reported_model"] is None

    async def return_invalid(**_kwargs: Any) -> RawPayloadCompletion:
        return RawPayloadCompletion(
            {
                "id": "chatcmpl-invalid",
                "model": "model_b-reported-err",
                "choices": [],
            }
        )

    obs_inv = CellObserver()
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(return_invalid),
    ):
        with (
            pytest.raises(McpError),
            cell_scope(context, cell="cell-b-r1", observer=obs_inv),
        ):
            await invoke_chat("Invalid completion test", tasks_db)
    att_inv = obs_inv.snapshot()["attempts"][0]
    assert att_inv["outcome"] == "failed"
    assert att_inv["provider_reported_model"] == "model_b-reported-err"
    assert att_inv["response_digest"] is not None


async def test_minor_sanitization_seed_float_invalid_completion_and_readonly(
    tmp_path: Path,
) -> None:
    """Minor hardening checks: NaN, template missing, float seed, readonly."""
    with pytest.raises(CanonicalJsonError):
        sha256_canonical({"bad": float("nan")})

    entries, digest, missing = prompt_template_evidence(
        "nonexistent_prompt_file.yaml", "system/missing", ""
    )
    assert not entries and digest is None
    assert "prompt_template_missing" in missing

    projection, allowed = build_chat_projection(
        {"experiment_id": "exp-minor-checks"}
    )
    context = make_chat_context(projection, allowed)
    with cell_scope(context, cell="cell-b-r1"):
        reg_scope = current_isolated_agent_registry()
        assert reg_scope is not None
        assert (
            resolve_role("generate", "generator")["bound_model"] == "model_b"
        )
        binding_any: Any = cast(Any, reg_scope.scope_binding)
        with pytest.raises(TypeError):
            binding_any["x"] = "mutated"

    await _assert_minor_completion_observations(
        context, str(tmp_path / "tasks-minor.db")
    )
