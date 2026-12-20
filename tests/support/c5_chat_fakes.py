# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic fixtures and completion fakes for C5 Chat call-site tests."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import pytest

from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.agents.shared.profiles import (
    current_evaluation_profile,
)
from mcp_server_phytomni.config.defaults import ServerConfig
from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.experiments import (
    CellObserver,
    Recorder,
    RunContext,
    cell_scope,
    current_cell_scope,
    read_projection,
)
from mcp_server_phytomni.func_cache import Storage
from mcp_server_phytomni.func_cache.key_builder import (
    KeyBuilder,
    current_cache_isolation_scope,
)
from mcp_server_phytomni.mcp.app import invoke_tool_enveloped
from mcp_server_phytomni.mcp.result_formatting import ToolResultEnvelope
from mcp_server_phytomni.mcp.schemas import PhytomniAgents
from mcp_server_phytomni.runtime.agent_registry import (
    clear_agent_registry,
    current_isolated_agent_registry,
    get_cached_agent,
)
from tests.support.c5_cases import (
    SECRET_PROMPT_CANARY,
    FixedClock,
    build_projection_bundle,
    make_budget_policy,
)
from tests.support.outbound_fakes import (
    recording_openai_resources,
    recording_outbound_runtime,
)

__all__ = [
    "WAIT_TIMEOUT",
    "ChatProfileSpec",
    "ChatProjectionSpec",
    "FakeChatCompletion",
    "IsolatedChatSummary",
    "RawPayloadCompletion",
    "assert_scopes_clean",
    "build_chat_profiles",
    "build_chat_projection",
    "build_single_cell_projection",
    "default_chat_question",
    "execute_two_exp_iso_probes",
    "invoke_chat",
    "is_follow_up_call",
    "isolated_chat_cache_db_context",
    "make_chat_context",
    "run_cancel_and_reenter_race",
    "summarize_isolated_chat",
]

WAIT_TIMEOUT = 15.0


def default_chat_question() -> str:
    """Return a synthetic prompt carrying the secret prompt leak canary."""
    return f"Explain rice flowering pathways [{SECRET_PROMPT_CANARY}]"


@dataclass(frozen=True, slots=True)
class IsolatedChatSummary:
    """Projected summary asserted by ``test_isolate_cancelled_chat``."""

    bound_models: tuple[str, str]
    shared_hits: int
    business_overrides: int
    retrieval_calls: int
    seed_echo_verified: bool


@dataclass(frozen=True, slots=True)
class FakeChatCompletion:
    """Minimal OpenAI completion carrier with optional model and seed."""

    content: str
    model: str | None = None
    seed: int | None = None

    def model_dump(self) -> dict[str, Any]:
        """Return the normalized OpenAI completion dict."""
        payload: dict[str, Any] = {
            "id": "chatcmpl-c5-synth",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": self.content},
                }
            ],
        }
        if self.model is not None:
            payload["model"] = self.model
        if self.seed is not None:
            payload["seed"] = self.seed
        return payload


@dataclass(frozen=True, slots=True)
class RawPayloadCompletion:
    """Minimal completion wrapper returning a caller-supplied raw dict."""

    payload: Mapping[str, Any]

    def model_dump(self) -> dict[str, Any]:
        """Return a shallow copy of the raw completion payload."""
        return dict(self.payload)


@contextmanager
def isolated_chat_cache_db_context(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filename: str
) -> Iterator[None]:
    """Bind Chat's func_cache runtime to a fresh per-test SQLite file."""
    cached_fn = getattr(chat_service, "_run_chat_completion_cached")
    cache_runtime = cached_fn.cache_info.__self__
    fresh_storage = Storage(str(tmp_path / filename))
    monkeypatch.setattr(cache_runtime, "storage", fresh_storage)
    monkeypatch.setattr(cache_runtime.lock_manager, "storage", fresh_storage)
    try:
        yield
    finally:
        fresh_storage.close()


class ChatProfileSpec(TypedDict, total=False):
    """Options for constructing a two-arm C5 Chat profile registry."""

    follow_a: bool
    follow_b: bool
    bypass_cache: bool
    hard_constraints_a: Mapping[str, Any] | None
    hard_constraints_b: Mapping[str, Any] | None
    extra_a: Mapping[str, Any] | None
    extra_b: Mapping[str, Any] | None


class ChatProjectionSpec(TypedDict, total=False):
    """Options for constructing a two-arm C5 Chat projection."""

    experiment_id: str
    follow_a: bool
    follow_b: bool
    execution_mode_a: str
    execution_mode_b: str
    intervention_scope_a: str
    stage_key_a: str | None
    profiles: Row | None


def _arm_profile_dict(
    suffix: str,
    *,
    with_follow: bool,
    bypass_cache: bool,
    hard_constraints: Mapping[str, Any] | None,
    extra: Mapping[str, Any] | None,
) -> dict[str, Any]:
    gen_defaults: dict[str, Any] = {
        "n": 1,
        "max_tokens": 128,
        "temperature": 0.1,
        "top_p": 0.9,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "reasoning_effort": None,
        "response_format_type": "text",
        "missing_evidence_reasons": [],
    }
    entry: dict[str, Any] = {
        "workflow_profile": (
            f"chat-follow-{suffix}-v1"
            if with_follow
            else f"chat-direct-{suffix}-v1"
        ),
        "workflow_version": f"wf-chat-{suffix}-v1",
        "model_profile": f"model-profile-{suffix}",
        "requested_model": f"req-model-{suffix}",
        "bound_model": f"model_{suffix}",
        "selected_agent": "chat",
        "with_follow_up": with_follow,
        "prompt_path": "system/ai4ps",
        "bypass_cache": bypass_cache,
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
        "generation_params": gen_defaults,
    }
    if hard_constraints is not None:
        entry["hard_constraints"] = dict(hard_constraints)
    if extra:
        entry.update(extra)
    return entry


def build_chat_profiles(spec: ChatProfileSpec | None = None) -> Row:
    """Build a finite server-side Chat profile registry for arms a and b."""
    cfg = spec or {}
    bypass = bool(cfg.get("bypass_cache", False))
    prof_a = _arm_profile_dict(
        "a",
        with_follow=bool(cfg.get("follow_a", False)),
        bypass_cache=bypass,
        hard_constraints=cfg.get("hard_constraints_a"),
        extra=cfg.get("extra_a"),
    )
    prof_b = _arm_profile_dict(
        "b",
        with_follow=bool(cfg.get("follow_b", False)),
        bypass_cache=bypass,
        hard_constraints=cfg.get("hard_constraints_b"),
        extra=cfg.get("extra_b"),
    )
    return freeze_row({"cfg-chat-a": prof_a, "cfg-chat-b": prof_b})


def _chat_arm_row(
    arm_id: str,
    cfg_key: str,
    allowed: Row,
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    prof = allowed[cfg_key]
    return {
        "arm_id": arm_id,
        "requested_config": cfg_key,
        "workflow_profile": str(prof["workflow_profile"]),
        "model_profile": str(prof["model_profile"]),
        "intervention_scope": overrides["intervention_scope"],
        "stage_key": overrides["stage_key"],
        "evidence_mode": "none",
        "execution_mode": overrides["execution_mode"],
        "entry_mode": "direct_agent",
        "randomness_protocol": overrides["randomness_protocol"],
    }


def _chat_cell_row(
    cell_id: str, arm_id: str, seed_requested: int | None
) -> dict[str, Any]:
    return {
        "cell_id": cell_id,
        "scenario_id": "sc-chat-1",
        "replicate_id": "rep-1",
        "arm_id": arm_id,
        "cohort_tier": "core",
        "sampling_rule_id": None,
        "seed_requested": seed_requested,
    }


def build_chat_projection(
    spec: ChatProjectionSpec | None = None,
) -> tuple[Row, Row]:
    """Build and verify a two-arm C5 Chat projection and allowed profiles."""
    cfg = spec or {}
    allowed = cfg.get("profiles") or build_chat_profiles(
        {
            "follow_a": bool(cfg.get("follow_a", False)),
            "follow_b": bool(cfg.get("follow_b", False)),
        }
    )
    arm_a = _chat_arm_row(
        "arm-a",
        "cfg-chat-a",
        allowed,
        {
            "intervention_scope": cfg.get(
                "intervention_scope_a", "full_workflow"
            ),
            "stage_key": cfg.get("stage_key_a"),
            "execution_mode": cfg.get(
                "execution_mode_a", "controlled_experiment"
            ),
            "randomness_protocol": "natural_random",
        },
    )
    arm_b = _chat_arm_row(
        "arm-b",
        "cfg-chat-b",
        allowed,
        {
            "intervention_scope": "full_workflow",
            "stage_key": None,
            "execution_mode": cfg.get(
                "execution_mode_b", "controlled_experiment"
            ),
            "randomness_protocol": "seed_controlled",
        },
    )
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": cfg.get("experiment_id", "exp-c5-chat-01"),
        "plan_digest": "2" * 64,
        "executor_repo": "bot",
        "batch_id": "batch-chat-1",
        "assigned_cell_set_digest": "0" * 64,
        "assigned_cells": [
            _chat_cell_row("cell-a-r1", "arm-a", None),
            _chat_cell_row("cell-b-r1", "arm-b", 42),
        ],
        "arms": [arm_a, arm_b],
        "scenarios": [
            {
                "scenario_id": "sc-chat-1",
                "question_id": "q-chat-001",
                "input_source_stratum": "independent",
                "initial_goal_id": "goal-chat-001",
                "initial_goal_digest": canonical_sha256({"q": "q-chat-001"}),
                "material_refs": [],
                "script_digest": None,
                "script_rules": None,
                "budget_policy": make_budget_policy(),
            }
        ],
        "retry_and_output_rules": {
            "allow_unplanned_rerun": False,
            "canonical_output_role": "primary",
            "max_business_attempts": 1,
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 1,
        },
    }
    proj_bytes, binding, trust = build_projection_bundle(body)
    projection = read_projection(
        proj_bytes, binding, trust, allowed_profiles=allowed
    )
    return projection, allowed


def build_single_cell_projection(base_projection: Row, allowed: Row) -> Row:
    """Build a verified single-cell projection from arm-b of ``base``."""
    single_body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": "exp-c5-one-cell",
        "plan_digest": "3" * 64,
        "executor_repo": "bot",
        "batch_id": "batch-one",
        "assigned_cell_set_digest": "0" * 64,
        "assigned_cells": [dict(base_projection["assigned_cells"][1])],
        "arms": [dict(base_projection["arms"][1])],
        "scenarios": [dict(base_projection["scenarios"][0])],
        "retry_and_output_rules": dict(
            base_projection["retry_and_output_rules"]
        ),
        "stopping_rules": dict(base_projection["stopping_rules"]),
    }
    p_bytes, b_row, t_row = build_projection_bundle(single_body)
    return read_projection(p_bytes, b_row, t_row, allowed_profiles=allowed)


async def _noop_executor(cell_input: Row, _context: RunContext) -> Row:
    return freeze_row(
        {
            "outcome": "succeeded",
            "output_digest": canonical_sha256({"c": cell_input["cell_id"]}),
        }
    )


def make_chat_context(
    projection: Row,
    allowed_profiles: Row,
    *,
    executor: Any = None,
    observation_mode: Literal["synthetic", "observed"] = "synthetic",
) -> RunContext:
    """Construct a synthetic ``RunContext`` for C5 Chat tests."""
    return RunContext(
        projection=projection,
        executor=executor or _noop_executor,
        recorder=Recorder(),
        clock=FixedClock(),
        allowed_profiles=allowed_profiles,
        observation_mode=observation_mode,
        producer_id="bot-chat-worker",
    )


def is_follow_up_call(params: Mapping[str, Any]) -> bool:
    """Return True when outbound OpenAI params represent a follow-up call."""
    messages = params.get("messages") or ()
    for msg in messages:
        if (
            msg.get("role") == "user"
            and "follow" in str(msg.get("content", "")).lower()
        ):
            return True
    return False


async def invoke_chat(
    question: str, tasks_db: str, extra: Mapping[str, Any] | None = None
) -> ToolResultEnvelope:
    """Invoke the real MCP Chat tool through ``invoke_tool_enveloped``."""
    payload: dict[str, Any] = {"user_query": question, "obs_file_list": []}
    if extra:
        payload.update(extra)
    return await invoke_tool_enveloped(
        PhytomniAgents.CHAT_AGENT, payload, db_path=tasks_db
    )


def assert_scopes_clean() -> None:
    """Verify all C5 and evaluation ContextVars are restored to None."""
    assert current_cell_scope() is None
    assert current_evaluation_profile() is None
    assert current_isolated_agent_registry() is None
    assert current_cache_isolation_scope() is None


def summarize_isolated_chat(
    snap_a: Row, snap_b: Row, biz_calls: list[dict[str, Any]]
) -> IsolatedChatSummary:
    """Project arm observations and business calls into summary assertions."""
    att_a, att_b = snap_a["attempts"][0], snap_b["attempts"][0]
    shared_hits = sum(
        1
        for snap in (snap_a, snap_b)
        for ev in snap["events"]
        if ev["event_type"] == "cache_hit"
    )
    biz_overrides = sum(
        1 for call in biz_calls if call["model"] in ("model_a", "model_b")
    )
    return IsolatedChatSummary(
        bound_models=(str(att_a["bound_model"]), str(att_b["bound_model"])),
        shared_hits=shared_hits,
        business_overrides=biz_overrides,
        retrieval_calls=int(att_a["retrieval_calls"])
        + int(att_b["retrieval_calls"]),
        seed_echo_verified=bool(
            att_a["seed_echo_verified"] or att_b["seed_echo_verified"]
        ),
    )


def _make_cancel_race_fake(
    sent_calls: list[dict[str, Any]],
    entered: asyncio.Event,
    release: asyncio.Event,
) -> Callable[..., Any]:
    first_a = {"pending": True}

    async def fake_create(**kwargs: Any) -> FakeChatCompletion:
        scope = current_cell_scope()
        record = dict(kwargs)
        record["__is_business__"] = scope is None
        sent_calls.append(record)
        model = str(kwargs["model"])
        if model == "model_a" and first_a["pending"]:
            first_a["pending"] = False
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=WAIT_TIMEOUT)
        if is_follow_up_call(kwargs):
            return FakeChatCompletion(
                '["Follow up A?", "Follow up B?"]',
                model=f"{model}-reported",
            )
        return FakeChatCompletion(
            f"answer-from-{model}",
            model=f"{model}-reported",
            seed=kwargs.get("seed"),
        )

    return fake_create


async def _run_arm_a_then_b(
    context: RunContext,
    tasks_db: str,
    question: str,
    observers: tuple[CellObserver, CellObserver],
) -> tuple[ToolResultEnvelope, ToolResultEnvelope]:
    cell_a, cell_b = context.projection["assigned_cells"]
    with cell_scope(context, cell=cell_a, observer=observers[0]):
        env_a = await invoke_chat(question, tasks_db)
    assert_scopes_clean()
    with cell_scope(context, cell=cell_b, observer=observers[1]):
        env_b = await invoke_chat(question, tasks_db)
    return env_a, env_b


async def run_cancel_and_reenter_race(
    context: RunContext,
    tasks_db: str,
    question: str,
    observers: tuple[CellObserver, CellObserver, CellObserver],
) -> tuple[
    list[dict[str, Any]],
    tuple[ToolResultEnvelope, ToolResultEnvelope, ToolResultEnvelope],
]:
    """Run concurrent cancelled arm-a, business Chat, and arm-a -> arm-b."""
    entered, release = asyncio.Event(), asyncio.Event()
    sent_calls: list[dict[str, Any]] = []
    fake_create = _make_cancel_race_fake(sent_calls, entered, release)

    async def run_cancelled_a() -> ToolResultEnvelope:
        with cell_scope(
            context,
            cell=context.projection["assigned_cells"][0],
            observer=observers[0],
        ):
            get_cached_agent("chat-sentinel", object, {"k": "same"})
            return await invoke_chat(question, tasks_db)

    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(fake_create),
    ):
        cancelled = asyncio.create_task(run_cancelled_a())
        await asyncio.wait_for(entered.wait(), timeout=WAIT_TIMEOUT)
        biz_task = asyncio.create_task(invoke_chat(question, tasks_db))
        cancelled.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(cancelled, timeout=WAIT_TIMEOUT)
        assert_scopes_clean()
        (env_a, env_b), env_biz = await asyncio.wait_for(
            asyncio.gather(
                _run_arm_a_then_b(
                    context, tasks_db, question, (observers[1], observers[2])
                ),
                biz_task,
            ),
            timeout=WAIT_TIMEOUT,
        )
    return sent_calls, (env_a, env_b, env_biz)


async def _run_scoped_iso_probe(
    context: RunContext,
    cell: Row,
    probe: Mapping[str, Any],
) -> ToolResultEnvelope:
    kb: KeyBuilder = probe["kb"]
    tag: str = probe["tag"]
    with cell_scope(context, cell=cell, observer=probe["observer"]):
        probe["keys"][tag] = (
            kb.build_key((probe["question"],), {}),
            kb.build_inflight_key((probe["question"],), {}),
            kb.build_dedup_key((probe["question"],), {}),
        )
        probe["handles"][tag] = get_cached_agent(
            "shared-agent", object, {"agent": "chat"}
        )
        return await invoke_chat(probe["question"], probe["tasks_db"])


def _make_two_exp_fake(
    calls_seen: list[str], entered: asyncio.Event, release: asyncio.Event
) -> Callable[..., Any]:
    async def fake_create(**kwargs: Any) -> FakeChatCompletion:
        scope = current_cell_scope()
        tag = scope.experiment_id if scope is not None else "business"
        calls_seen.append(tag)
        if tag == "exp-iso-1":
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=WAIT_TIMEOUT)
        text = '["Follow up?"]' if is_follow_up_call(kwargs) else f"a-{tag}"
        return FakeChatCompletion(text, model="rep")

    return fake_create


async def _run_overlapping_pair(
    contexts: tuple[RunContext, RunContext],
    shared: Mapping[str, Any],
    entered: asyncio.Event,
    release: asyncio.Event,
) -> tuple[ToolResultEnvelope, ToolResultEnvelope]:
    t1 = asyncio.create_task(
        _run_scoped_iso_probe(
            contexts[0],
            contexts[0].projection["assigned_cells"][0],
            {**shared, "tag": "exp1", "observer": CellObserver()},
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), timeout=WAIT_TIMEOUT)
        env_2 = await asyncio.wait_for(
            _run_scoped_iso_probe(
                contexts[1],
                contexts[1].projection["assigned_cells"][0],
                {**shared, "tag": "exp2", "observer": CellObserver()},
            ),
            timeout=WAIT_TIMEOUT,
        )
    finally:
        release.set()
    env_1 = await asyncio.wait_for(t1, timeout=WAIT_TIMEOUT)
    return env_1, env_2


async def execute_two_exp_iso_probes(
    contexts: tuple[RunContext, RunContext],
    question: str,
    tasks_db: str,
    kb: KeyBuilder,
) -> dict[str, Any]:
    """Run two overlapping experiments plus warm business Chat probes."""
    entered, release = asyncio.Event(), asyncio.Event()
    calls_seen: list[str] = []
    shared: dict[str, Any] = {
        "kb": kb,
        "keys": {},
        "handles": {},
        "question": question,
        "tasks_db": tasks_db,
    }
    async with recording_outbound_runtime(
        config=ServerConfig(),
        resources=recording_openai_resources(
            _make_two_exp_fake(calls_seen, entered, release)
        ),
    ):
        clear_agent_registry()
        shared["handles"]["biz"] = get_cached_agent(
            "shared-agent", object, {"agent": "chat"}
        )
        biz_first = await invoke_chat(question, tasks_db)
        env_1, env_2 = await _run_overlapping_pair(
            contexts, shared, entered, release
        )
        before_repeat = len(calls_seen)
        biz_repeat = await invoke_chat(question, tasks_db)
        same_biz = (
            get_cached_agent("shared-agent", object, {"agent": "chat"})
            is shared["handles"]["biz"]
        )
        clear_agent_registry()

    return {
        "env_1": env_1,
        "env_2": env_2,
        "biz_first": biz_first,
        "biz_repeat": biz_repeat,
        "biz_cache_hit": len(calls_seen) == before_repeat,
        "same_biz_handle": same_biz,
        "keys": shared["keys"],
        "handles": shared["handles"],
    }
