# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline synthetic fixtures and fakes for C5 dialogue and Expert tests."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.experiments import Recorder, RunContext
from tests.support.c5_cases import FixedClock, make_budget_policy

__all__ = [
    "DialogueContextConfig",
    "DialogueTestExecutor",
    "bad_dialogue_engine_inputs",
    "build_dialogue_context",
    "build_dialogue_script",
    "make_expert_completion",
]


@dataclass(frozen=True, slots=True)
class DialogueContextConfig:
    """Configuration options for synthetic C5 dialogue test contexts."""

    experiment_id: str = "exp-dialogue-c5"
    cell_id: str = "cell-dlg-1"
    entry_mode: str = "expert_auto"
    turn_tool_cap: int = 3
    scenario_tool_cap: int = 6
    max_turns: int = 4
    script_rules: Row | None = None


def make_expert_completion(
    tool_name: str | None,
    arguments: Mapping[str, Any] | None = None,
    *,
    content: str | None = None,
) -> Callable[..., Awaitable[SimpleNamespace]]:
    """Build an injectable async OpenAI-shaped routing completion fake."""
    calls: list[SimpleNamespace] = []
    if tool_name is not None:
        calls.append(
            SimpleNamespace(
                function=SimpleNamespace(
                    name=tool_name,
                    arguments=json.dumps(dict(arguments or {})),
                )
            )
        )

    async def _complete(**_kwargs: Any) -> SimpleNamespace:
        message = SimpleNamespace(content=content, tool_calls=calls or None)
        return SimpleNamespace(
            model="route-model-synth",
            choices=[SimpleNamespace(message=message)],
        )

    return _complete


@dataclass
class DialogueTestExecutor:
    """Recording synthetic executor tracking downstream dispatches."""

    calls: list[Row] = field(default_factory=list)
    outcome: str = "succeeded"
    output_text: str = "Synthetic downstream answer."

    async def __call__(self, payload: Row, _context: RunContext) -> Row:
        """Record one downstream dispatch and return synthetic output."""
        self.calls.append(payload)
        return freeze_row(
            {
                "outcome": self.outcome,
                "output_text": self.output_text,
                "reported_model": "phyto-model-a",
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 6,
                    "cost_usd": 0.001,
                    "duration_ms": 15,
                    "tool_attempts_charged": 1,
                    "tool_attempts_pending": 0,
                    "model_calls": 1,
                    "has_unknown_usage": False,
                },
            }
        )


def build_dialogue_script(
    *,
    max_turns: int = 4,
    max_steps: int = 8,
    max_supplements_per_turn: int = 3,
    rules: tuple[Mapping[str, Any], ...] | None = None,
) -> Row:
    """Build a frozen predicate/priority dialogue script with visible rules."""
    default_rules: tuple[Mapping[str, Any], ...] = (
        {
            "rule_id": "rule-clarify-species",
            "priority": 1,
            "predicates": (
                {"field": "intent", "op": "equals", "value": "clarify"},
                {
                    "field": "missing_inputs",
                    "op": "contains",
                    "value": "gene_id",
                },
            ),
            "action": {
                "event_kind": "clarification_reply",
                "script_node_id": "node-clarify-gene",
                "content": "Use species_code osa and gene_id Os01g0100100.",
            },
        },
        {
            "rule_id": "rule-approval-supp",
            "priority": 2,
            "predicates": (
                {"field": "approval_pending", "op": "equals", "value": True},
                {"field": "a2ui_round", "op": "equals", "value": 0},
            ),
            "action": {
                "event_kind": "approval_supplement",
                "script_node_id": "node-approval-supp-1",
                "supplement": {"focus": "stomatal_conductance"},
            },
        },
    )
    return freeze_row(
        {
            "script_id": "script-dialogue-v1",
            "priority_order": "asc",
            "max_turns": max_turns,
            "max_steps": max_steps,
            "max_supplements_per_turn": max_supplements_per_turn,
            "rules": list(rules if rules is not None else default_rules),
        }
    )


def build_dialogue_context(
    executor: DialogueTestExecutor | None = None,
    *,
    config: DialogueContextConfig | None = None,
    recorder: Recorder | None = None,
) -> tuple[RunContext, Row, Recorder, DialogueTestExecutor]:
    """Build a validated synthetic RunContext and cell for Task 18 tests."""
    cfg = config or DialogueContextConfig()
    exec_obj = executor if executor is not None else DialogueTestExecutor()
    rec_inst = recorder if recorder is not None else Recorder()
    cell = freeze_row(
        {
            "cell_id": cfg.cell_id,
            "scenario_id": "sc-dlg-01",
            "replicate_id": "rep-1",
            "arm_id": "arm-dlg-a",
            "cohort_tier": "core",
            "sampling_rule_id": None,
            "seed_requested": None,
        }
    )
    profile = freeze_row(
        {
            "selected_agent": "chat",
            "workflow_profile": "chat-direct-v1",
            "workflow_version": "wf-chat-direct-v1",
            "model_profile": "model-profile-a",
            "requested_model": "model-profile-a",
            "bound_model": "phyto-model-a",
            "with_follow_up": False,
            "use_retrieval": False,
            "bypass_cache": True,
        }
    )
    projection = freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "projection_protocol_version": "c5-plan-v1",
            "experiment_id": cfg.experiment_id,
            "plan_digest": "a" * 64,
            "executor_repo": "bot",
            "batch_id": "batch-dlg-1",
            "assigned_cells": [cell],
            "arms": [
                {
                    "arm_id": "arm-dlg-a",
                    "requested_config": "cfg-dlg-v1",
                    "workflow_profile": "chat-direct-v1",
                    "model_profile": "model-profile-a",
                    "intervention_scope": "none",
                    "stage_key": None,
                    "evidence_mode": "none",
                    "execution_mode": "controlled_experiment",
                    "entry_mode": cfg.entry_mode,
                    "randomness_protocol": "natural_random",
                }
            ],
            "scenarios": [
                {
                    "scenario_id": "sc-dlg-01",
                    "question_id": "q-dlg-01",
                    "input_source_stratum": "independent",
                    "initial_goal_id": "goal-dlg-01",
                    "initial_goal_digest": "b" * 64,
                    "material_refs": [],
                    "script_digest": None,
                    "script_rules": cfg.script_rules,
                    "budget_policy": make_budget_policy(
                        turn_tool_cap=cfg.turn_tool_cap,
                        scenario_tool_cap=cfg.scenario_tool_cap,
                        max_turns=cfg.max_turns,
                    ),
                }
            ],
        }
    )
    ctx = RunContext(
        projection=projection,
        executor=exec_obj,
        recorder=rec_inst,
        clock=FixedClock(),
        allowed_profiles={"cfg-dlg-v1": profile},
        observation_mode="synthetic",
    )
    return ctx, cell, rec_inst, exec_obj


def bad_dialogue_engine_inputs(
    tight_cell: Row, active_cell: Row
) -> list[tuple[Any, Any]]:
    """Build invalid cell/event pairs that must fail closed in advance_turn."""
    return [
        ("not-a-cell", {}),
        (tight_cell, "not-an-event"),
        (
            freeze_row({"cell_id": "c1", "budget_policy": "bad"}),
            {"event_key": "e1", "event_seq": 1, "event_kind": "question"},
        ),
        (
            freeze_row(
                {"cell_id": "c1", "budget_policy": {"unit": "wrong_unit"}}
            ),
            {"event_key": "e1", "event_seq": 1, "event_kind": "question"},
        ),
        (
            tight_cell,
            {"event_key": "e1", "event_seq": 1, "event_kind": "unknown_kind"},
        ),
        (
            tight_cell,
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "approval_action",
                "decision": {"approved": True},
            },
        ),
        (
            tight_cell,
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "approval_supplement",
                "supplement": {"a": 1},
            },
        ),
        (
            tight_cell,
            {
                "event_key": "e1",
                "event_seq": 1,
                "event_kind": "stream_disconnect",
                "checkpoint_ref": "ckpt-1",
            },
        ),
        (
            active_cell,
            {
                "event_key": "e2",
                "event_seq": 2,
                "event_kind": "approval_action",
                "decision": "bad",
            },
        ),
        (
            active_cell,
            {
                "event_key": "e2",
                "event_seq": 2,
                "event_kind": "approval_supplement",
                "supplement": {},
            },
        ),
        (
            active_cell,
            {
                "event_key": "e2",
                "event_seq": 2,
                "event_kind": "script_step",
                "visible_content": "bad",
            },
        ),
    ]
