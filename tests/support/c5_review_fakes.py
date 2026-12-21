# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Offline synthetic fixtures and fake runtime drivers for C5 Review tests."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from mcp_server_phytomni.agents.shared.profiles import (
    current_controlled_hook,
    current_stage_role,
    current_work_unit,
)
from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    freeze_row,
)
from mcp_server_phytomni.experiments import (
    Recorder,
    RunContext,
    current_cell_scope,
)
from tests.support.c5_cases import FixedClock, make_budget_policy

__all__ = [
    "ReviewFakeDriver",
    "build_review_context",
    "build_review_multi_cell_context",
    "make_review_chat_response",
    "make_review_doc",
    "sha256_text",
]


def sha256_text(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_review_chat_response(
    content: str, *, model: str = "rev-m1"
) -> dict[str, Any]:
    """Build a minimal OpenAI-shaped completion dict for Review tests."""
    return {
        "id": "chatcmpl-review-fake",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        },
    }


def make_review_doc(chapter_no: int) -> dict[str, Any]:
    """Build one plant-domain evidence document for chapter ``chapter_no``."""
    return {
        "chunk_id": f"plant-ch-{chapter_no}",
        "title": f"Arabidopsis rice drought pathway chapter {chapter_no}",
        "content": (
            f"Arabidopsis and rice drought stress regulation evidence "
            f"supporting chapter {chapter_no} mechanisms."
        ),
        "doi": f"10.1000/plant.ch{chapter_no}",
    }


async def _noop_executor(_cell_input: Row, _ctx: RunContext) -> Row:
    """Satisfy RunContext.executor for direct Review cell_scope tests."""
    return freeze_row({"outcome": "succeeded"})


def build_review_multi_cell_context(
    cell_ids: Sequence[str],
    *,
    experiment_id: str = "exp-review-c5",
    execution_mode: str = "controlled_experiment",
    recorder: Recorder | None = None,
    role_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[RunContext, tuple[Row, ...], Recorder]:
    """Build a synthetic multi-cell RunContext sharing one Recorder."""
    rec_inst = recorder if recorder is not None else Recorder()
    profile: dict[str, Any] = {
        "selected_agent": "review",
        "workflow_profile": "review-deep-v1",
        "workflow_version": "wf-review-deep-v1",
        "model_profile": "model-profile-a",
        "requested_model": "model-profile-a",
        "bound_model": "phyto-model-a",
        "with_follow_up": True,
        "use_retrieval": True,
        "bypass_cache": True,
    }
    if role_overrides:
        profile["roles"] = {k: dict(v) for k, v in role_overrides.items()}
    cells = tuple(
        freeze_row(
            {
                "cell_id": cid,
                "scenario_id": "sc-review-01",
                "replicate_id": f"rep-{idx}",
                "arm_id": "arm-review-a",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": None,
            }
        )
        for idx, cid in enumerate(cell_ids, start=1)
    )
    projection = freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "projection_protocol_version": "c5-plan-v1",
            "experiment_id": experiment_id,
            "plan_digest": "a" * 64,
            "executor_repo": "bot",
            "batch_id": "batch-review-1",
            "assigned_cells": list(cells),
            "arms": [
                {
                    "arm_id": "arm-review-a",
                    "requested_config": "cfg-review-v1",
                    "workflow_profile": "review-deep-v1",
                    "model_profile": "model-profile-a",
                    "intervention_scope": "full_workflow",
                    "stage_key": None,
                    "evidence_mode": "matched_retrieval_autonomous",
                    "execution_mode": execution_mode,
                    "entry_mode": "direct_agent",
                    "randomness_protocol": "natural_random",
                }
            ],
            "scenarios": [
                {
                    "scenario_id": "sc-review-01",
                    "question_id": "q-review-01",
                    "input_source_stratum": "independent",
                    "initial_goal_id": "goal-review-01",
                    "initial_goal_digest": "b" * 64,
                    "material_refs": [],
                    "script_digest": None,
                    "script_rules": None,
                    "budget_policy": make_budget_policy(),
                }
            ],
        }
    )
    ctx = RunContext(
        projection=projection,
        executor=_noop_executor,
        recorder=rec_inst,
        clock=FixedClock(),
        allowed_profiles={"cfg-review-v1": freeze_row(profile)},
        observation_mode="synthetic",
    )
    return ctx, cells, rec_inst


def build_review_context(
    *,
    experiment_id: str = "exp-review-c5",
    cell_id: str = "cell-rev-1",
    execution_mode: str = "controlled_experiment",
    recorder: Recorder | None = None,
    role_overrides: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[RunContext, Row, Recorder]:
    """Build a validated synthetic RunContext and cell for Review C5 tests."""
    ctx, cells, rec_inst = build_review_multi_cell_context(
        (cell_id,),
        experiment_id=experiment_id,
        execution_mode=execution_mode,
        recorder=recorder,
        role_overrides=role_overrides,
    )
    return ctx, cells[0], rec_inst


class _FakeKnowledgeState(TypedDict, total=False):
    """Minimal compiled state for the fake Review Knowledge subgraph."""

    user_query: str
    retrieved_docs: list[dict[str, Any]]
    retrieval_outcome: str
    final_response: dict[str, Any]


class _FakeChatState(TypedDict, total=False):
    """Minimal compiled state for the fake Review Chat subgraph."""

    user_query: str
    chat_kwargs: dict[str, Any]
    response: dict[str, Any]


@dataclass
class ReviewFakeDriver:
    """Deterministic out-of-order Review fake with context & call counters."""

    dimensions: tuple[str, ...] = (
        "Drought signaling in Arabidopsis",
        "Rice stomatal closure regulation",
        "ABA receptor crosstalk mechanisms",
        "Root hydraulic conductivity adaptation",
    )
    fail_revise_chapters: frozenset[int] = frozenset({2})
    empty_after_retry_chapters: frozenset[int] = frozenset({2})
    completion_order: tuple[int, ...] = (4, 2, 1, 3)
    observed_contexts: list[dict[str, Any]] = field(default_factory=list)
    call_counts: dict[str, int] = field(
        default_factory=lambda: {
            "plan": 0,
            "evidence": 0,
            "draft": 0,
            "critique": 0,
            "revise": 0,
            "revise_attempts": 0,
            "summary": 0,
            "follow_up": 0,
        }
    )
    summary_outputs: list[str] = field(default_factory=list)

    def _capture_ctx(
        self, label: str, extra: Mapping[str, Any] | None = None
    ) -> None:
        scope = current_cell_scope()
        role = current_stage_role()
        unit = current_work_unit()
        entry: dict[str, Any] = {
            "label": label,
            "cell_id": scope.cell_id if scope is not None else None,
            "stage_role": role,
            "stage_id": unit.get("stage_id") if unit is not None else None,
            "work_unit_id": (
                unit.get("work_unit_id") if unit is not None else None
            ),
            "unit_index": unit.get("unit_index") if unit is not None else None,
        }
        if extra:
            entry.update(extra)
        self.observed_contexts.append(entry)

    def _delay_for_chapter(self, chapter_no: int) -> float:
        try:
            rank = self.completion_order.index(chapter_no)
        except ValueError:
            rank = chapter_no
        return 0.005 * rank

    def build_knowledge_app(self) -> Any:
        """Build a compiled fake Knowledge graph with out-of-order timing."""

        async def _retrieve(state: _FakeKnowledgeState) -> dict[str, Any]:
            query = str(state.get("user_query") or "")
            chapter_no = 1
            for idx, dim in enumerate(self.dimensions, start=1):
                if dim.lower() in query.lower():
                    chapter_no = idx
                    break
            await asyncio.sleep(self._delay_for_chapter(chapter_no))
            self.call_counts["evidence"] += 1
            self._capture_ctx("evidence", {"chapter_no": chapter_no})
            return {
                "retrieved_docs": [make_review_doc(chapter_no)],
                "retrieval_outcome": "complete",
                "final_response": {},
            }

        wf: StateGraph = StateGraph(_FakeKnowledgeState)
        wf.add_node("retrieve", _retrieve)
        wf.add_edge(START, "retrieve")
        wf.add_edge("retrieve", END)
        return wf.compile()

    def build_chat_app(self) -> Any:
        """Build a compiled fake Chat graph routing by active stage/prompt."""

        async def _chat(state: _FakeChatState) -> dict[str, Any]:
            role = current_stage_role()
            query = str(state.get("user_query") or "")
            if role == ("plan", "planner") or (
                role is None and "Research_dimensions" in query
            ):
                return await self._handle_plan()
            if role == ("draft", "drafter"):
                return await self._handle_draft(query)
            if role == ("critique", "critic"):
                return await self._handle_critique(query)
            if role == ("summary", "synthesizer"):
                return await self._handle_summary()
            if role == ("follow_up", "follow_up_generator"):
                return await self._handle_follow_up()
            return await self._fallback_chat_dispatch(query)

        wf: StateGraph = StateGraph(_FakeChatState)
        wf.add_node("generate", _chat)
        wf.add_edge(START, "generate")
        wf.add_edge("generate", END)
        return wf.compile()

    async def _handle_plan(self) -> dict[str, Any]:
        self.call_counts["plan"] += 1
        self._capture_ctx("plan")
        dims = ", ".join(f'"{d}"' for d in self.dimensions)
        payload = (
            '{"Research_dimensions": ['
            f"{dims}"
            '], "thesis": "Plant drought adaptation", '
            '"in_scope": "Arabidopsis and rice", "out_of_scope": "Animals"}'
        )
        return {"response": make_review_chat_response(payload)}

    def _chapter_from_query(self, query: str) -> int:
        for idx in range(1, len(self.dimensions) + 1):
            if (
                f"Original draft for chapter {idx}" in query
                or f"supporting chapter {idx} mechanisms." in query
            ):
                return idx
        for idx, dim in enumerate(self.dimensions, start=1):
            if dim in query:
                return idx
        return 1

    async def _handle_draft(self, query: str) -> dict[str, Any]:
        chapter_no = self._chapter_from_query(query)
        await asyncio.sleep(self._delay_for_chapter(chapter_no))
        self.call_counts["draft"] += 1
        self._capture_ctx("draft", {"chapter_no": chapter_no})
        return {
            "response": make_review_chat_response(
                f"Original draft for chapter {chapter_no} [document 001]."
            )
        }

    async def _handle_critique(self, query: str) -> dict[str, Any]:
        chapter_no = self._chapter_from_query(query)
        await asyncio.sleep(self._delay_for_chapter(chapter_no))
        self.call_counts["critique"] += 1
        self._capture_ctx("critique", {"chapter_no": chapter_no})
        return {
            "response": make_review_chat_response(
                '{"has_critical_gaps": false, "off_topic": false, '
                '"search_queries": []}'
            )
        }

    async def _handle_summary(self) -> dict[str, Any]:
        self.call_counts["summary"] += 1
        round_no = self.call_counts["summary"]
        self._capture_ctx("summary", {"summary_round": round_no})
        body = (
            f"# Plant Drought Review (v{round_no})\n\n"
            f"Synthesized findings across {len(self.dimensions)} chapters "
            "[document 001]."
        )
        self.summary_outputs.append(body)
        return {"response": make_review_chat_response(body)}

    async def _handle_follow_up(self) -> dict[str, Any]:
        self.call_counts["follow_up"] += 1
        self._capture_ctx("follow_up")
        return {
            "response": make_review_chat_response(
                '["How do ABA receptors coordinate root hydraulic changes?"]'
            )
        }

    async def _fallback_chat_dispatch(self, query: str) -> dict[str, Any]:
        """Fallback routing when running ordinary Review without C5 hook."""
        if "Sub-section 1" in query:
            return await self._handle_summary()
        if "follow_up" in query.lower() or "Synthesized findings" in query:
            return await self._handle_follow_up()
        if "Original draft for chapter" in query:
            return await self._handle_critique(query)
        if any(dim in query for dim in self.dimensions):
            return await self._handle_draft(query)
        return await self._handle_plan()

    def make_feedback_rag(
        self,
    ) -> Callable[..., Awaitable[dict[str, Any]]]:
        """Return async ``_feedback_rag`` double simulating retry/fallback."""

        async def _fake_feedback_rag(
            _agent: Any,
            subtopic_idx: int,
            draft_content: str,
            review_content: str,
            raw_doc_list: Sequence[Mapping[str, Any]],
            **scope_options: Any,
        ) -> dict[str, Any]:
            del draft_content, review_content, raw_doc_list, scope_options
            chapter_no = subtopic_idx + 1
            await asyncio.sleep(self._delay_for_chapter(chapter_no))
            self.call_counts["revise"] += 1
            self.call_counts["revise_attempts"] += 1
            self._capture_ctx("revise", {"chapter_no": chapter_no})
            if chapter_no in self.fail_revise_chapters:
                # Simulate retry that still yields empty revision via real hook
                self.call_counts["revise_attempts"] += 1
                hook = current_controlled_hook()
                if hook is not None:
                    for _ in range(2):
                        hook.record_attempt(
                            {
                                "outcome": "failed",
                                "call_category": "model",
                                "error_code": "revision_empty_after_retry",
                                "prompt_tokens": 12,
                                "duration_ms": 15,
                            }
                        )
                if chapter_no in self.empty_after_retry_chapters:
                    return {"revised_content": "", "add_doc_list": []}
                raise RuntimeError(f"revision failed for chapter {chapter_no}")
            return {
                "revised_content": (
                    f"Revised chapter {chapter_no} [document 001]."
                ),
                "add_doc_list": [],
            }

        return _fake_feedback_rag
