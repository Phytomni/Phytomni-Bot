# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared types, constants, and blind label guards for C5 dialogue."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from . import recording as rec
from .recording import FORBIDDEN_PROJECTION_KEYS, fail, word_set

__all__ = [
    "AUTHORIZED_C5_TOOLS",
    "DialogueCellState",
    "BUSINESS_STATUSES",
    "RouteTurnResult",
    "EVENT_KINDS",
    "reject_label_keys",
    "FORBIDDEN_LABEL_KEYS",
    "FORBIDDEN_OVERRIDE_KEYS",
    "FUTURE_LEAK_KEYS",
    "ROUTE_OUTCOMES",
    "SCRIPT_STATUSES",
]

AUTHORIZED_C5_TOOLS: Final[frozenset[str]] = word_set(
    "ChatAgent KnowledgeAgent DataAgent ReviewAgent"
)
FORBIDDEN_OVERRIDE_KEYS: Final[frozenset[str]] = word_set(
    "api_base api_key base_url credentials endpoint headers model_url "
    "observation_mode override overrides provider secret token"
)
FORBIDDEN_LABEL_KEYS: Final[frozenset[str]] = FORBIDDEN_PROJECTION_KEYS | (
    word_set(
        "acceptable_alternatives accuracy agent_correct correct_agent "
        "correct_tool correctness dispatchable_correct expected_agent "
        "expected_agents expected_core_args expected_intent expected_route "
        "expected_tier expected_tool expected_tools f1 f1_score goal_achieved "
        "goal_success goal_verdict gold_agent gold_answer gold_label "
        "gold_tier gold_tool hit_rate label labels macro_f1 precision "
        "preferred_agent preferred_tool recall routing_correct routing_tier "
        "score tier tiers top1_accuracy unacceptable_tools verdict"
    )
)
FUTURE_LEAK_KEYS: Final[frozenset[str]] = word_set(
    "branch_prompts_in_input embed_branches_in_prompt embed_future_branches "
    "expose_future_branches future_branch_prompts future_branches "
    "future_turns hidden_labels hidden_state hidden_turns "
    "include_future_branches inject_future_turns inject_into_prompt "
    "next_turn_prompt prompt_append prompt_future_branches prompt_inject "
    "visible_future_turns"
)
SCRIPT_STATUSES: Final[tuple[str, ...]] = (
    "active",
    "completed",
    "paused_for_approval",
    "disconnected",
    "halted_ambiguous",
    "halted_uncovered",
    "halted_cap_reached",
    "halted_conflict",
    "halted_out_of_order",
    "halted_stopped",
)
BUSINESS_STATUSES: Final[tuple[str, ...]] = (
    "blocked",
    "cancelled",
    "failed",
    "not_started",
    "paused",
    "running",
    "succeeded",
    "timed_out",
    "unknown",
)
EVENT_KINDS: Final[tuple[str, ...]] = (
    "question",
    "new_question",
    "clarification_reply",
    "new_goal",
    "approval_action",
    "approval_supplement",
    "script_step",
    "stream_disconnect",
    "stream_resume",
)
ROUTE_OUTCOMES: Final[tuple[str, ...]] = (
    "direct_dispatched",
    "expert_dispatched",
    "consultation_advice",
    "clarification_requested",
    "incomplete_params",
    "out_of_scope_blocked",
    "restricted_refusal",
    "routing_error",
    "conflict_isolated",
    "out_of_order_rejected",
)


def _is_nonempty_leak(value: Any) -> bool:
    if value is None or value is False:
        return False
    if isinstance(value, (int, float)):
        return True
    return value not in ("", [], (), {})


def reject_label_keys(node: Any, path: str) -> None:
    """Fail closed if any ground-truth label or future-branch key appears."""
    stack: list[tuple[Any, str]] = [(node, path)]
    while stack:
        cur, loc = stack.pop()
        if isinstance(cur, Mapping):
            for raw_key, item in cur.items():
                low = str(raw_key).lower()
                if low in FORBIDDEN_LABEL_KEYS:
                    fail("forbidden_label_key", f"{loc}.{low}")
                if low in FORBIDDEN_OVERRIDE_KEYS:
                    fail("forbidden_override", f"{loc}.{low}")
                if low in FUTURE_LEAK_KEYS and _is_nonempty_leak(item):
                    fail("future_branch_leak", f"{loc}.{low}")
                stack.append((item, f"{loc}.<key>"))
        elif rec.is_sequence(cur):
            for idx, item in enumerate(cur):
                stack.append((item, f"{loc}[{idx}]"))


class _FrozenRowMapping(Mapping[str, Any]):
    """Read-only Row-compatible base exposing closed attribute access."""

    __slots__ = ("_row",)
    _ATTR_KEYS: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._row: Row = freeze_row(payload)

    def __getitem__(self, key: str) -> Any:
        return self._row[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._row)

    def __len__(self) -> int:
        return len(self._row)

    def __getattr__(self, name: str) -> Any:
        if name in self._ATTR_KEYS:
            return self._row[name]
        raise AttributeError(name)

    def to_row(self) -> Row:
        """Return the deeply frozen canonical Row snapshot."""
        return self._row


class RouteTurnResult(_FrozenRowMapping):
    """Frozen label-free Expert or direct routing outcome for one turn."""

    __slots__ = ()
    _ATTR_KEYS: ClassVar[frozenset[str]] = word_set(
        "authorized_for_execution business_status c8_intent_ref "
        "candidate_count candidate_set_digest candidate_tools cell_id "
        "conflict_isolated continued dispatched duplicate_ignored entry_mode "
        "execution_effect extra_sends goal_evidence_basis initial_unchanged "
        "intent missing_inputs no_run_reason out_of_order_rejected "
        "out_of_scope_sends params_valid routing_outcome script_status "
        "selected_agent summary_key supplements turn_id turn_record turn_seq "
        "turns"
    )
    if TYPE_CHECKING:
        cell_id: str
        turn_id: str
        turn_seq: int
        entry_mode: str
        candidate_count: int
        candidate_set_digest: str
        candidate_tools: tuple[str, ...]
        intent: str
        c8_intent_ref: str
        summary_key: str
        selected_agent: str | None
        routing_outcome: str
        params_valid: bool
        missing_inputs: tuple[str, ...]
        authorized_for_execution: bool
        dispatched: bool
        out_of_scope_sends: int
        execution_effect: str
        no_run_reason: str | None
        extra_sends: int
        duplicate_ignored: bool
        conflict_isolated: bool
        out_of_order_rejected: bool
        continued: bool
        turns: int
        supplements: int
        initial_unchanged: bool
        script_status: str
        business_status: str
        goal_evidence_basis: Row
        turn_record: Row | None


class DialogueCellState(_FrozenRowMapping):
    """Frozen multi-turn dialogue state returned by ``advance_turn``."""

    __slots__ = ()
    _ATTR_KEYS: ClassVar[frozenset[str]] = word_set(
        "active_run_id active_turn_id budget_remaining business_status "
        "candidate_count candidate_set_digest cell_id checkpoint_ref "
        "conflict_isolated continued duplicate_ignored experiment_id "
        "extra_sends goal_evidence_basis goal_id goal_lineage "
        "initial_input_digest initial_unchanged last_event_seq "
        "last_routing_outcome last_selected_agent latest_input_digest "
        "out_of_order_rejected out_of_scope_sends prior_goal_id "
        "recovered_from_checkpoint script_status stop_reason supplements "
        "turns"
    )
    if TYPE_CHECKING:
        cell_id: str
        experiment_id: str
        turns: int
        supplements: int
        initial_input_digest: str | None
        latest_input_digest: str | None
        initial_unchanged: bool
        candidate_count: int
        candidate_set_digest: str | None
        out_of_scope_sends: int
        extra_sends: int
        continued: bool
        duplicate_ignored: bool
        conflict_isolated: bool
        out_of_order_rejected: bool
        goal_id: str
        prior_goal_id: str | None
        goal_lineage: tuple[Row, ...]
        active_turn_id: str | None
        active_run_id: str | None
        checkpoint_ref: str | None
        recovered_from_checkpoint: bool
        script_status: str
        business_status: str
        goal_evidence_basis: Row
        stop_reason: str | None
        budget_remaining: Row
        last_event_seq: int
        last_routing_outcome: str | None
        last_selected_agent: str | None

    def with_routing(self, route_result: RouteTurnResult) -> DialogueCellState:
        """Attach label-free Expert routing facts onto this cell state."""
        if not isinstance(route_result, RouteTurnResult):
            fail("invalid_type", "route_result")
        if route_result.cell_id != self.cell_id:
            fail("cell_id_mismatch", "route_result.cell_id")
        merged = dict(self._row)
        merged["candidate_count"] = route_result.candidate_count
        merged["candidate_set_digest"] = route_result.candidate_set_digest
        merged["out_of_scope_sends"] = (
            self.out_of_scope_sends + route_result.out_of_scope_sends
        )
        merged["last_routing_outcome"] = route_result.routing_outcome
        merged["last_selected_agent"] = route_result.selected_agent
        return DialogueCellState(merged)
