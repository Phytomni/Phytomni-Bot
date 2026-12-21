# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Thread-safe in-memory storage for C5 intervention bindings and replays.

Keeps intervention bindings, ``local_replay`` artifacts, ``downstream_replay``
artifacts, and independent replay budget ledgers strictly separated from
source executions and planned scenario tables.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, NoReturn

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    Rows,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
)

__all__ = ["BudgetCaps", "InterventionRegistry"]

type _FailFn = Callable[[str, str], NoReturn]
type _WritableFn = Callable[[str | None], None]


@dataclass(frozen=True, slots=True)
class BudgetCaps:
    """Frozen ceiling values for one independent replay budget."""

    max_units: int
    max_tool_calls: int
    max_cost_usd: float | None = None


@dataclass(slots=True)
class _ReplayBudgetBucket:
    """Mutable spend counters for one independent replay budget."""

    caps: BudgetCaps
    units_spent: int = 0
    tool_calls_spent: int = 0
    cost_usd_spent: float = 0.0


def _canonical_eq(left: Any, right: Any, path: str, fail_fn: _FailFn) -> bool:
    try:
        return canonical_json_bytes(thaw_row(left)) == canonical_json_bytes(
            thaw_row(right)
        )
    except (CanonicalJsonError, TypeError):
        return fail_fn("invalid_format", path)


def _req_non_neg_int(val: Any, path: str, fail_fn: _FailFn) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        return fail_fn("invalid_type", path)
    if val < 0:
        return fail_fn("invalid_value", path)
    return val


def _req_non_neg_float(val: Any, path: str, fail_fn: _FailFn) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return fail_fn("invalid_type", path)
    num = float(val)
    if not math.isfinite(num) or num < 0.0:
        return fail_fn("invalid_value", path)
    return num


@dataclass(slots=True)
class _ReplayState:
    """Internal mutable tables owned by ``InterventionRegistry``."""

    bindings: dict[str, Rows] = field(default_factory=dict)
    local_replays: list[Row] = field(default_factory=list)
    downstream_replays: list[Row] = field(default_factory=list)
    replay_by_id: dict[str, Row] = field(default_factory=dict)
    replay_seq: dict[tuple[str, str], int] = field(default_factory=dict)
    budgets: dict[str, _ReplayBudgetBucket] = field(default_factory=dict)


class InterventionRegistry:
    """Strict separated store for bindings, stage replays, and budgets."""

    def __init__(
        self,
        *,
        fail_fn: _FailFn,
        require_writable: _WritableFn | None = None,
    ) -> None:
        self._fail = fail_fn
        self._require_writable = require_writable
        self._lock = threading.RLock()
        self._st = _ReplayState()

    def check_writable(self, stage_key: str | None = None) -> None:
        """Enforce formal/exploratory/business write permissions."""
        if self._require_writable is not None:
            self._require_writable(stage_key)

    def _validate_caps(self, caps: BudgetCaps) -> BudgetCaps:
        max_u = _req_non_neg_int(
            caps.max_units,
            "section.replay_budget.max_unit_executions",
            self._fail,
        )
        max_t = _req_non_neg_int(
            caps.max_tool_calls,
            "section.replay_budget.max_tool_calls",
            self._fail,
        )
        max_c = (
            None
            if caps.max_cost_usd is None
            else _req_non_neg_float(
                caps.max_cost_usd,
                "section.replay_budget.max_cost_usd",
                self._fail,
            )
        )
        return BudgetCaps(max_u, max_t, max_c)

    def _get_or_create_bucket(
        self, budget_id: str, caps: BudgetCaps
    ) -> _ReplayBudgetBucket:
        clean_caps = self._validate_caps(caps)
        bucket = self._st.budgets.get(budget_id)
        if bucket is None:
            bucket = _ReplayBudgetBucket(caps=clean_caps)
            self._st.budgets[budget_id] = bucket
        elif bucket.caps != clean_caps:
            self._fail("key_conflict", "section.replay_budget")
        return bucket

    def record_bindings(self, bindings: Rows) -> Rows:
        """Store validated intervention bindings for one cell idempotently."""
        self.check_writable()
        if not isinstance(bindings, (tuple, list)) or not bindings:
            self._fail("invalid_type", "intervention.bindings")
        cell_ids: set[str] = set()
        frozen_list: list[Row] = []
        for idx, row in enumerate(bindings):
            if not isinstance(row, Mapping):
                self._fail("invalid_type", f"intervention.bindings[{idx}]")
            cid = row.get("cell_id")
            if not isinstance(cid, str) or not cid:
                self._fail(
                    "invalid_value", f"intervention.bindings[{idx}].cell_id"
                )
            cell_ids.add(cid)
            frozen_list.append(freeze_row(row))
        if len(cell_ids) != 1:
            self._fail("invalid_value", "intervention.bindings.cell_id")
        frozen = tuple(frozen_list)
        cell_id = next(iter(cell_ids))
        with self._lock:
            existing = self._st.bindings.get(cell_id)
            if existing is not None:
                if not _canonical_eq(
                    existing, frozen, "intervention.bindings", self._fail
                ):
                    self._fail("key_conflict", "intervention.bindings")
                return existing
            self._st.bindings[cell_id] = frozen
            return frozen

    def bindings_for(self, cell_id: str | None = None) -> Rows:
        """Return frozen bindings for ``cell_id`` or all bound cells."""
        with self._lock:
            if cell_id is not None:
                return self._st.bindings.get(cell_id, ())
            out: list[Row] = []
            for key in sorted(self._st.bindings):
                out.extend(self._st.bindings[key])
            return tuple(out)

    def next_replay_seq(
        self,
        source_run_id: str,
        section_id: str,
        *,
        stage_key: str | None = None,
    ) -> int:
        """Allocate the next 1-based replay sequence for a source/section."""
        self.check_writable(stage_key)
        key = (source_run_id, section_id)
        with self._lock:
            nxt = self._st.replay_seq.get(key, 0) + 1
            self._st.replay_seq[key] = nxt
            return nxt

    def budget_snapshot(self, budget_id: str, caps: BudgetCaps) -> Row:
        """Return current spend counters for ``budget_id`` without mutating."""
        clean = self._validate_caps(caps)
        with self._lock:
            bucket = self._st.budgets.get(budget_id)
            if bucket is None:
                return self._budget_row(
                    budget_id, _ReplayBudgetBucket(caps=clean)
                )
            if bucket.caps != clean:
                self._fail("key_conflict", "section.replay_budget")
            return self._budget_row(budget_id, bucket)

    def reserve_replay_unit(
        self,
        budget_id: str,
        caps: BudgetCaps,
        *,
        stage_key: str | None = None,
    ) -> Row:
        """Atomically reserve one unit execution in an independent budget."""
        self.check_writable(stage_key)
        with self._lock:
            bucket = self._get_or_create_bucket(budget_id, caps)
            c = bucket.caps
            over_cost = (
                c.max_cost_usd is not None
                and bucket.cost_usd_spent > c.max_cost_usd
            )
            if (
                bucket.units_spent + 1 > c.max_units
                or bucket.tool_calls_spent > c.max_tool_calls
                or over_cost
            ):
                self._fail("replay_budget_exhausted", "section.replay_budget")
            bucket.units_spent += 1
            return self._budget_row(budget_id, bucket)

    def debit_replay_tools(
        self,
        budget_id: str,
        caps: BudgetCaps,
        *,
        tool_calls: int,
        cost_usd: float = 0.0,
    ) -> Row:
        """Record actual replay tool/cost spend first, then enforce caps."""
        self.check_writable()
        clean_tools = _req_non_neg_int(
            tool_calls, "executor.tool_calls", self._fail
        )
        clean_cost = _req_non_neg_float(
            cost_usd, "executor.cost_usd", self._fail
        )
        with self._lock:
            bucket = self._get_or_create_bucket(budget_id, caps)
            bucket.tool_calls_spent += clean_tools
            bucket.cost_usd_spent += clean_cost
            c = bucket.caps
            if bucket.tool_calls_spent > c.max_tool_calls or (
                c.max_cost_usd is not None
                and bucket.cost_usd_spent > c.max_cost_usd
            ):
                self._fail("replay_budget_exceeded", "section.replay_budget")
            return self._budget_row(budget_id, bucket)

    @staticmethod
    def _budget_row(budget_id: str, bucket: _ReplayBudgetBucket) -> Row:
        c = bucket.caps
        rem_cost = (
            None
            if c.max_cost_usd is None
            else max(0.0, round(c.max_cost_usd - bucket.cost_usd_spent, 9))
        )
        return freeze_row(
            {
                "budget_id": budget_id,
                "independent_of_source": True,
                "max_unit_executions": c.max_units,
                "max_tool_calls": c.max_tool_calls,
                "max_cost_usd": c.max_cost_usd,
                "units_debited": bucket.units_spent,
                "tool_calls_debited": bucket.tool_calls_spent,
                "cost_usd_debited": round(bucket.cost_usd_spent, 9),
                "remaining_unit_executions": max(
                    0, c.max_units - bucket.units_spent
                ),
                "remaining_tool_calls": max(
                    0, c.max_tool_calls - bucket.tool_calls_spent
                ),
                "remaining_cost_usd": rem_cost,
            }
        )

    def record_replay(self, replay: Row) -> Row:
        """Persist one replay record in its segregated replay bucket."""
        if not isinstance(replay, Mapping):
            self._fail("invalid_type", "replay")
        raw_stage = replay.get("target_stage_key")
        self.check_writable(raw_stage if isinstance(raw_stage, str) else None)
        kind = replay.get("replay_kind")
        if kind not in ("local_replay", "downstream_replay"):
            self._fail("invalid_value", "replay.replay_kind")
        delta = replay.get("independent_sample_delta")
        if (
            replay.get("adds_independent_sample") is not False
            or isinstance(delta, bool)
            or not isinstance(delta, int)
            or delta != 0
        ):
            self._fail("replay_cannot_add_sample", "replay")
        replay_id = replay.get("replay_id")
        if not isinstance(replay_id, str) or not replay_id:
            self._fail("invalid_id", "replay.replay_id")
        frozen = freeze_row(replay)
        with self._lock:
            existing = self._st.replay_by_id.get(replay_id)
            if existing is not None:
                if not _canonical_eq(
                    existing, frozen, "replay.replay_id", self._fail
                ):
                    self._fail("key_conflict", "replay.replay_id")
                return existing
            self._st.replay_by_id[replay_id] = frozen
            if kind == "local_replay":
                self._st.local_replays.append(frozen)
            else:
                self._st.downstream_replays.append(frozen)
            return frozen

    def replays(
        self,
        *,
        replay_kind: str | None = None,
        cell_id: str | None = None,
    ) -> Rows:
        """Return segregated local or downstream replay records."""
        if replay_kind is not None and replay_kind not in (
            "local_replay",
            "downstream_replay",
        ):
            self._fail("invalid_value", "replay.replay_kind")
        with self._lock:
            if replay_kind == "local_replay":
                items = list(self._st.local_replays)
            elif replay_kind == "downstream_replay":
                items = list(self._st.downstream_replays)
            else:
                items = [
                    *self._st.local_replays,
                    *self._st.downstream_replays,
                ]
            if cell_id is not None:
                items = [r for r in items if str(r.get("cell_id")) == cell_id]
            return tuple(items)
