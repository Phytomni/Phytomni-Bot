# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared state, ContextVars, and checkpointer guards for C5 Review hooks."""

from __future__ import annotations

import hashlib
import re
import sqlite3
import threading
import weakref
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from contextlib import asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from ...runtime.checkpoint_backend import resolve_checkpoints_db_path
from ...runtime.task_manager import resolve_tasks_db_path
from ..shared.profiles import (
    REVIEW_STAGE_ROLES,
    ControlledExecutionHook,
    current_controlled_hook,
    stage_role_scope,
    work_unit_scope,
)

__all__ = [
    "REVIEW_DELIVERY_RULE",
    "REVIEW_STAGE_ORDER",
    "REVIEW_STAGE_ROLES",
    "ReviewRunTracker",
    "ReviewUnitContext",
    "UnitAttemptRecord",
    "active_hook_and_tracker",
    "auto_approve_active",
    "auto_approve_resume_scope",
    "current_review_checkpointer",
    "current_review_checkpointer_binding",
    "current_review_unit_context",
    "failed_none_payload",
    "review_chat_stage_context",
    "review_checkpointer_scope",
    "review_subcall_role_scope",
    "review_unit_scope",
    "safe_reason",
    "select_failed_none_output",
    "select_succeeded_output",
    "sha256_text",
    "tracker_for",
    "verify_isolated_persistent_checkpointer",
]

REVIEW_DELIVERY_RULE: Final[str] = "frozen_review_delivery_v1"
REVIEW_STAGE_ORDER: Final[dict[str, int]] = {
    "plan": 1,
    "evidence": 2,
    "draft": 3,
    "critique": 4,
    "revise": 5,
    "summary": 6,
    "approve": 7,
    "follow_up": 8,
}
_PENDING_POST_ROLES: Final[dict[str, tuple[str, str]]] = {
    "plan_query_post_node": ("plan", "planner"),
    "summary_post_node": ("summary", "synthesizer"),
    "follow_up_post_node": ("follow_up", "follow_up_generator"),
}
_SAFE_REASON_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9._:-]{1,64}$"
)


@dataclass(frozen=True, slots=True)
class ReviewUnitContext:
    """Task-local Review stage, role, and chapter-unit context."""

    stage_id: str | None
    stage_key: str
    role_key: str
    work_unit_id: str | None
    unit_index: int | None


_FAILED_ATTEMPT_STATUSES: Final[frozenset[str]] = frozenset(
    {"failed", "error", "timed_out", "cancelled"}
)
_COST_ACCUM_KEYS: Final[tuple[str, ...]] = (
    "prompt_tokens",
    "completion_tokens",
    "duration_ms",
)


@dataclass(slots=True)
class _AttemptCounters:
    """Separate sub-call and worker attempt/failure counters."""

    subcall_count: int = 0
    subcall_failures: int = 0
    worker_attempts: int = 0
    worker_failures: int = 0


@dataclass(slots=True)
class UnitAttemptRecord:
    """Mutable per-unit attempt, failure, and cost accumulator."""

    attempt_count: int = 0
    last_failed: bool = False
    error_code: str | None = None
    failure_cost: dict[str, Any] = field(default_factory=dict)
    counters: _AttemptCounters = field(default_factory=_AttemptCounters)

    def _sync_attempt_count(self) -> None:
        self.attempt_count = max(
            self.attempt_count,
            self.counters.worker_attempts,
            self.counters.subcall_count,
        )

    def _sync_failed_attempts(self) -> None:
        self.failure_cost["failed_attempts"] = max(
            int(self.failure_cost.get("failed_attempts", 0)),
            self.counters.worker_failures,
            self.counters.subcall_failures,
        )

    def note_subcall_attempt(self, payload: Mapping[str, Any]) -> None:
        """Fold one sanitized underlying sub-call attempt into this unit."""
        self.counters.subcall_count += 1
        self._sync_attempt_count()
        status = str(
            payload.get("outcome") or payload.get("status") or ""
        ).lower()
        if status not in _FAILED_ATTEMPT_STATUSES:
            return
        self.counters.subcall_failures += 1
        self._sync_failed_attempts()
        if payload.get("call_category") in (None, "model"):
            self.failure_cost["model_calls"] = (
                int(self.failure_cost.get("model_calls", 0)) + 1
            )
        for key in _COST_ACCUM_KEYS:
            val = payload.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
                self.failure_cost[key] = (
                    int(self.failure_cost.get(key, 0)) + val
                )
        raw_err = payload.get("error_code")
        if raw_err is not None and not self.error_code:
            self.error_code = safe_reason(raw_err, "subcall_failed")

    def note_worker_outcome(
        self,
        *,
        succeeded: bool,
        error_code: str | None,
        default_error: str,
    ) -> None:
        """Record one worker-level attempt outcome without double-counting."""
        self.counters.worker_attempts += 1
        self._sync_attempt_count()
        if succeeded:
            self.last_failed = False
            return
        self.last_failed = True
        self.counters.worker_failures += 1
        if error_code is not None:
            self.error_code = safe_reason(error_code, default_error)
        self._sync_failed_attempts()


@dataclass(slots=True)
class _StageRegistry:
    seq: dict[str, int] = field(default_factory=dict)
    active_id: dict[str, str] = field(default_factory=dict)
    summary_ids: list[str] = field(default_factory=list)
    last_summary_digest: str | None = None


@dataclass(slots=True)
class _UnitRegistry:
    expected: dict[str, dict[int, str]] = field(default_factory=dict)
    drafts: dict[int, tuple[str, str | None]] = field(default_factory=dict)
    attempts: dict[tuple[str, int], UnitAttemptRecord] = field(
        default_factory=dict
    )


def _build_stage_unit_entries(
    stage_key: str,
    seq: int,
    units: Sequence[Mapping[str, Any]],
) -> tuple[tuple[dict[str, Any], ...], dict[int, str]]:
    built: list[dict[str, Any]] = []
    unit_map: dict[int, str] = {}
    for spec in units:
        uindex = int(spec["unit_index"])
        uid = str(spec.get("work_unit_id") or f"wu-{stage_key}-{seq}-{uindex}")
        entry: dict[str, Any] = {"work_unit_id": uid, "unit_index": uindex}
        for opt_key in (
            "role_key",
            "unit_label",
            "expected_source_unit_id",
            "input_digest",
        ):
            if spec.get(opt_key) is not None:
                entry[opt_key] = spec[opt_key]
        built.append(entry)
        unit_map[uindex] = uid
    return tuple(built), unit_map


@dataclass(slots=True)
class _ApprovalSupplementState:
    initial_input_digest: str | None = None
    supplement_digests: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ReviewRunTracker:
    """Per-hook tracker spanning Review fan-out, reduce, and pause/resume."""

    lock: threading.RLock = field(default_factory=threading.RLock)
    _stages: _StageRegistry = field(default_factory=_StageRegistry)
    _units: _UnitRegistry = field(default_factory=_UnitRegistry)
    _supplements: _ApprovalSupplementState = field(
        default_factory=_ApprovalSupplementState
    )
    last_rejection_reason: str | None = None
    paused_rounds: set[tuple[str | None, int]] = field(default_factory=set)

    @property
    def supplement_digests(self) -> list[str]:
        """Return ordered substantive approval supplement digests."""
        return self._supplements.supplement_digests

    @property
    def initial_input_digest(self) -> str | None:
        """Return immutable initial input digest recorded on first approval."""
        return self._supplements.initial_input_digest

    @initial_input_digest.setter
    def initial_input_digest(self, value: str) -> None:
        if self._supplements.initial_input_digest is None:
            self._supplements.initial_input_digest = value

    @property
    def stage_seq(self) -> dict[str, int]:
        """Return per-stage entry counters."""
        return self._stages.seq

    @property
    def active_stage_id(self) -> dict[str, str]:
        """Return latest allocated stage ID per logical stage key."""
        return self._stages.active_id

    @property
    def summary_stage_ids(self) -> list[str]:
        """Return ordered summary stage instance IDs across re-entries."""
        return self._stages.summary_ids

    @property
    def last_summary_digest(self) -> str | None:
        """Return the output digest of the most recently recorded summary."""
        return self._stages.last_summary_digest

    @last_summary_digest.setter
    def last_summary_digest(self, value: str | None) -> None:
        self._stages.last_summary_digest = value

    def hydrate_from_hook(self, hook: ControlledExecutionHook) -> None:
        """Hydrate stage sequence and prior outputs across resume scopes."""
        existing = hook.read_stage_instances(None)
        if not existing:
            return
        with self.lock:
            for st in existing:
                s_key = str(st["stage_key"])
                s_id = str(st["stage_id"])
                s_seq = int(st.get("stage_entry_seq", 1))
                self._stages.seq[s_key] = max(
                    self._stages.seq.get(s_key, 0), s_seq
                )
                self._stages.active_id[s_key] = s_id
                exp_ids = st.get("expected_unit_ids") or ()
                unit_map = {
                    idx + 1: str(uid) for idx, uid in enumerate(exp_ids)
                }
                self._units.expected[s_id] = unit_map
                self._hydrate_stage_outputs(hook, s_key, s_id, unit_map)

    def _hydrate_stage_outputs(
        self,
        hook: ControlledExecutionHook,
        s_key: str,
        s_id: str,
        unit_map: Mapping[int, str],
    ) -> None:
        if s_key == "summary":
            if s_id not in self._stages.summary_ids:
                self._stages.summary_ids.append(s_id)
            sel = hook.read_selected_outputs(s_id)
            if 1 in sel and sel[1].get("selected_output_digest"):
                self._stages.last_summary_digest = str(
                    sel[1]["selected_output_digest"]
                )
        elif s_key == "approve":
            sel = hook.read_selected_outputs(s_id)
            if 1 in sel:
                self._hydrate_approve_output(sel[1])
        elif s_key == "draft":
            sel = hook.read_selected_outputs(s_id)
            for uindex, uid in unit_map.items():
                dig = (
                    str(sel[uindex]["selected_output_digest"])
                    if uindex in sel
                    and sel[uindex].get("selected_output_digest")
                    else None
                )
                self._units.drafts[uindex] = (uid, dig)

    def _hydrate_approve_output(self, selected: Mapping[str, Any]) -> None:
        if selected.get("rejection_reason"):
            self.last_rejection_reason = str(selected["rejection_reason"])
        if (
            selected.get("material_digest")
            and self._supplements.initial_input_digest is None
        ):
            self._supplements.initial_input_digest = str(
                selected["material_digest"]
            )
        versions = selected.get("versions") or ()
        for ver in versions:
            if (
                isinstance(ver, Mapping)
                and ver.get("kind") == "approval"
                and str(ver.get("version_id", "")).startswith("ver-supp-")
                and ver.get("output_digest")
            ):
                self._supplements.supplement_digests.append(
                    str(ver["output_digest"])
                )

    @property
    def expected_units(self) -> dict[str, dict[int, str]]:
        """Return frozen unit_index -> work_unit_id maps by stage ID."""
        return self._units.expected

    @property
    def draft_units(self) -> dict[int, tuple[str, str | None]]:
        """Return draft unit_id and digest by 1-based chapter index."""
        return self._units.drafts

    @property
    def unit_attempts(self) -> dict[tuple[str, int], UnitAttemptRecord]:
        """Return per-(stage_id, unit_index) attempt and cost records."""
        return self._units.attempts

    def allocate_stage(
        self,
        hook: ControlledExecutionHook,
        stage_key: str,
        units: Sequence[Mapping[str, Any]],
        *,
        prior_stage_id: str | None = None,
        reentry_reason: str | None = None,
    ) -> str:
        """Allocate a distinct stage instance and freeze its expected units."""
        with self.lock:
            seq = self._stages.seq.get(stage_key, 0) + 1
            self._stages.seq[stage_key] = seq
            stage_id = f"st-{stage_key}-{seq}"
            stage_meta: dict[str, Any] = {
                "stage_id": stage_id,
                "stage_key": stage_key,
                "stage_order": REVIEW_STAGE_ORDER.get(stage_key, 0),
                "stage_entry_seq": seq,
            }
            if prior_stage_id is not None:
                stage_meta["prior_stage_id"] = prior_stage_id
            if reentry_reason is not None:
                stage_meta["reentry_reason"] = reentry_reason
            built_units, unit_map = _build_stage_unit_entries(
                stage_key, seq, units
            )
            hook.expect_units(stage_meta, built_units)
            self._stages.active_id[stage_key] = stage_id
            self._units.expected[stage_id] = unit_map
            if stage_key == "summary":
                self._stages.summary_ids.append(stage_id)
            return stage_id

    def ensure_fanout_stage(
        self,
        hook: ControlledExecutionHook,
        stage_key: str,
        role_key: str,
        count: int,
    ) -> str:
        """Freeze a fan-out stage idempotently before dispatching workers."""
        with self.lock:
            existing = self._stages.active_id.get(stage_key)
            if existing is not None:
                return existing
            specs: list[dict[str, Any]] = []
            for unit_index in range(1, count + 1):
                spec: dict[str, Any] = {
                    "unit_index": unit_index,
                    "role_key": role_key,
                    "unit_label": f"chapter_{unit_index}",
                }
                if stage_key == "revise" and unit_index in self._units.drafts:
                    spec["expected_source_unit_id"] = self._units.drafts[
                        unit_index
                    ][0]
                specs.append(spec)
            return self.allocate_stage(hook, stage_key, specs)


_TRACKER_LOCK = threading.RLock()
_TRACKERS: dict[
    int, tuple[weakref.ref[ControlledExecutionHook], ReviewRunTracker]
] = {}

_REVIEW_UNIT_CTX: ContextVar[ReviewUnitContext | None] = ContextVar(
    "phytomni_review_unit_context",
    default=None,
)
_REVIEW_CHECKPOINTER: ContextVar[BaseCheckpointSaver | None] = ContextVar(
    "phytomni_review_checkpointer",
    default=None,
)
_REVIEW_CHECKPOINTER_TOKEN: ContextVar[int | None] = ContextVar(
    "phytomni_review_checkpointer_token",
    default=None,
)
_CKPT_TOKEN_LOCK = threading.Lock()
_CKPT_TOKEN_COUNTER = [0]
_AUTO_APPROVE_ACTIVE: ContextVar[bool] = ContextVar(
    "phytomni_review_auto_approve_active",
    default=False,
)


def sha256_text(text: str) -> str:
    """Return lowercase SHA-256 hex digest of UTF-8 ``text``."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def safe_reason(value: Any, default: str) -> str:
    """Return a sanitized reason code token or ``default``."""
    if isinstance(value, str) and _SAFE_REASON_RE.fullmatch(value.strip()):
        return value.strip()
    return default


def _evict_tracker(key: int, expected: ReviewRunTracker) -> None:
    with _TRACKER_LOCK:
        entry = _TRACKERS.get(key)
        if entry is not None and entry[1] is expected:
            del _TRACKERS[key]


def tracker_for(hook: ControlledExecutionHook) -> ReviewRunTracker:
    """Return the per-hook ``ReviewRunTracker`` with automatic GC cleanup."""
    key = id(hook)
    with _TRACKER_LOCK:
        entry = _TRACKERS.get(key)
        if entry is not None and entry[0]() is hook:
            return entry[1]
        tracker = ReviewRunTracker()
        tracker.hydrate_from_hook(hook)
        _TRACKERS[key] = (weakref.ref(hook), tracker)
        weakref.finalize(hook, _evict_tracker, key, tracker)
        return tracker


def active_hook_and_tracker() -> (
    tuple[ControlledExecutionHook, ReviewRunTracker] | None
):
    """Return ``(hook, tracker)`` when inside a C5 scope, else ``None``."""
    hook = current_controlled_hook()
    if hook is None:
        return None
    return hook, tracker_for(hook)


def select_succeeded_output(
    hook: ControlledExecutionHook,
    stage_id: str,
    uid: str,
    digest: str,
    **extra: Any,
) -> None:
    """Record a standard succeeded ``unit_output`` selection on ``hook``."""
    payload: dict[str, Any] = {
        "source": "unit_output",
        "unit_status": "succeeded",
        "selected_output_digest": digest,
        "actual_output_digest": digest,
        "selection_rule": REVIEW_DELIVERY_RULE,
    }
    for key, val in extra.items():
        if key == "failure_cost" and not val:
            continue
        if val is not None:
            payload[key] = val
    hook.select_output({"stage_id": stage_id, "work_unit_id": uid}, payload)


def failed_none_payload(
    *,
    attempt_count: int,
    failure_cost: Mapping[str, Any],
    error_code: str,
    versions: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a canonical failed ``source="none"`` selection payload."""
    payload: dict[str, Any] = {
        "source": "none",
        "unit_status": "failed",
        "selected_output_digest": None,
        "actual_output_digest": None,
        "selection_rule": REVIEW_DELIVERY_RULE,
        "attempt_count": attempt_count,
        "failure_cost": dict(failure_cost),
        "error_code": error_code,
    }
    if versions is not None:
        payload["versions"] = tuple(versions)
    return payload


def select_failed_none_output(
    hook: ControlledExecutionHook,
    stage_id: str,
    uid: str,
    att: UnitAttemptRecord | None,
    *,
    default_error: str,
) -> None:
    """Record a failed ``source="none"`` selection preserving failure cost."""
    att_count = max(att.attempt_count, 1) if att is not None else 1
    cost = dict(att.failure_cost) if att is not None else {}
    cost.setdefault("failed_attempts", 1)
    err_code = (
        att.error_code if att is not None and att.error_code else default_error
    )
    hook.select_output(
        {"stage_id": stage_id, "work_unit_id": uid},
        failed_none_payload(
            attempt_count=att_count,
            failure_cost=cost,
            error_code=err_code,
        ),
    )


def auto_approve_active() -> bool:
    """Return True when inside ``arun(..., auto_approve=True)`` resume."""
    return _AUTO_APPROVE_ACTIVE.get()


def current_review_unit_context() -> ReviewUnitContext | None:
    """Return active task-local Review unit context, if any."""
    return _REVIEW_UNIT_CTX.get()


def current_review_checkpointer() -> BaseCheckpointSaver | None:
    """Return active task-local isolated Review checkpointer, if any."""
    return _REVIEW_CHECKPOINTER.get()


def current_review_checkpointer_binding() -> (
    tuple[BaseCheckpointSaver | None, int | None]
):
    """Return ``(checkpointer, monotonic_scope_token)`` for this task."""
    return _REVIEW_CHECKPOINTER.get(), _REVIEW_CHECKPOINTER_TOKEN.get()


@contextmanager
def review_checkpointer_scope(
    checkpointer: BaseCheckpointSaver | None,
) -> Iterator[BaseCheckpointSaver | None]:
    """Bind an isolated checkpointer with a monotonic scope token."""
    scope_id: int | None = None
    if checkpointer is not None:
        with _CKPT_TOKEN_LOCK:
            _CKPT_TOKEN_COUNTER[0] += 1
            scope_id = _CKPT_TOKEN_COUNTER[0]
    ckpt_token = _REVIEW_CHECKPOINTER.set(checkpointer)
    id_token = _REVIEW_CHECKPOINTER_TOKEN.set(scope_id)
    try:
        yield checkpointer
    finally:
        _REVIEW_CHECKPOINTER_TOKEN.reset(id_token)
        _REVIEW_CHECKPOINTER.reset(ckpt_token)


@contextmanager
def auto_approve_resume_scope() -> Iterator[None]:
    """Mark an ``arun(..., auto_approve=True)`` resume as non-human."""
    token = _AUTO_APPROVE_ACTIVE.set(True)
    try:
        yield
    finally:
        _AUTO_APPROVE_ACTIVE.reset(token)


def review_subcall_role_scope(stage_key: str, role_key: str) -> Any:
    """Bind ``stage_role_scope`` only when a C5 hook is active."""
    if current_controlled_hook() is None:
        return nullcontext()
    return stage_role_scope(stage_key, role_key)


@asynccontextmanager
async def review_chat_stage_context(state: Any) -> AsyncIterator[None]:
    """Bind ``stage_role_scope`` for Review's shared ``chat`` node."""
    if current_controlled_hook() is None:
        yield
        return
    pending = state.get("pending_post") if isinstance(state, Mapping) else None
    stage_key, role_key = _PENDING_POST_ROLES.get(
        str(pending or ""), ("summary", "synthesizer")
    )
    with stage_role_scope(stage_key, role_key):
        yield


@contextmanager
def review_unit_scope(
    stage_key: str,
    role_key: str,
    *,
    task_index: int,
) -> Iterator[ReviewUnitContext | None]:
    """Propagate stage, role, and frozen chapter unit context into workers."""
    hook = current_controlled_hook()
    if hook is None:
        yield None
        return
    tracker = tracker_for(hook)
    unit_index = task_index + 1
    with tracker.lock:
        stage_id = tracker.active_stage_id.get(stage_key)
        unit_id = (
            tracker.expected_units.get(stage_id, {}).get(unit_index)
            if stage_id is not None
            else None
        )
    ctx = ReviewUnitContext(
        stage_id=stage_id,
        stage_key=stage_key,
        role_key=role_key,
        work_unit_id=unit_id,
        unit_index=unit_index,
    )
    unit_token = _REVIEW_UNIT_CTX.set(ctx)
    effective_stage_id = stage_id or f"st-{stage_key}-1"

    def _on_subcall_attempt(payload: Mapping[str, Any]) -> None:
        with tracker.lock:
            rec = tracker.unit_attempts.setdefault(
                (effective_stage_id, unit_index), UnitAttemptRecord()
            )
            rec.note_subcall_attempt(payload)

    unit_meta = {
        "stage_id": stage_id,
        "stage_key": stage_key,
        "role_key": role_key,
        "work_unit_id": unit_id,
        "unit_index": unit_index,
    }
    try:
        with (
            stage_role_scope(stage_key, role_key),
            work_unit_scope(unit_meta, on_attempt=_on_subcall_attempt),
        ):
            yield ctx
    finally:
        _REVIEW_UNIT_CTX.reset(unit_token)


def _check_no_symlinks_under(
    candidate: Path, allowed_root: Path | None
) -> None:
    if candidate.is_symlink():
        raise ValueError("symlink_forbidden")
    if allowed_root is None:
        return
    if allowed_root.is_symlink():
        raise ValueError("symlink_forbidden")
    for base in (allowed_root, allowed_root.resolve()):
        try:
            rel = candidate.relative_to(base)
        except ValueError:
            continue
        probe = base
        for part in rel.parts:
            probe = probe / part
            if probe.is_symlink():
                raise ValueError("symlink_forbidden")
        return


def _check_not_production_db(resolved: Path) -> None:
    prod_paths = {
        Path(resolve_checkpoints_db_path()).resolve(),
        Path(resolve_tasks_db_path()).resolve(),
    }
    if resolved in prod_paths:
        raise ValueError("production_checkpointer_forbidden")


def verify_isolated_persistent_checkpointer(
    app: Any,
    *,
    allowed_root: Path | None = None,
) -> dict[str, Any]:
    """Verify compiled Review graph binds an isolated SQLite checkpointer."""
    checkpointer = getattr(app, "checkpointer", None)
    if checkpointer is None:
        raise ValueError("missing_checkpointer")
    if isinstance(checkpointer, MemorySaver) or not isinstance(
        checkpointer, BaseCheckpointSaver
    ):
        raise ValueError("non_persistent_checkpointer")
    conn_holder = getattr(checkpointer, "conn", None)
    raw_conn = getattr(conn_holder, "_connection", conn_holder)
    if not isinstance(raw_conn, sqlite3.Connection):
        raise ValueError("non_persistent_checkpointer")
    rows = raw_conn.execute("PRAGMA database_list").fetchall()
    main_file = ""
    for row in rows:
        if len(row) >= 3 and row[1] == "main":
            main_file = str(row[2] or "")
            break
    if not main_file or main_file == ":memory:":
        raise ValueError("non_persistent_checkpointer")
    orig_path = getattr(conn_holder, "db_path", None)
    if isinstance(orig_path, str) and orig_path and orig_path != ":memory:":
        _check_no_symlinks_under(Path(orig_path), allowed_root)
    db_path = Path(main_file)
    _check_no_symlinks_under(db_path, allowed_root)
    resolved = db_path.resolve()
    if not resolved.is_file():
        raise ValueError("non_persistent_checkpointer")
    _check_not_production_db(resolved)
    if allowed_root is not None and not resolved.is_relative_to(
        allowed_root.resolve()
    ):
        raise ValueError("checkpointer_outside_root")
    return {
        "persistent": True,
        "backend": type(checkpointer).__name__,
        "db_path": str(resolved),
    }
