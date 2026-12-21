# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Handle loading, bounded batching, retries, and response validation."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from ....contracts.claim_evidence import (
    EvidenceRelation,
    OriginalCitationCheck,
)
from ._check_types import (
    CheckBatchRecord,
    CheckBatchState,
    CheckExecutionOptions,
    CheckResponseCounts,
    CheckTaskDetail,
    CheckTaskRecord,
    CheckTaskState,
    MaterialInaccessibleError,
    PassageContext,
    PassageMetadata,
    VerificationTaskInput,
    VerificationVerdict,
)
from ._checks_support import (
    SegmentIntegrityError,
    ValidatedVerdictData,
    read_handle_segments,
    validate_verdict_against_task,
)
from .materials import MaterialAccess
from .types import (
    ChannelMaterialHandle,
    Corpus,
    MaterialRecord,
)

type EvidenceVerifier = Callable[
    [Sequence[VerificationTaskInput]],
    Awaitable[Sequence[VerificationVerdict]],
]


@dataclass(frozen=True, slots=True)
class HandleLoadOutcome:
    """Result of checking access and reading one material handle."""

    state: Literal["accessible", "inaccessible", "transient_failure"]
    reason: str | None = None
    passages: tuple[PassageContext, ...] = ()
    attempts: int = 1


@dataclass(frozen=True, slots=True)
class CitationPlan:
    """Scheduled tasks or direct access outcome for one original citation."""

    claim_id: str
    occurrence_id: str
    citation: OriginalCitationCheck
    record: MaterialRecord | None
    outcome_state: Literal[
        "scheduled", "inaccessible", "transient_failure", "non_literature"
    ]
    meta: tuple[str | None, int, tuple[str, ...]] = (None, 1, ())
    handle_id: str | None = None

    @property
    def reason(self) -> str | None:
        """Return denial or failure reason when not scheduled."""
        return self.meta[0]

    @property
    def attempts(self) -> int:
        """Return handle access attempt count."""
        return self.meta[1]

    @property
    def task_ids(self) -> tuple[str, ...]:
        """Return verifier task identifiers scheduled for this citation."""
        return self.meta[2]


@dataclass(frozen=True, slots=True)
class TaskOutcome:
    """Normalized execution result for one scheduled verifier task."""

    task_id: str
    batch_id: str
    state: CheckTaskState
    attempts: int
    reason: str | None = None
    verdicts: tuple[ValidatedVerdictData, ...] = ()
    counts: tuple[int, int] = (0, 0)

    @property
    def duplicate_count(self) -> int:
        """Return duplicate verdicts observed for this task."""
        return self.counts[0]

    @property
    def missing_count(self) -> int:
        """Return missing verdicts observed for this task."""
        return self.counts[1]


@dataclass(slots=True)
class BatchAnomalyLog:
    """Mutable response-anomaly tracker folded into ``CheckResponseCounts``."""

    values: dict[str, int] = field(
        default_factory=lambda: {
            "cancelled": 0,
            "unexecuted": 0,
            "late": 0,
            "missing": 0,
            "duplicate": 0,
            "invalid": 0,
        }
    )
    anomalies: list[str] = field(default_factory=list)

    def add(self, key: str, delta: int = 1, code: str | None = None) -> None:
        """Increment one anomaly counter and optionally record its code."""
        self.values[key] += delta
        if code is not None:
            self.anomalies.append(code)

    def merge(self, other: BatchAnomalyLog) -> None:
        """Accumulate another tracker's counts and anomaly codes."""
        for key, val in other.values.items():
            self.values[key] += val
        self.anomalies.extend(other.anomalies)

    def freeze(self) -> CheckResponseCounts:
        """Return immutable ``CheckResponseCounts`` snapshot."""
        return CheckResponseCounts(
            cancelled=self.values["cancelled"],
            unexecuted=self.values["unexecuted"],
            late=self.values["late"],
            missing=self.values["missing"],
            duplicate=self.values["duplicate"],
            invalid=self.values["invalid"],
        )


@dataclass(slots=True)
class OtherCorpusState:
    """Accessible non-annotation screening pool and access error flag."""

    passages: list[PassageContext] = field(default_factory=list)
    has_error: bool = False
    error_reason: str | None = None


@dataclass(slots=True)
class RunSchedule:
    """Scheduled verifier tasks, citation plans, and uncited occurrences."""

    tasks: list[VerificationTaskInput] = field(default_factory=list)
    task_other_occs: dict[str, tuple[str, ...]] = field(default_factory=dict)
    citation_plans: list[CitationPlan] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class RunDeps:
    """Immutable collaborator and configuration inputs for one run."""

    corpus: Corpus
    access: MaterialAccess | None
    verifier: EvidenceVerifier
    options: CheckExecutionOptions


@dataclass(slots=True)
class RunTelemetry:
    """Mutable cancellation flag, late-response hits, and anomaly codes."""

    stop_flag: bool = False
    late_hits: dict[str, int] = field(default_factory=dict)
    anomalies: list[str] = field(default_factory=list)


@dataclass(slots=True)
class RunContext:
    """Shared execution context for one ``check_claims`` invocation."""

    deps: RunDeps
    handle_cache: dict[str, HandleLoadOutcome] = field(default_factory=dict)
    schedule: RunSchedule = field(default_factory=RunSchedule)
    other: OtherCorpusState = field(default_factory=OtherCorpusState)
    telemetry: RunTelemetry = field(default_factory=RunTelemetry)

    @property
    def corpus(self) -> Corpus:
        """Return frozen verification corpus."""
        return self.deps.corpus

    @property
    def access(self) -> MaterialAccess | None:
        """Return optional authorized material reader."""
        return self.deps.access

    @property
    def verifier(self) -> EvidenceVerifier:
        """Return active batch verifier callable."""
        return self.deps.verifier

    @property
    def options(self) -> CheckExecutionOptions:
        """Return validated execution options."""
        return self.deps.options

    @property
    def stop_flag(self) -> bool:
        """Return whether execution has been halted by cancellation."""
        return self.telemetry.stop_flag

    @stop_flag.setter
    def stop_flag(self, value: bool) -> None:
        self.telemetry.stop_flag = value

    @property
    def late_hits(self) -> dict[str, int]:
        """Return late-response counters keyed by ``task_id``."""
        return self.telemetry.late_hits

    @property
    def anomalies(self) -> list[str]:
        """Return run-level anomaly codes."""
        return self.telemetry.anomalies

    def is_cancelled(self) -> bool:
        """Return whether cooperative or raised cancellation stopped work."""
        return self.stop_flag or (
            self.options.cancel_event is not None
            and self.options.cancel_event.is_set()
        )


@dataclass(frozen=True, slots=True)
class BatchSpec:
    """Immutable descriptor for one verifier batch execution."""

    batch_id: str
    tasks: tuple[VerificationTaskInput, ...]
    all_task_ids: frozenset[str]


def _handle_to_passages(
    record: MaterialRecord,
    handle: ChannelMaterialHandle,
    access: MaterialAccess,
) -> tuple[PassageContext, ...]:
    segments = read_handle_segments(handle, access)
    count = len(segments)
    meta = PassageMetadata(
        version_source=record.entry.version_source,
        version_byte_length=record.entry.version_byte_length,
        channel=handle.channel,
        handle_id=handle.handle_id,
        restricted=handle.restricted,
    )
    return tuple(
        PassageContext(
            doc_id=seg.doc_id,
            version=seg.version,
            locator=seg.locator,
            text=seg.text,
            metadata=meta,
            previous_text=segments[idx - 1].text if idx > 0 else None,
            next_text=segments[idx + 1].text if idx + 1 < count else None,
        )
        for idx, seg in enumerate(segments)
    )


def _check_access_once(
    handle: ChannelMaterialHandle, access: MaterialAccess
) -> tuple[bool | None, str | None, bool]:
    """Return ``(allowed, reason, retryable)`` for one permission check."""
    try:
        return bool(access.can_access(handle)), None, False
    except MaterialInaccessibleError as exc:
        return False, exc.reason, False
    except PermissionError:
        return False, "permission_denied", False
    except TimeoutError:
        return None, "timed_out", True
    except (OSError, RuntimeError, LookupError) as exc:
        return None, f"access_error:{type(exc).__name__}", True


def _read_passages_once(
    record: MaterialRecord,
    handle: ChannelMaterialHandle,
    access: MaterialAccess,
) -> tuple[HandleLoadOutcome | None, str | None, bool]:
    """Attempt one authorized segment read separating integrity/denial."""
    result: tuple[HandleLoadOutcome | None, str | None, bool]
    try:
        passages = _handle_to_passages(record, handle, access)
    except SegmentIntegrityError as exc:
        result = HandleLoadOutcome("transient_failure", str(exc)), None, False
    except MaterialInaccessibleError as exc:
        result = HandleLoadOutcome("inaccessible", exc.reason), None, False
    except PermissionError:
        result = (
            HandleLoadOutcome("inaccessible", "permission_denied"),
            None,
            False,
        )
    except TimeoutError:
        result = None, "timed_out", True
    except (OSError, RuntimeError, LookupError) as exc:
        result = None, f"access_error:{type(exc).__name__}", True
    else:
        if passages:
            outcome = HandleLoadOutcome("accessible", None, passages)
        elif handle.acquisition_scope == "metadata_only":
            outcome = HandleLoadOutcome("inaccessible", "metadata_only")
        else:
            outcome = HandleLoadOutcome("transient_failure", "empty_segments")
        result = outcome, None, False
    return result


def _load_handle_attempt(
    record: MaterialRecord,
    handle: ChannelMaterialHandle,
    access: MaterialAccess,
    attempts: int,
) -> tuple[HandleLoadOutcome | None, str, bool]:
    allowed, a_reason, a_retry = _check_access_once(handle, access)
    if allowed is None:
        return None, a_reason or "access_error", a_retry
    if not allowed:
        reason = a_reason or "permission_denied"
        return (
            HandleLoadOutcome("inaccessible", reason, (), attempts),
            "",
            False,
        )
    loaded, r_reason, r_retry = _read_passages_once(record, handle, access)
    if loaded is None:
        return None, r_reason or "access_error", r_retry
    return (
        HandleLoadOutcome(
            loaded.state, loaded.reason, loaded.passages, attempts
        ),
        "",
        False,
    )


def load_handle(
    record: MaterialRecord,
    handle: ChannelMaterialHandle,
    ctx: RunContext,
) -> HandleLoadOutcome:
    """Load and cache one handle with bounded retries on transient errors."""
    cached = ctx.handle_cache.get(handle.handle_id)
    if cached is not None:
        return cached
    if ctx.is_cancelled():
        return HandleLoadOutcome("transient_failure", "cancelled", (), 0)
    if ctx.access is None:
        outcome = HandleLoadOutcome(
            "transient_failure", "material_access_unavailable", (), 0
        )
        ctx.handle_cache[handle.handle_id] = outcome
        return outcome
    max_attempts = ctx.options.max_retries + 1
    last_reason = "access_error"
    for attempts in range(1, max_attempts + 1):
        if ctx.is_cancelled():
            return HandleLoadOutcome(
                "transient_failure", "cancelled", (), attempts - 1
            )
        done, err, retryable = _load_handle_attempt(
            record, handle, ctx.access, attempts
        )
        if done is not None:
            ctx.handle_cache[handle.handle_id] = done
            return done
        last_reason = err
        if not retryable:
            break
    outcome = HandleLoadOutcome(
        "transient_failure", last_reason, (), max_attempts
    )
    ctx.handle_cache[handle.handle_id] = outcome
    return outcome


def collect_other_passages(ctx: RunContext) -> None:
    """Load all authorized checkable literature segments without caps."""
    if ctx.is_cancelled():
        return
    for record in ctx.corpus.records:
        if ctx.is_cancelled():
            return
        if (
            not record.is_checkable_literature
            or record.entry.material_type == "database_annotation"
        ):
            continue
        for handle in record.channel_handles:
            if ctx.is_cancelled():
                return
            if ctx.access is None:
                if (
                    handle.acquisition_scope != "metadata_only"
                    or handle.locator_ids
                ):
                    ctx.other.has_error = True
                    ctx.other.error_reason = (
                        ctx.other.error_reason or "material_access_unavailable"
                    )
                continue
            loaded = load_handle(record, handle, ctx)
            if loaded.state == "accessible":
                ctx.other.passages.extend(loaded.passages)
            elif loaded.state == "transient_failure":
                ctx.other.has_error = True
                ctx.other.error_reason = (
                    ctx.other.error_reason or loaded.reason
                )


def _uniform_batch_result(
    spec: BatchSpec,
    state: CheckTaskState,
    attempts: int,
    reason: str,
    log: BatchAnomalyLog,
) -> tuple[CheckBatchRecord, list[TaskOutcome], BatchAnomalyLog]:
    outcomes = [
        TaskOutcome(t.task_id, spec.batch_id, state, attempts, reason)
        for t in spec.tasks
    ]
    count = len(spec.tasks)
    if state in ("cancelled", "unexecuted"):
        status: CheckBatchState = state
        failed = 0
    else:
        status = "incomplete"
        failed = count
    rec = CheckBatchRecord(
        spec.batch_id, status, count, 0, 0, failed, log.freeze()
    )
    return rec, outcomes, log


def _classify_batch_error(
    exc: BaseException,
) -> tuple[CheckTaskState, str, bool]:
    if isinstance(exc, TimeoutError):
        return "timed_out", "timed_out", True
    if isinstance(exc, (PermissionError, MaterialInaccessibleError)):
        return "transient_failure", "verifier_permission_error", False
    return "transient_failure", f"verifier_error:{type(exc).__name__}", True


async def _invoke_batch_with_retry(
    spec: BatchSpec,
    ctx: RunContext,
) -> tuple[bool, object, CheckTaskState, str, int]:
    max_attempts = ctx.options.max_retries + 1
    last_state: CheckTaskState = "transient_failure"
    last_reason = "verifier_error"
    for attempts in range(1, max_attempts + 1):
        if ctx.is_cancelled():
            return False, None, "cancelled", "cancelled", attempts - 1
        try:
            response = await asyncio.wait_for(
                ctx.verifier(spec.tasks),
                timeout=ctx.options.timeout_seconds,
            )
            return True, response, "completed", "", attempts
        except asyncio.CancelledError:
            current = asyncio.current_task()
            ctx.stop_flag = True
            if current is not None and current.cancelling() > 0:
                raise
            return False, None, "cancelled", "cancelled", attempts
        except (
            TimeoutError,
            PermissionError,
            MaterialInaccessibleError,
            ConnectionError,
            OSError,
            RuntimeError,
            LookupError,
            ValueError,
            TypeError,
        ) as exc:
            last_state, last_reason, retryable = _classify_batch_error(exc)
            if not retryable or attempts >= max_attempts:
                return False, None, last_state, last_reason, attempts
    return False, None, last_state, last_reason, max_attempts


def _collect_validated_verdicts(
    task: VerificationTaskInput,
    raw_items: Sequence[object],
    options: CheckExecutionOptions,
    log: BatchAnomalyLog,
) -> tuple[
    dict[tuple[str, str | None, str], ValidatedVerdictData], str | None, int
]:
    p_index = {(p.doc_id, p.version, p.locator): p for p in task.passages}
    accepted: dict[tuple[str, str | None, str], ValidatedVerdictData] = {}
    dup_count = 0
    for item in raw_items:
        data, err = validate_verdict_against_task(item, task, p_index, options)
        if data is None:
            code = err or "invalid_verdict"
            log.add("invalid", 1, code)
            return {}, code, dup_count
        pkey = (data.doc_id, data.version, data.locator)
        prev = accepted.get(pkey)
        if prev is None:
            accepted[pkey] = data
            continue
        dup_count += 1
        log.add("duplicate", 1)
        if prev.relation != data.relation:
            log.add("invalid", 1, "conflicting_duplicate_relation")
            return {}, "conflicting_duplicate_relation", dup_count
        log.anomalies.append("duplicate_response")
    return accepted, None, dup_count


def _validate_task_verdicts(
    task: VerificationTaskInput,
    raw_items: Sequence[object],
    batch_info: tuple[str, int],
    ctx: RunContext,
    log: BatchAnomalyLog,
) -> TaskOutcome:
    batch_id, attempts = batch_info
    if not raw_items:
        log.add("missing", 1, "missing_response")
        log.add("invalid", 1)
        return TaskOutcome(
            task.task_id,
            batch_id,
            "invalid_response",
            attempts,
            "missing_response",
            (),
            (0, 1),
        )
    accepted, err_code, dup_count = _collect_validated_verdicts(
        task, raw_items, ctx.options, log
    )
    if err_code is not None:
        return TaskOutcome(
            task.task_id,
            batch_id,
            "invalid_response",
            attempts,
            err_code,
            (),
            (dup_count, 0),
        )
    missing = len(task.passages) - len(accepted)
    if missing > 0:
        log.add("missing", missing, "incomplete_passage_coverage")
        log.add("invalid", 1)
        return TaskOutcome(
            task.task_id,
            batch_id,
            "invalid_response",
            attempts,
            "incomplete_passage_coverage",
            (),
            (dup_count, missing),
        )
    return TaskOutcome(
        task.task_id,
        batch_id,
        "completed",
        attempts,
        None,
        tuple(accepted.values()),
        (dup_count, 0),
    )


def _group_batch_response(
    spec: BatchSpec,
    raw_response: Sequence[object],
    ctx: RunContext,
    log: BatchAnomalyLog,
) -> dict[str, list[object]]:
    expected = {t.task_id for t in spec.tasks}
    grouped: dict[str, list[object]] = {tid: [] for tid in expected}
    for item in raw_response:
        if not isinstance(item, VerificationVerdict):
            log.add("invalid", 1, "invalid_verdict_type")
            continue
        if item.task_id in expected:
            grouped[item.task_id].append(item)
        elif item.task_id in spec.all_task_ids:
            log.add("late", 1, "late_response")
            ctx.late_hits[item.task_id] = (
                ctx.late_hits.get(item.task_id, 0) + 1
            )
        else:
            log.add("invalid", 1, "unknown_task_id")
    return grouped


def _record_post_cancel_late(
    spec: BatchSpec,
    raw_response: object,
    ctx: RunContext,
    log: BatchAnomalyLog,
) -> None:
    log.add("cancelled", len(spec.tasks))
    if isinstance(raw_response, Sequence) and not isinstance(
        raw_response, (str, bytes)
    ):
        for item in raw_response:
            if (
                isinstance(item, VerificationVerdict)
                and item.task_id in spec.all_task_ids
            ):
                ctx.late_hits[item.task_id] = (
                    ctx.late_hits.get(item.task_id, 0) + 1
                )
        log.add("late", len(raw_response), "late_response_after_cancel")
    else:
        log.add("late", 1, "late_response_after_cancel")


def _process_batch_response(
    spec: BatchSpec,
    raw_response: object,
    attempts: int,
    ctx: RunContext,
    log: BatchAnomalyLog,
) -> tuple[CheckBatchRecord, list[TaskOutcome], BatchAnomalyLog]:
    if ctx.is_cancelled():
        _record_post_cancel_late(spec, raw_response, ctx, log)
        return _uniform_batch_result(
            spec, "cancelled", attempts, "cancelled", log
        )
    if not isinstance(raw_response, Sequence) or isinstance(
        raw_response, (str, bytes)
    ):
        log.add("invalid", len(spec.tasks), "invalid_batch_response")
        return _uniform_batch_result(
            spec, "invalid_response", attempts, "invalid_batch_response", log
        )
    grouped = _group_batch_response(spec, raw_response, ctx, log)
    outcomes = [
        _validate_task_verdicts(
            task, grouped[task.task_id], (spec.batch_id, attempts), ctx, log
        )
        for task in spec.tasks
    ]
    completed = sum(1 for out in outcomes if out.state == "completed")
    failed = len(outcomes) - completed
    b_status: CheckBatchState = "completed" if failed == 0 else "incomplete"
    rec = CheckBatchRecord(
        spec.batch_id,
        b_status,
        len(spec.tasks),
        completed,
        0,
        failed,
        log.freeze(),
    )
    return rec, outcomes, log


async def _run_batch(
    spec: BatchSpec,
    ctx: RunContext,
    semaphore: asyncio.Semaphore,
) -> tuple[CheckBatchRecord, list[TaskOutcome], BatchAnomalyLog]:
    log = BatchAnomalyLog()
    if ctx.is_cancelled():
        log.add("unexecuted", len(spec.tasks))
        return _uniform_batch_result(spec, "unexecuted", 0, "cancelled", log)
    async with semaphore:
        if ctx.is_cancelled():
            log.add("cancelled", len(spec.tasks))
            return _uniform_batch_result(
                spec, "cancelled", 0, "cancelled", log
            )
        ok, response, state, reason, attempts = await _invoke_batch_with_retry(
            spec, ctx
        )
        if not ok:
            if state == "cancelled":
                log.add("cancelled", len(spec.tasks))
            return _uniform_batch_result(spec, state, attempts, reason, log)
        return _process_batch_response(spec, response, attempts, ctx, log)


async def execute_all_batches(
    ctx: RunContext,
) -> tuple[
    tuple[CheckBatchRecord, ...],
    dict[str, TaskOutcome],
    BatchAnomalyLog,
]:
    """Execute every scheduled batch under semaphore concurrency control."""
    cfg = ctx.options
    all_ids = frozenset(t.task_id for t in ctx.schedule.tasks)
    specs = [
        BatchSpec(
            batch_id=f"batch-{idx // cfg.batch_size + 1:04d}",
            tasks=tuple(ctx.schedule.tasks[slice(idx, idx + cfg.batch_size)]),
            all_task_ids=all_ids,
        )
        for idx in range(0, len(ctx.schedule.tasks), cfg.batch_size)
    ]
    semaphore = asyncio.Semaphore(cfg.max_concurrency)
    results = await asyncio.gather(
        *(_run_batch(spec, ctx, semaphore) for spec in specs)
    )
    batches: list[CheckBatchRecord] = []
    outcomes_by_id: dict[str, TaskOutcome] = {}
    totals = BatchAnomalyLog()
    for b_rec, b_outcomes, b_log in results:
        batches.append(b_rec)
        totals.merge(b_log)
        for outcome in b_outcomes:
            outcomes_by_id[outcome.task_id] = outcome
    return tuple(batches), outcomes_by_id, totals


def _non_scheduled_citation_record(
    cplan: CitationPlan, index: int
) -> tuple[CheckTaskRecord, str]:
    rec = cplan.record
    ver = rec.entry.version if rec is not None else cplan.citation.version
    if cplan.outcome_state in ("inaccessible", "non_literature"):
        prefix = (
            "cit-inacc"
            if cplan.outcome_state == "inaccessible"
            else "cit-nonlit"
        )
        state: CheckTaskState = "inaccessible"
        bucket = "inaccessible"
    elif cplan.reason == "cancelled":
        prefix = "cit-cancel"
        state = "cancelled"
        bucket = "cancelled"
    else:
        prefix = "cit-fail"
        state = "transient_failure"
        bucket = "failed"
    return (
        CheckTaskRecord(
            task_id=f"{prefix}-{index:04d}",
            batch_id="access-check",
            claim_id=cplan.claim_id,
            task_kind="original_citation",
            state=state,
            attempts=cplan.attempts,
            detail=CheckTaskDetail(
                target=(cplan.citation.doc_id, ver, None),
                occurrence_id=cplan.occurrence_id,
                source_scope="original_citation",
                citation_ref=cplan.citation.citation_ref,
                reason=cplan.reason,
                handle_id=cplan.handle_id,
            ),
        ),
        bucket,
    )


def build_task_records(
    ctx: RunContext, outcomes_by_id: Mapping[str, TaskOutcome]
) -> tuple[tuple[CheckTaskRecord, ...], tuple[int, int, int]]:
    """Build per-task ledger including non-scheduled citation outcomes."""
    records: list[CheckTaskRecord] = []
    for task in ctx.schedule.tasks:
        out = outcomes_by_id[task.task_id]
        loc = task.passages[0].locator if len(task.passages) == 1 else None
        rel: EvidenceRelation | None = None
        if out.state == "completed" and len(out.verdicts) == 1:
            single = out.verdicts[0].relation
            rel = None if single == "none" else single
        records.append(
            CheckTaskRecord(
                task_id=task.task_id,
                batch_id=out.batch_id,
                claim_id=task.claim_id,
                task_kind=task.task_kind,
                state=out.state,
                attempts=out.attempts,
                detail=CheckTaskDetail(
                    target=(task.doc_id, task.version, loc),
                    occurrence_id=task.occurrence_id,
                    source_scope=task.source_scope,
                    citation_ref=task.citation_ref,
                    relation=rel,
                    reason=out.reason,
                    response_counts=(
                        out.duplicate_count,
                        ctx.late_hits.get(task.task_id, 0),
                        out.missing_count,
                    ),
                ),
            )
        )
    counts = {"inaccessible": 0, "failed": 0, "cancelled": 0}
    for cplan in ctx.schedule.citation_plans:
        if cplan.outcome_state == "scheduled":
            continue
        idx = sum(counts.values()) + 1
        rec, bucket = _non_scheduled_citation_record(cplan, idx)
        counts[bucket] += 1
        records.append(rec)
    return (
        tuple(records),
        (counts["inaccessible"], counts["failed"], counts["cancelled"]),
    )


def outcome_totals(
    outcomes_by_id: Mapping[str, TaskOutcome],
    task_count: int,
    cit_counts: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    """Compute reconciled ``(total, completed, inaccessible, failed)``."""
    completed = sum(
        1 for o in outcomes_by_id.values() if o.state == "completed"
    )
    batch_failed = sum(
        1
        for o in outcomes_by_id.values()
        if o.state in ("timed_out", "transient_failure", "invalid_response")
    )
    inacc, cit_fail, cit_cancel = cit_counts
    return (
        task_count + inacc + cit_fail + cit_cancel,
        completed,
        inacc,
        batch_failed + cit_fail,
    )
