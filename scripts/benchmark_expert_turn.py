# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Stage-separated latency and paired comparison benchmark for expert turns."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import httpx
from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from scripts.agent_routing_eval.dataset import AgentRoutingCase
    from scripts.benchmark_streaming_api import StreamTracker

REPO_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=8)
def _dep(name: str) -> Any:
    """Bootstrap repo path + offline env defaults and load a helper module."""
    if (root := str(REPO_ROOT)) not in sys.path:
        sys.path.insert(0, root)
    return import_module("scripts._cli_bootstrap").load_cli_module(name)


IntentKind = Literal["advice", "clarify", "execute"]
TurnMode = Literal["stream", "async", "sync"]
CacheState = Literal["cold", "warm"]
QualityVerdict = Literal["pass", "fail", "unreviewed"]
GroupKey = tuple[str, str, str]
_PollOutcome = tuple[bool, str, dict[str, float | None], str | None]

DEFAULT_MISSING_GROUP_REASON = "no_samples_collected"


DEFAULT_EXPECTED_GROUPS: tuple[GroupKey, ...] = (
    ("advice", "stream", "cold"),
    ("advice", "stream", "warm"),
    ("clarify", "stream", "cold"),
    ("execute", "async", "cold"),
    ("execute", "async", "warm"),
)


class ExpertTurnCase(BaseModel):
    """Single benchmark turn reusing routing case identities."""

    model_config = ConfigDict(frozen=True)
    case_id: str
    question: str
    intent: IntentKind = "execute"
    mode: TurnMode = "async"
    cache_state: CacheState = "cold"
    estimated_ms: float | None = None
    timeout_seconds: float | None = None
    allowed_tools: tuple[str, ...] | None = None
    forced_tool: str | None = None
    sample_id: str | None = None


class ExpertTurnConfig(BaseModel):
    """Validated runtime settings for an expert-turn benchmark run."""

    model_config = ConfigDict(frozen=True)
    base_url: str
    api_key: str = Field(repr=False)
    model_id: str = "phyto-chat"
    max_concurrency: int = 4
    per_case_timeout_seconds: float = 120.0
    poll_interval_seconds: float = 0.5
    route_path: str = "/v1/query/route"
    runs_path_prefix: str = "/v1/runs"
    stream_path: str = "/v1/chat/completions"
    poll_terminal: bool = True
    workload_digest: str = ""
    expected_groups: tuple[GroupKey, ...] | None = None
    missing_group_reasons: dict[GroupKey, str] = Field(default_factory=dict)

    def fingerprint(self) -> dict[str, Any]:
        """Return a sanitized config fingerprint for paired comparisons."""
        return self.model_dump(
            exclude={
                "api_key",
                "runs_path_prefix",
                "poll_interval_seconds",
                "expected_groups",
                "missing_group_reasons",
            }
        )


class QualityReviewRecord(BaseModel):
    """Independent quality-review judgement for one paired case."""

    model_config = ConfigDict(frozen=True)
    case_id: str
    before_score: float | None = None
    after_score: float | None = None
    before_verdict: QualityVerdict = "unreviewed"
    after_verdict: QualityVerdict = "unreviewed"
    reviewer_id: str | None = None
    notes: str | None = None


class QualityComparisonPolicy(BaseModel):
    """Thresholds preventing speed-only superiority claims."""

    model_config = ConfigDict(frozen=True)
    max_acceptable_quality_delta: float = 0.05
    require_quality_review: bool = True


class ExpertTurnMeasurement(BaseModel):
    """Stage-separated timing measurement for one expert turn."""

    model_config = ConfigDict(frozen=True)
    case_id: str
    sample_id: str
    intent: str
    mode: str
    cache_state: str
    http_status: int | None
    first_heartbeat_ms: float | None = None
    first_meaningful_text_ms: float | None = None
    accepted_ms: float | None = None
    delivered_ms: float | None = None
    completed: bool = False
    terminal_status: str = "unknown"
    failure_reason: str | None = None
    included_in_denominator: bool = True
    estimated_ms: float | None = None
    estimation_error_ms: float | None = None
    estimation_abs_error_ms: float | None = None
    estimation_relative_error: float | None = None
    quality_verdict: QualityVerdict = "unreviewed"
    quality_score: float | None = None
    run_id: str | None = None
    execution_id: str | None = None


class _OutcomeCounts(BaseModel):
    """Shared denominator counts and rates for reports and groups."""

    model_config = ConfigDict(frozen=True)
    sample_count: int = 0
    completed_count: int = 0
    failed_count: int = 0
    cancelled_count: int = 0
    incomplete_count: int = 0
    timeout_count: int = 0
    completion_rate: float | None = None
    failure_rate: float | None = None
    cancelled_rate: float | None = None
    incomplete_rate: float | None = None
    timeout_rate: float | None = None


class GroupLatencySummary(_OutcomeCounts):
    """Aggregated percentiles and denominator rates for one bucket."""

    intent: str
    mode: str
    cache_state: str
    p50_first_heartbeat_ms: float | None = None
    p95_first_heartbeat_ms: float | None = None
    p50_first_meaningful_text_ms: float | None = None
    p95_first_meaningful_text_ms: float | None = None
    p50_accepted_ms: float | None = None
    p95_accepted_ms: float | None = None
    p50_delivered_ms: float | None = None
    p95_delivered_ms: float | None = None
    p50_estimation_error_ms: float | None = None
    p95_estimation_error_ms: float | None = None
    mae_estimation_ms: float | None = None
    missing_group_reason: str | None = None


class ExpertTurnReport(_OutcomeCounts):
    """Complete per-case and grouped expert-turn benchmark report."""

    schema_version: int = 1
    config_fingerprint: dict[str, Any]
    per_case: tuple[ExpertTurnMeasurement, ...]
    groups: tuple[GroupLatencySummary, ...]


class PairedCaseComparison(BaseModel):
    """Before/after comparison row for one shared routing case."""

    model_config = ConfigDict(frozen=True)
    case_id: str
    intent: str
    mode: str
    cache_state: str
    before_delivered_ms: float | None
    after_delivered_ms: float | None
    delta_delivered_ms: float | None
    before_completed: bool
    after_completed: bool
    before_estimation_error_ms: float | None
    after_estimation_error_ms: float | None
    quality_before_score: float | None
    quality_after_score: float | None
    quality_delta: float | None
    quality_status: str


class PairedComparisonReport(BaseModel):
    """Before/after evaluation pairing speed, completion, and quality."""

    model_config = ConfigDict(frozen=True)
    schema_version: int = 1
    config_matched: bool
    max_acceptable_quality_delta: float
    speed_improved: bool
    completion_gate_passed: bool
    quality_gate_passed: bool
    overall_verdict: str
    before_summary: dict[str, Any]
    after_summary: dict[str, Any]
    paired_cases: tuple[PairedCaseComparison, ...]


class _RuntimeDeps(NamedTuple):
    client: httpx.AsyncClient
    clock: Callable[[], float]
    sleeper: Callable[[float], Awaitable[None]]


class _PollTarget(NamedTuple):
    run_id: str
    execution_id: str | None
    started_at: float
    accepted_ms: float
    timeout_s: float


class _OutcomeSpec(NamedTuple):
    http_status: int | None
    completed: bool
    terminal_status: str
    timings: Mapping[str, float | None]
    failure_reason: str | None = None
    run_id: str | None = None
    execution_id: str | None = None


def cases_from_routing_dataset(
    cases: Sequence[AgentRoutingCase],
    *,
    intent_by_case: Mapping[str, IntentKind] | None = None,
    mode_by_intent: Mapping[str, TurnMode] | None = None,
    cache_state: CacheState = "cold",
    estimated_ms_by_case: Mapping[str, float] | None = None,
) -> tuple[ExpertTurnCase, ...]:
    """Build expert-turn benchmark cases reusing routing dataset case IDs."""
    by_id = {case.case_id: case for case in cases}
    modes: dict[str, TurnMode] = {
        "advice": "stream",
        "clarify": "stream",
        "execute": "async",
        **(mode_by_intent or {}),
    }
    output: list[ExpertTurnCase] = []
    runner = _dep("scripts.agent_routing_eval.runner")
    for cid in runner.extract_routing_case_ids(cases):
        item = by_id[cid]
        intent: IntentKind = (intent_by_case or {}).get(
            cid,
            (
                "advice"
                if item.expected_agent in {"ChatAgent", "KnowledgeAgent"}
                else "execute"
            ),
        )
        output.append(
            ExpertTurnCase(
                case_id=cid,
                question=item.question,
                intent=intent,
                mode=modes.get(intent, "async"),
                cache_state=cache_state,
                estimated_ms=(estimated_ms_by_case or {}).get(cid),
                sample_id=cid,
            )
        )
    return tuple(output)


def _elapsed_ms(start: float, point: float | None) -> float | None:
    return None if point is None else (point - start) * 1000.0


def _build_measurement(
    case: ExpertTurnCase, spec: _OutcomeSpec
) -> ExpertTurnMeasurement:
    delivered_ms = spec.timings.get("delivered_ms") if spec.completed else None
    err_ms = abs_err = rel_err = None
    if case.estimated_ms is not None and delivered_ms is not None:
        err_ms = delivered_ms - case.estimated_ms
        abs_err = abs(err_ms)
        rel_err = abs_err / delivered_ms if delivered_ms > 0 else None
    return ExpertTurnMeasurement(
        case_id=case.case_id,
        sample_id=case.sample_id or case.case_id,
        intent=case.intent,
        mode=case.mode,
        cache_state=case.cache_state,
        http_status=spec.http_status,
        first_heartbeat_ms=spec.timings.get("first_heartbeat_ms"),
        first_meaningful_text_ms=spec.timings.get("first_meaningful_text_ms"),
        accepted_ms=spec.timings.get("accepted_ms"),
        delivered_ms=delivered_ms,
        completed=spec.completed,
        terminal_status=spec.terminal_status,
        failure_reason=spec.failure_reason,
        estimated_ms=case.estimated_ms,
        estimation_error_ms=err_ms,
        estimation_abs_error_ms=abs_err,
        estimation_relative_error=rel_err,
        run_id=spec.run_id,
        execution_id=spec.execution_id,
    )


def _stream_timings(
    started_at: float,
    tracker: StreamTracker,
    first_text: float | None = None,
    delivered_at: float | None = None,
) -> dict[str, float | None]:
    return {
        "first_heartbeat_ms": _elapsed_ms(
            started_at, tracker.first_heartbeat_at
        ),
        "first_meaningful_text_ms": _elapsed_ms(started_at, first_text),
        "delivered_ms": _elapsed_ms(started_at, delivered_at),
    }


async def _measure_stream_case(
    config: ExpertTurnConfig, case: ExpertTurnCase, runtime: _RuntimeDeps
) -> ExpertTurnMeasurement:
    stream = _dep("scripts.benchmark_streaming_api")
    started_at = runtime.clock()
    tracker = stream.StreamTracker()
    http_status: int | None = None
    try:
        async with asyncio.timeout(
            case.timeout_seconds or config.per_case_timeout_seconds
        ):
            async with runtime.client.stream(
                "POST",
                f"{config.base_url}{config.stream_path}",
                **stream.sse_request_kwargs(
                    config.api_key, config.model_id, case.question
                ),
            ) as resp:
                http_status = resp.status_code
                if http_status == 202:
                    ack = _elapsed_ms(started_at, runtime.clock())
                    return _build_measurement(
                        case,
                        _OutcomeSpec(
                            202, False, "running", {"accepted_ms": ack}
                        ),
                    )
                resp.raise_for_status()
                first_text = await stream.consume_sse_stream(
                    resp.aiter_lines(), tracker, runtime.clock
                )
        timings = _stream_timings(
            started_at, tracker, first_text, runtime.clock()
        )
        spec = _OutcomeSpec(http_status, True, "succeeded", timings)
    except (httpx.HTTPError, stream.SseProtocolError, TimeoutError) as exc:
        status, reason = stream.classify_stream_failure(exc, config.api_key)
        timings = _stream_timings(started_at, tracker, tracker.first_text_at)
        spec = _OutcomeSpec(http_status, False, status, timings, reason)
    return _build_measurement(case, spec)


def _route_payload(case: ExpertTurnCase) -> dict[str, Any]:
    default_tools = _dep("scripts._cli_bootstrap").DEFAULT_ROUTE_ALLOWED_TOOLS
    tools = case.allowed_tools or (
        (case.forced_tool,) if case.forced_tool else default_tools
    )
    body: dict[str, Any] = {
        "user_query": case.question,
        "allowed_tools": list(tools),
    }
    if case.forced_tool is not None:
        body["forced_tool"] = case.forced_tool
    return body


def _terminal_poll_outcome(
    body: Mapping[str, Any],
    started_at: float,
    polled_at: float,
    accepted_ms: float | None,
) -> _PollOutcome | None:
    status = str(body.get("status") or "").strip().lower()
    ack: dict[str, float | None] = {"accepted_ms": accepted_ms}
    if status in {"succeeded", "completed"}:
        timings = {**ack, "delivered_ms": _elapsed_ms(started_at, polled_at)}
        return True, "succeeded", timings, None
    if status in {"failed", "error"}:
        err = body.get("error")
        code = err.get("code") if isinstance(err, Mapping) else None
        return False, "failed", ack, str(code or "run_failed")
    if status in {"cancelled", "timed_out"}:
        return False, status, ack, f"run_{status}"
    if status in {"running", "pending", "queued", "accepted"}:
        return None
    return False, "incomplete", ack, f"unexpected_status:{status or 'empty'}"


async def _poll_once(
    runtime: _RuntimeDeps,
    poll_url: str,
    api_key: str,
    target: _PollTarget,
) -> _PollOutcome | None:
    req = runtime.client.build_request(
        "GET", poll_url, headers={"Authorization": f"Bearer {api_key}"}
    )
    response = await runtime.client.send(req)
    polled_at = runtime.clock()
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, Mapping):
        raise ValueError("run status payload must be a JSON object")
    return _terminal_poll_outcome(
        body, target.started_at, polled_at, target.accepted_ms
    )


async def _poll_until_terminal(
    config: ExpertTurnConfig,
    case: ExpertTurnCase,
    runtime: _RuntimeDeps,
    target: _PollTarget,
) -> ExpertTurnMeasurement:
    poll_url = f"{config.base_url}{config.runs_path_prefix}/{target.run_id}"
    outcome: _PollOutcome = (
        False,
        "timed_out",
        {"accepted_ms": target.accepted_ms},
        "poll_timeout",
    )
    while (runtime.clock() - target.started_at) < target.timeout_s:
        await runtime.sleeper(config.poll_interval_seconds)
        if (runtime.clock() - target.started_at) >= target.timeout_s:
            break
        polled = await _poll_once(runtime, poll_url, config.api_key, target)
        if polled is not None:
            outcome = polled
            break
    spec = _OutcomeSpec(202, *outcome, target.run_id, target.execution_id)
    return _build_measurement(case, spec)


def _decode_route_body(
    response: httpx.Response,
) -> tuple[Mapping[str, Any], str | None, str | None]:
    response.raise_for_status()
    body = response.json()
    if not isinstance(body, Mapping):
        raise ValueError("route response must be a JSON object")
    raw_run = body.get("run_id") or body.get("id")
    raw_exec = body.get("execution_id")
    return (
        body,
        raw_run if isinstance(raw_run, str) else None,
        raw_exec if isinstance(raw_exec, str) else None,
    )


async def _handle_route_response(
    config: ExpertTurnConfig,
    case: ExpertTurnCase,
    runtime: _RuntimeDeps,
    started_at: float,
    timeout_s: float,
) -> ExpertTurnMeasurement:
    response = await runtime.client.send(
        runtime.client.build_request(
            "POST",
            f"{config.base_url}{config.route_path}",
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
            json=_route_payload(case),
        )
    )
    responded_at = runtime.clock()
    body, run_id, exec_id = _decode_route_body(response)
    if response.status_code == 202:
        ack_ms = _elapsed_ms(started_at, responded_at) or 0.0
        if config.poll_terminal and run_id:
            return await _poll_until_terminal(
                config,
                case,
                runtime,
                _PollTarget(run_id, exec_id, started_at, ack_ms, timeout_s),
            )
        outcome: _PollOutcome = (
            False,
            "running",
            {"accepted_ms": ack_ms},
            None,
        )
    else:
        outcome = _terminal_poll_outcome(
            body, started_at, responded_at, None
        ) or (False, "running", {}, None)
    return _build_measurement(
        case, _OutcomeSpec(response.status_code, *outcome, run_id, exec_id)
    )


async def _measure_route_case(
    config: ExpertTurnConfig, case: ExpertTurnCase, runtime: _RuntimeDeps
) -> ExpertTurnMeasurement:
    started_at = runtime.clock()
    timeout_s = case.timeout_seconds or config.per_case_timeout_seconds
    try:
        async with asyncio.timeout(timeout_s):
            return await _handle_route_response(
                config, case, runtime, started_at, timeout_s
            )
    except (httpx.HTTPError, ValueError, TimeoutError) as exc:
        is_to = isinstance(exc, (httpx.TimeoutException, TimeoutError))
        san = _dep("scripts.benchmark_streaming_api").sanitize_error
        reason = "timeout" if is_to else san(exc, config.api_key)
        spec = _OutcomeSpec(
            None, False, "timed_out" if is_to else "failed", {}, reason
        )
        return _build_measurement(case, spec)


async def run_expert_turn_case(
    config: ExpertTurnConfig,
    case: ExpertTurnCase,
    semaphore: asyncio.Semaphore,
    runtime: _RuntimeDeps,
) -> ExpertTurnMeasurement:
    """Measure one expert turn inside the configured concurrency slot."""
    async with semaphore:
        if case.mode == "stream":
            return await _measure_stream_case(config, case, runtime)
        return await _measure_route_case(config, case, runtime)


def _group_counts(denom: Sequence[ExpertTurnMeasurement]) -> dict[str, Any]:
    count = len(denom)
    completed = sum(1 for r in denom if r.completed)
    failed = sum(1 for r in denom if r.terminal_status == "failed")
    cancelled = sum(1 for r in denom if r.terminal_status == "cancelled")
    timed_out = sum(1 for r in denom if r.terminal_status == "timed_out")
    incomplete = count - completed
    return {
        "sample_count": count,
        "completed_count": completed,
        "failed_count": failed,
        "cancelled_count": cancelled,
        "incomplete_count": incomplete,
        "timeout_count": timed_out,
        "completion_rate": completed / count if count else None,
        "failure_rate": failed / count if count else None,
        "cancelled_rate": cancelled / count if count else None,
        "incomplete_rate": incomplete / count if count else None,
        "timeout_rate": timed_out / count if count else None,
    }


def _metric_values(
    denom: Sequence[ExpertTurnMeasurement], field: str
) -> list[float]:
    if field == "delivered_ms":
        return [
            r.delivered_ms
            for r in denom
            if r.completed and r.delivered_ms is not None
        ]
    return [v for r in denom if (v := getattr(r, field)) is not None]


def _group_percentiles(
    denom: Sequence[ExpertTurnMeasurement],
) -> dict[str, float | None]:
    stats: dict[str, float | None] = {}
    pct = _dep("scripts.agent_routing_eval.runner").linear_percentile
    for name in (
        "first_heartbeat_ms",
        "first_meaningful_text_ms",
        "accepted_ms",
        "delivered_ms",
        "estimation_error_ms",
    ):
        vals = _metric_values(denom, name)
        stats[f"p50_{name}"] = pct(vals, 0.50)
        stats[f"p95_{name}"] = pct(vals, 0.95)
    abs_err = _metric_values(denom, "estimation_abs_error_ms")
    stats["mae_estimation_ms"] = (
        sum(abs_err) / len(abs_err) if abs_err else None
    )
    return stats


def _summarize_group(
    key: GroupKey,
    rows: Sequence[ExpertTurnMeasurement],
    missing_reason: str | None,
) -> GroupLatencySummary:
    intent, mode, cache_state = key
    denom = [row for row in rows if row.included_in_denominator]
    if not denom:
        return GroupLatencySummary(
            intent=intent,
            mode=mode,
            cache_state=cache_state,
            missing_group_reason=missing_reason
            or DEFAULT_MISSING_GROUP_REASON,
        )
    fields = {**_group_counts(denom), **_group_percentiles(denom)}
    return GroupLatencySummary(
        intent=intent, mode=mode, cache_state=cache_state, **fields
    )


def summarize_turn_measurements(
    measurements: Sequence[ExpertTurnMeasurement],
    *,
    expected_groups: Sequence[GroupKey] | None = None,
    missing_group_reasons: Mapping[GroupKey, str] | None = None,
    config_fingerprint: Mapping[str, Any] | None = None,
) -> ExpertTurnReport:
    """Aggregate per-case measurements by ``(intent, mode, cache_state)``."""
    grouped: dict[GroupKey, list[ExpertTurnMeasurement]] = {}
    for row in measurements:
        grouped.setdefault((row.intent, row.mode, row.cache_state), []).append(
            row
        )
    keys = list(expected_groups) if expected_groups is not None else []
    for key in grouped:
        if key not in keys:
            keys.append(key)
    if not keys:
        keys = list(DEFAULT_EXPECTED_GROUPS)
    reasons = missing_group_reasons or {}
    counts = _group_counts(
        [m for m in measurements if m.included_in_denominator]
    )
    return ExpertTurnReport(
        config_fingerprint=dict(config_fingerprint or {}),
        per_case=tuple(measurements),
        groups=tuple(
            _summarize_group(key, grouped.get(key, ()), reasons.get(key))
            for key in keys
        ),
        **counts,
    )


async def run_expert_turn_benchmark(
    config: ExpertTurnConfig,
    cases: Sequence[ExpertTurnCase],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    clock: Callable[[], float] = time.perf_counter,
    sleeper: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> ExpertTurnReport:
    """Run all expert-turn cases through one bounded HTTP client."""
    if not cases:
        err = _dep("scripts.benchmark_streaming_api").BenchmarkInputError
        raise err("benchmark requires at least one case")
    sem = asyncio.Semaphore(config.max_concurrency)
    limits = httpx.Limits(
        max_connections=config.max_concurrency,
        max_keepalive_connections=config.max_concurrency,
    )
    timeout = httpx.Timeout(config.per_case_timeout_seconds, connect=30.0)
    async with httpx.AsyncClient(
        limits=limits, timeout=timeout, transport=transport
    ) as client:
        rt = _RuntimeDeps(client=client, clock=clock, sleeper=sleeper)
        rows = await asyncio.gather(
            *(run_expert_turn_case(config, c, sem, rt) for c in cases)
        )
    return summarize_turn_measurements(
        rows,
        expected_groups=config.expected_groups,
        missing_group_reasons=config.missing_group_reasons,
        config_fingerprint=config.fingerprint(),
    )


def _evaluate_paired_quality(
    before: ExpertTurnMeasurement,
    after: ExpertTurnMeasurement,
    review: QualityReviewRecord | None,
    max_delta: float,
) -> tuple[float | None, float | None, float | None, str]:
    b_s = (
        review.before_score
        if review and review.before_score is not None
        else before.quality_score
    )
    a_s = (
        review.after_score
        if review and review.after_score is not None
        else after.quality_score
    )
    b_v = review.before_verdict if review else before.quality_verdict
    a_v = review.after_verdict if review else after.quality_verdict
    delta = a_s - b_s if b_s is not None and a_s is not None else None
    if (a_v == "fail" and b_v != "fail") or (
        delta is not None and delta < -max_delta
    ):
        return b_s, a_s, delta, "regressed"
    if a_v == "unreviewed" and delta is None:
        return b_s, a_s, delta, "unreviewed"
    return b_s, a_s, delta, "acceptable"


def _paired_verdict(flags: Mapping[str, bool]) -> str:
    if not flags["config_matched"]:
        return "config_mismatch"
    if flags["has_regression"]:
        return "rejected_quality_regression"
    if flags["require_review"] and flags["has_unreviewed"]:
        return "inconclusive_unreviewed"
    if not flags["completion_ok"]:
        return "rejected_completion_or_timeout"
    return "improved" if flags["speed_improved"] else "no_speedup"


def _median_primary_latency(report: ExpertTurnReport) -> float | None:
    delivered = [
        m.delivered_ms
        for m in report.per_case
        if m.completed and m.delivered_ms is not None
    ]
    vals = delivered or [
        m.first_meaningful_text_ms
        for m in report.per_case
        if m.first_meaningful_text_ms is not None
    ]
    return _dep("scripts.agent_routing_eval.runner").linear_percentile(
        vals, 0.50
    )


def _pair_one(
    b_row: ExpertTurnMeasurement,
    a_row: ExpertTurnMeasurement,
    review: QualityReviewRecord | None,
    max_delta: float,
) -> PairedCaseComparison:
    b_score, a_score, q_delta, q_status = _evaluate_paired_quality(
        b_row, a_row, review, max_delta
    )
    deliv_delta = (
        a_row.delivered_ms - b_row.delivered_ms
        if a_row.delivered_ms is not None and b_row.delivered_ms is not None
        else None
    )
    return PairedCaseComparison(
        case_id=b_row.case_id,
        intent=a_row.intent,
        mode=a_row.mode,
        cache_state=a_row.cache_state,
        before_delivered_ms=b_row.delivered_ms,
        after_delivered_ms=a_row.delivered_ms,
        delta_delivered_ms=deliv_delta,
        before_completed=b_row.completed,
        after_completed=a_row.completed,
        before_estimation_error_ms=b_row.estimation_error_ms,
        after_estimation_error_ms=a_row.estimation_error_ms,
        quality_before_score=b_score,
        quality_after_score=a_score,
        quality_delta=q_delta,
        quality_status=q_status,
    )


def _comparison_flags(
    before: ExpertTurnReport,
    after: ExpertTurnReport,
    paired: Sequence[PairedCaseComparison],
    require_review: bool,
) -> dict[str, bool]:
    b_p50 = _median_primary_latency(before)
    a_p50 = _median_primary_latency(after)
    return {
        "config_matched": before.config_fingerprint
        == after.config_fingerprint,
        "has_regression": any(p.quality_status == "regressed" for p in paired),
        "has_unreviewed": not paired
        or any(p.quality_status == "unreviewed" for p in paired),
        "require_review": require_review,
        "completion_ok": (after.completion_rate or 0.0)
        >= (before.completion_rate or 0.0)
        and (after.timeout_rate or 0.0) <= (before.timeout_rate or 0.0),
        "speed_improved": b_p50 is not None
        and a_p50 is not None
        and a_p50 < b_p50,
    }


def compare_paired_runs(
    before: ExpertTurnReport,
    after: ExpertTurnReport,
    *,
    quality_reviews: Mapping[str, QualityReviewRecord] | None = None,
    quality_reviewer: (
        Callable[
            [ExpertTurnMeasurement, ExpertTurnMeasurement], QualityReviewRecord
        ]
        | None
    ) = None,
    policy: QualityComparisonPolicy | None = None,
) -> PairedComparisonReport:
    """Compare before/after reports under identical config and quality gate."""
    active = policy or QualityComparisonPolicy()
    b_map = {m.case_id: m for m in before.per_case}
    a_map = {m.case_id: m for m in after.per_case}
    reviews = quality_reviews or {}
    paired = tuple(
        _pair_one(
            b_row,
            a_map[cid],
            (
                quality_reviewer(b_row, a_map[cid])
                if quality_reviewer
                else reviews.get(cid)
            ),
            active.max_acceptable_quality_delta,
        )
        for cid, b_row in b_map.items()
        if cid in a_map
    )
    flags = _comparison_flags(
        before, after, paired, active.require_quality_review
    )
    return PairedComparisonReport(
        config_matched=flags["config_matched"],
        max_acceptable_quality_delta=active.max_acceptable_quality_delta,
        speed_improved=flags["speed_improved"],
        completion_gate_passed=flags["completion_ok"],
        quality_gate_passed=not flags["has_regression"]
        and (not active.require_quality_review or not flags["has_unreviewed"]),
        overall_verdict=_paired_verdict(flags),
        before_summary=report_to_dict(before, include_per_case=False),
        after_summary=report_to_dict(after, include_per_case=False),
        paired_cases=paired,
    )


def report_to_dict(
    report: ExpertTurnReport, *, include_per_case: bool = True
) -> dict[str, Any]:
    """Convert an :class:`ExpertTurnReport` into a JSON-serializable dict."""
    return report.model_dump(
        mode="json", exclude=None if include_per_case else {"per_case"}
    )


def report_from_dict(payload: Mapping[str, Any]) -> ExpertTurnReport:
    """Reconstruct an :class:`ExpertTurnReport` from parsed JSON."""
    per_case = tuple(
        ExpertTurnMeasurement.model_validate(r)
        for r in payload.get("per_case", ())
    )
    return summarize_turn_measurements(
        per_case, config_fingerprint=payload.get("config_fingerprint") or {}
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse expert-turn benchmark CLI arguments."""
    stream = _dep("scripts.benchmark_streaming_api")
    p = argparse.ArgumentParser(description="Benchmark expert turn latency.")
    p.add_argument("--routing-dataset", type=Path)
    p.add_argument("--cases-json", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--compare-before", type=Path)
    p.add_argument("--compare-after", type=Path)
    p.add_argument("--quality-reviews-json", type=Path)
    p.add_argument("--base-url")
    p.add_argument("--api-key")
    p.add_argument("--model-id", default="phyto-chat")
    p.add_argument("--max-concurrency", default=4, type=stream.positive_int)
    p.add_argument(
        "--per-case-timeout", default=120.0, type=stream.positive_float
    )
    p.add_argument("--poll-interval", default=0.5, type=stream.positive_float)
    p.add_argument("--no-poll-terminal", action="store_true")
    p.add_argument("--max-acceptable-quality-delta", default=0.05, type=float)
    return p.parse_args(argv)


def _run_compare_cli(args: argparse.Namespace) -> int:
    boot = _dep("scripts._cli_bootstrap")
    reviews = (
        {
            r["case_id"]: QualityReviewRecord.model_validate(r)
            for r in boot.read_json_file(args.quality_reviews_json)
        }
        if args.quality_reviews_json is not None
        else {}
    )
    policy = QualityComparisonPolicy(
        max_acceptable_quality_delta=args.max_acceptable_quality_delta
    )
    comparison = compare_paired_runs(
        report_from_dict(boot.read_json_file(args.compare_before)),
        report_from_dict(boot.read_json_file(args.compare_after)),
        quality_reviews=reviews,
        policy=policy,
    )
    boot.write_json_output(args.output, comparison.model_dump(mode="json"))
    return 0 if comparison.overall_verdict == "improved" else 1


def _load_cli_cases(args: argparse.Namespace) -> tuple[ExpertTurnCase, ...]:
    if args.cases_json is not None:
        read = _dep("scripts._cli_bootstrap").read_json_file
        return tuple(
            ExpertTurnCase.model_validate(i) for i in read(args.cases_json)
        )
    if args.routing_dataset is not None:
        ds = _dep("scripts.agent_routing_eval.dataset")
        return cases_from_routing_dataset(
            ds.load_dataset(args.routing_dataset)
        )
    err = _dep("scripts.benchmark_streaming_api").BenchmarkInputError
    raise err("provide --cases-json, --routing-dataset, or comparison paths")


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Run expert-turn latency measurement or paired comparison."""
    args = parse_args(argv)
    if args.compare_before is not None and args.compare_after is not None:
        return _run_compare_cli(args)
    env = os.environ if environ is None else environ
    api_key = (
        env.get("PHYTOMNI_API_KEY", "")
        if args.api_key is None
        else args.api_key
    ).strip()
    base_url = str(args.base_url or "").strip().rstrip("/")
    if not base_url or not api_key:
        print("base URL and API key are required", file=sys.stderr)
        return 2
    err = _dep("scripts.benchmark_streaming_api").BenchmarkInputError
    try:
        cases = _load_cli_cases(args)
    except (err, OSError, ValueError, TypeError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    cfg = ExpertTurnConfig(
        base_url=base_url,
        api_key=api_key,
        model_id=args.model_id,
        max_concurrency=args.max_concurrency,
        per_case_timeout_seconds=args.per_case_timeout,
        poll_interval_seconds=args.poll_interval,
        poll_terminal=not args.no_poll_terminal,
    )
    report = asyncio.run(run_expert_turn_benchmark(cfg, cases))
    _dep("scripts._cli_bootstrap").write_json_output(
        args.output, report_to_dict(report)
    )
    return 0 if report.incomplete_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
