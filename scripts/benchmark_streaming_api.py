# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Benchmark input validation and utilities for streaming API requests."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import sys
import time
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

import httpx
from pydantic import BaseModel, ConfigDict, model_validator

if TYPE_CHECKING:
    from mcp_server_phytomni.api.openai_mapping import ClassifiedStreamFrame

REPO_ROOT = Path(__file__).resolve().parents[1]


@lru_cache(maxsize=1)
def _load_classify_sse_frame() -> Callable[[str | None, str], Any]:
    """Bootstrap offline placeholders and load ``classify_sse_frame``."""
    if (root := str(REPO_ROOT)) not in sys.path:
        sys.path.insert(0, root)
    loader = import_module("scripts._cli_bootstrap").load_cli_module
    classifier: Callable[[str | None, str], Any] = loader(
        "mcp_server_phytomni.api.openai_mapping"
    ).classify_sse_frame
    return classifier


_WORD_PATTERN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]|[A-Za-z0-9]+")


class BenchmarkInputError(ValueError):
    """Raised when benchmark configuration or query input is invalid."""


class SseProtocolError(ValueError):
    """Raised when a streaming data event violates the expected shape."""


@dataclass(frozen=True)
class StreamDelta:
    """Generated text extracted from one OpenAI-compatible SSE event."""

    reasoning_content: str = ""
    content: str = ""
    done: bool = False


@dataclass(frozen=True)
class BenchmarkConfig:
    """Validated benchmark runtime configuration."""

    max_concurrency: int
    query_file: Path
    base_url: str
    model_id: str
    api_key: str = field(repr=False)
    timeout_seconds: float = 600.0

    @property
    def endpoint(self) -> str:
        """Return the OpenAI-compatible Chat Completions endpoint."""
        return f"{self.base_url}/chat/completions"


@dataclass(frozen=True)
class QueryInput:
    """One query and its physical source-file line number."""

    line_number: int
    text: str


@dataclass(frozen=True)
class SseEvent:
    """One decoded SSE frame or keepalive comment line."""

    event: str | None
    data: str
    is_comment: bool = False


class QueryResult(BaseModel):
    """Terminal measurement or failure for one query."""

    model_config = ConfigDict(frozen=True)

    line_number: int
    duration: float
    ttft: float | None
    reasoning_text: str
    content_text: str
    word_count: int
    error: str | None
    first_heartbeat_ms: float | None = None
    first_meaningful_text_ms: float | None = None
    delivered_ms: float | None = None
    completed: bool = False
    terminal_status: str = ""
    failure_reason: str | None = None
    included_in_denominator: bool = True

    @model_validator(mode="after")
    def _populate_stage_defaults(self) -> QueryResult:
        if not self.terminal_status:
            if self.error is None:
                object.__setattr__(self, "completed", True)
                object.__setattr__(self, "terminal_status", "succeeded")
                if self.delivered_ms is None:
                    object.__setattr__(
                        self, "delivered_ms", self.duration * 1000.0
                    )
            else:
                object.__setattr__(self, "completed", False)
                object.__setattr__(self, "terminal_status", "failed")
                if self.failure_reason is None:
                    object.__setattr__(self, "failure_reason", self.error)
        if self.first_meaningful_text_ms is None and self.ttft is not None:
            object.__setattr__(
                self, "first_meaningful_text_ms", self.ttft * 1000.0
            )
        return self

    @property
    def success(self) -> bool:
        """Return whether the request produced a valid streamed reply."""
        return self.error is None


class BenchmarkSummary(BaseModel):
    """Aggregate measurements and request counts."""

    model_config = ConfigDict(frozen=True)

    average_ttft: float | None
    total_duration: float | None
    average_query_duration: float | None
    words_per_second: float | None
    success_count: int
    failure_count: int
    total_count: int = 0
    completion_rate: float | None = None
    timeout_count: int = 0
    cancelled_count: int = 0
    average_first_heartbeat_ms: float | None = None
    average_first_meaningful_text_ms: float | None = None
    average_delivered_ms: float | None = None


@dataclass(frozen=True)
class _StreamCapture:
    """Text and stage timestamps captured from one successful stream."""

    first_text_at: float
    reasoning_text: str
    content_text: str
    first_heartbeat_at: float | None = None
    terminal_status: str = "succeeded"


@dataclass
class StreamTracker:
    """Mutable per-stream stage tracker preserved across mid-stream errors."""

    first_heartbeat_at: float | None = None
    first_text_at: float | None = None
    saw_run_started: bool = False
    saw_terminal_frame: bool = False
    reasoning_parts: list[str] = field(default_factory=list)
    content_parts: list[str] = field(default_factory=list)


def count_words(text: str) -> int:
    """Count deterministic provider-independent generated word units."""
    return len(_WORD_PATTERN.findall(text))


async def iter_sse_events(
    lines: AsyncIterator[str],
) -> AsyncIterator[SseEvent]:
    """Yield SSE frames and keepalive comments preserving ``event:`` names."""
    event_name: str | None = None
    data_lines: list[str] = []
    async for line in lines:
        if line == "":
            if data_lines:
                yield SseEvent(
                    event=event_name,
                    data="\n".join(data_lines),
                    is_comment=False,
                )
                data_lines.clear()
            event_name = None
            continue
        if line.startswith(":"):
            yield SseEvent(
                event="comment",
                data=line[1:].strip(),
                is_comment=True,
            )
            continue
        field_name, separator, value = line.partition(":")
        if separator and value.startswith(" "):
            value = value[1:]
        if field_name == "event":
            event_name = value.strip() or None
        elif field_name == "data":
            data_lines.append(value)
    if data_lines:
        yield SseEvent(
            event=event_name,
            data="\n".join(data_lines),
            is_comment=False,
        )


async def iter_sse_data(
    lines: AsyncIterator[str],
) -> AsyncIterator[str]:
    """Yield complete SSE data values from decoded response lines."""
    async for frame in iter_sse_events(lines):
        if not frame.is_comment:
            yield frame.data


def _string_value(value: object) -> str:
    """Return a streamed text field only when it is a string."""
    return value if isinstance(value, str) else ""


def decode_stream_delta(data: str) -> StreamDelta | None:
    """Decode one complete SSE data value into a generated-text delta."""
    if data.strip() == "[DONE]":
        return StreamDelta(done=True)
    try:
        payload = json.loads(data)
    except json.JSONDecodeError as exc:
        raise SseProtocolError("malformed SSE JSON") from exc
    if not isinstance(payload, dict):
        raise SseProtocolError("SSE JSON must be an object")
    choices = payload.get("choices")
    if choices is None or choices == []:
        return None
    if not isinstance(choices, list) or not isinstance(choices[0], dict):
        raise SseProtocolError("SSE choices must contain an object")
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        raise SseProtocolError("SSE choice delta must be an object")
    return StreamDelta(
        reasoning_content=_string_value(delta.get("reasoning_content")),
        content=_string_value(delta.get("content")),
    )


def _apply_classified_frame(
    classified: ClassifiedStreamFrame,
    state: StreamTracker,
    clock: Callable[[], float],
) -> bool:
    """Apply one classified non-comment SSE frame to ``state``."""
    kind = classified.kind
    if kind in {"done", "terminal_success"}:
        state.saw_terminal_frame = True
        return kind == "done"
    if kind == "heartbeat":
        if state.first_heartbeat_at is None:
            state.first_heartbeat_at = clock()
        return False
    if kind == "terminal_error":
        raise SseProtocolError(classified.error or "stream run error")
    if kind == "control":
        if classified.event_name == "RunStarted":
            state.saw_run_started = True
    elif state.first_text_at is None:
        state.first_text_at = clock()
    if classified.reasoning_content:
        state.reasoning_parts.append(classified.reasoning_content)
    if classified.content:
        state.content_parts.append(classified.content)
    return False


def apply_stream_frame(
    frame: SseEvent,
    state: StreamTracker,
    clock: Callable[[], float],
) -> bool:
    """Process one SSE frame; return True when terminal ``[DONE]`` arrives."""
    if frame.is_comment:
        if state.first_heartbeat_at is None:
            state.first_heartbeat_at = clock()
        return False
    try:
        classified = _load_classify_sse_frame()(frame.event, frame.data)
    except ValueError as exc:
        raise SseProtocolError(str(exc)) from exc
    return _apply_classified_frame(classified, state, clock)


async def consume_sse_stream(
    lines: AsyncIterator[str],
    tracker: StreamTracker,
    clock: Callable[[], float],
) -> float:
    """Consume an SSE line iterator into ``tracker`` and return text clock."""
    async for frame in iter_sse_events(lines):
        if apply_stream_frame(frame, tracker, clock):
            break
    if tracker.saw_run_started and not tracker.saw_terminal_frame:
        raise SseProtocolError("stream disconnected before terminal frame")
    if tracker.first_text_at is None:
        raise SseProtocolError("stream contained no generated text")
    return tracker.first_text_at


def sse_request_kwargs(
    api_key: str, model_id: str, prompt: str
) -> dict[str, Any]:
    """Return headers and JSON payload for one streaming chat request."""
    return {
        "headers": {
            "Authorization": f"Bearer {api_key}",
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        },
        "json": {
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
        },
    }


async def _read_stream(
    config: BenchmarkConfig,
    query: QueryInput,
    client: httpx.AsyncClient,
    clock: Callable[[], float],
    *,
    state: StreamTracker | None = None,
) -> _StreamCapture:
    """Read one response stream and capture stage-separated timestamps."""
    tracker = state if state is not None else StreamTracker()
    req_kwargs = sse_request_kwargs(
        config.api_key, config.model_id, query.text
    )
    async with client.stream(
        "POST", config.endpoint, **req_kwargs
    ) as response:
        response.raise_for_status()
        first_text_at = await consume_sse_stream(
            response.aiter_lines(), tracker, clock
        )
    return _StreamCapture(
        first_text_at=first_text_at,
        reasoning_text="".join(tracker.reasoning_parts),
        content_text="".join(tracker.content_parts),
        first_heartbeat_at=tracker.first_heartbeat_at,
        terminal_status="succeeded",
    )


def sanitize_error(error: BaseException, api_key: str) -> str:
    """Return a bounded one-line error with the credential redacted."""
    message = str(error)
    if api_key:
        message = message.replace(api_key, "<redacted>")
    message = " ".join(message.split())
    if not message:
        message = type(error).__name__
    return message[:200]


def classify_stream_failure(
    exc: BaseException, api_key: str
) -> tuple[str, str]:
    """Map one stream exception to ``(terminal_status, failure_reason)``."""
    sanitized = sanitize_error(exc, api_key)
    if isinstance(exc, (httpx.TimeoutException, TimeoutError)):
        return "timed_out", "timeout"
    lowered = sanitized.lower()
    if "cancelled" in lowered:
        return "cancelled", "cancelled"
    if (
        isinstance(exc, (httpx.RemoteProtocolError, httpx.ReadError))
        or "disconnected" in lowered
    ):
        return "failed", "stream_disconnected"
    return "failed", sanitized


def _elapsed_ms(start: float, point: float | None) -> float | None:
    """Convert a monotonic clock delta into milliseconds."""
    return None if point is None else (point - start) * 1000.0


async def run_query(
    config: BenchmarkConfig,
    query: QueryInput,
    semaphore: asyncio.Semaphore,
    client: httpx.AsyncClient,
    *,
    clock: Callable[[], float] = time.perf_counter,
) -> QueryResult:
    """Run and measure one streaming request inside a concurrency slot."""
    async with semaphore:
        started_at = clock()
        state = StreamTracker()
        try:
            capture = await _read_stream(
                config, query, client, clock, state=state
            )
            finished_at = clock()
            duration = finished_at - started_at
            ttft = capture.first_text_at - started_at
            return QueryResult(
                line_number=query.line_number,
                duration=duration,
                ttft=ttft,
                reasoning_text=capture.reasoning_text,
                content_text=capture.content_text,
                word_count=count_words(capture.reasoning_text)
                + count_words(capture.content_text),
                error=None,
                first_heartbeat_ms=_elapsed_ms(
                    started_at, capture.first_heartbeat_at
                ),
                first_meaningful_text_ms=ttft * 1000.0,
                delivered_ms=duration * 1000.0,
                completed=True,
                terminal_status="succeeded",
                failure_reason=None,
                included_in_denominator=True,
            )
        except (httpx.HTTPError, SseProtocolError, TimeoutError) as exc:
            finished_at = clock()
            terminal_status, failure_reason = classify_stream_failure(
                exc, config.api_key
            )
            return QueryResult(
                line_number=query.line_number,
                duration=finished_at - started_at,
                ttft=None,
                reasoning_text="",
                content_text="",
                word_count=0,
                error=sanitize_error(exc, config.api_key),
                first_heartbeat_ms=_elapsed_ms(
                    started_at, state.first_heartbeat_at
                ),
                first_meaningful_text_ms=_elapsed_ms(
                    started_at, state.first_text_at
                ),
                delivered_ms=None,
                completed=False,
                terminal_status=terminal_status,
                failure_reason=failure_reason,
                included_in_denominator=True,
            )


def _mean_optional(values: Sequence[float | None]) -> float | None:
    """Return arithmetic mean of non-None values, or None when empty."""
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None


def summarize_results(
    results: Sequence[QueryResult],
    total_duration: float,
) -> BenchmarkSummary:
    """Aggregate measurements while retaining failures in the denominator."""
    denominator = [r for r in results if r.included_in_denominator]
    total_count = len(denominator)
    successful = [r for r in results if r.success]
    success_count = len(successful)
    failure_count = len(results) - success_count
    ttft_values = [r.ttft for r in successful if r.ttft is not None]
    average_ttft = (
        sum(ttft_values) / success_count
        if success_count and len(ttft_values) == success_count
        else None
    )
    average_query_duration = (
        sum(r.duration for r in successful) / success_count
        if success_count
        else None
    )
    words_per_second = (
        sum(r.word_count for r in successful) / total_duration
        if success_count and total_duration > 0
        else None
    )
    return BenchmarkSummary(
        average_ttft=average_ttft,
        total_duration=total_duration,
        average_query_duration=average_query_duration,
        words_per_second=words_per_second,
        success_count=success_count,
        failure_count=failure_count,
        total_count=total_count,
        completion_rate=(success_count / total_count if total_count else None),
        timeout_count=sum(
            1 for r in denominator if r.terminal_status == "timed_out"
        ),
        cancelled_count=sum(
            1 for r in denominator if r.terminal_status == "cancelled"
        ),
        average_first_heartbeat_ms=_mean_optional(
            [r.first_heartbeat_ms for r in denominator]
        ),
        average_first_meaningful_text_ms=_mean_optional(
            [r.first_meaningful_text_ms for r in denominator]
        ),
        average_delivered_ms=_mean_optional(
            [r.delivered_ms for r in successful]
        ),
    )


async def run_benchmark(
    config: BenchmarkConfig,
    queries: Sequence[QueryInput],
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[BenchmarkSummary, list[QueryResult]]:
    """Run every query through one bounded shared HTTP client."""
    if not queries:
        raise BenchmarkInputError("benchmark requires at least one query")
    semaphore = asyncio.Semaphore(config.max_concurrency)
    limits = httpx.Limits(
        max_connections=config.max_concurrency,
        max_keepalive_connections=config.max_concurrency,
    )
    timeout = httpx.Timeout(config.timeout_seconds, connect=30.0)
    async with httpx.AsyncClient(
        limits=limits,
        timeout=timeout,
        transport=transport,
    ) as client:
        started_at = clock()
        results = await asyncio.gather(
            *(
                run_query(
                    config,
                    query,
                    semaphore,
                    client,
                    clock=clock,
                )
                for query in queries
            )
        )
        total_duration = clock() - started_at
    return summarize_results(results, total_duration), list(results)


def positive_int(value: str) -> int:
    """Parse a strictly positive integer for argparse."""
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be an integer") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def positive_float(value: str) -> float:
    """Parse a strictly positive float for argparse."""
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a number") from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse benchmark command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Benchmark an OpenAI-compatible streaming API."
    )
    parser.add_argument(
        "--max-concurrency",
        required=True,
        type=positive_int,
    )
    parser.add_argument(
        "--query-file",
        required=True,
        type=Path,
    )
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--api-key")
    parser.add_argument(
        "--timeout-seconds",
        default=600.0,
        type=positive_float,
    )
    return parser.parse_args(argv)


def build_config(
    args: argparse.Namespace,
    environ: Mapping[str, str],
) -> BenchmarkConfig:
    """Validate parsed values and resolve the API-key environment fallback."""
    base_url = str(args.base_url).strip().rstrip("/")
    model_id = str(args.model_id).strip()
    raw_api_key = (
        environ.get("OPENAI_API_KEY", "")
        if args.api_key is None
        else args.api_key
    )
    api_key = str(raw_api_key).strip()
    if not base_url:
        raise BenchmarkInputError("base URL must not be blank")
    if not model_id:
        raise BenchmarkInputError("model ID must not be blank")
    if not api_key:
        raise BenchmarkInputError("API key must not be blank")
    return BenchmarkConfig(
        max_concurrency=args.max_concurrency,
        query_file=args.query_file,
        base_url=base_url,
        model_id=model_id,
        api_key=api_key,
        timeout_seconds=args.timeout_seconds,
    )


def read_queries(path: Path) -> list[QueryInput]:
    """Read non-blank UTF-8 lines while preserving line numbers."""
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise BenchmarkInputError(f"query file is not UTF-8: {path}") from exc
    except OSError as exc:
        raise BenchmarkInputError(
            f"query file is not readable: {path}"
        ) from exc

    queries = [
        QueryInput(line_number, line)
        for line_number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    if not queries:
        raise BenchmarkInputError("query file contains no queries")
    return queries


def _format_seconds(value: float | None) -> str:
    """Format one optional duration for the fixed CLI output."""
    return "N/A" if value is None else f"{value:.3f} s"


def _format_rate(value: float | None) -> str:
    """Format one optional word-throughput value."""
    return "N/A" if value is None else f"{value:.2f}"


def print_summary(
    summary: BenchmarkSummary,
    *,
    stream: TextIO | None = None,
) -> None:
    """Print exactly the four requested aggregate metrics."""
    target = sys.stdout if stream is None else stream
    print(
        f"平均首 Token 时间: {_format_seconds(summary.average_ttft)}",
        file=target,
    )
    print(f"总时长: {_format_seconds(summary.total_duration)}", file=target)
    print(
        "单个 query 平均时间: "
        f"{_format_seconds(summary.average_query_duration)}",
        file=target,
    )
    print(f"总词数/s: {_format_rate(summary.words_per_second)}", file=target)


def print_failures(
    results: Sequence[QueryResult],
    *,
    stream: TextIO | None = None,
) -> None:
    """Print line-number-only failures and counts to standard error."""
    target = sys.stderr if stream is None else stream
    failures = [result for result in results if not result.success]
    for result in failures:
        reason = result.error or "unknown error"
        print(f"query line {result.line_number} failed: {reason}", file=target)
    if failures:
        success_count = len(results) - len(failures)
        print(
            f"成功 {success_count}/{len(results)}，失败 {len(failures)}",
            file=target,
        )


def main(
    argv: Sequence[str] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Run the benchmark CLI and return its process exit status."""
    args = parse_args(argv)
    environment = os.environ if environ is None else environ
    try:
        config = build_config(args, environment)
        queries = read_queries(config.query_file)
    except BenchmarkInputError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    try:
        summary, results = asyncio.run(run_benchmark(config, queries))
    except KeyboardInterrupt:
        print("benchmark interrupted", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError, TypeError, OSError):
        print_summary(
            BenchmarkSummary(
                average_ttft=None,
                total_duration=None,
                average_query_duration=None,
                words_per_second=None,
                success_count=0,
                failure_count=len(queries),
            )
        )
        print("benchmark failed unexpectedly", file=sys.stderr)
        print(
            f"成功 0/{len(queries)}，失败 {len(queries)}",
            file=sys.stderr,
        )
        return 1

    print_summary(summary)
    print_failures(results)
    return 1 if summary.failure_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
