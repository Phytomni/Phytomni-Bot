# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the stage-separated expert-turn latency benchmark."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from scripts import benchmark_expert_turn as expert_bench
from scripts._cli_bootstrap import DEFAULT_ROUTE_ALLOWED_TOOLS
from scripts.agent_routing_eval.dataset import AgentRoutingCase
from tests.support.contract_fixtures import load_contract_json

from mcp_server_phytomni.api.openai_mapping import (
    classify_agui_event,
    classify_sse_frame,
)
from mcp_server_phytomni.api.schemas import ExpertQueryRequest
from mcp_server_phytomni.mcp.result_formatting import (
    AguiEvent,
    custom,
    run_error,
    run_finished,
    run_started,
    step_started,
    text_message_content,
    text_message_end,
    text_message_start,
)

pytestmark = pytest.mark.unit


class _AsyncChunks(httpx.AsyncByteStream):
    """Yield deterministic SSE chunks for fake transport tests."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        """Close the in-memory stream."""


async def _noop_sleep(_seconds: float) -> None:
    """Instant async sleeper for fake-clock polling tests."""


def _config(*, poll_terminal: bool = True) -> expert_bench.ExpertTurnConfig:
    """Return a minimal sanitized config for transport tests."""
    return expert_bench.ExpertTurnConfig(
        base_url="https://example.invalid",
        api_key="top-secret",
        model_id="phyto-chat",
        max_concurrency=1,
        per_case_timeout_seconds=60.0,
        poll_interval_seconds=0.5,
        poll_terminal=poll_terminal,
        workload_digest="sha256:test",
    )


async def test_ack_and_heartbeat_are_not_delivery() -> None:
    """Verify heartbeat, HTTP 202 ack, terminal delivery, and disconnect."""
    contract = load_contract_json(
        "expert-intent-routing", "stream_and_timing_samples.json"
    )
    by_id = {s["sample_id"]: s for s in contract["samples"]}

    # 1. heartbeat_then_text (stream)
    def hb_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_AsyncChunks(
                [
                    b": heartbeat\n\n",
                    (
                        b'event: TextMessageContent\ndata: {"type":'
                        b'"TextMessageContent","delta":"advice"}\n\n'
                    ),
                    (
                        b'event: RunFinished\ndata: {"type":"RunFinished",'
                        b'"run_id":"r1"}\n\n'
                    ),
                    b"data: [DONE]\n\n",
                ]
            ),
        )

    hb_report = await expert_bench.run_expert_turn_benchmark(
        _config(),
        [
            expert_bench.ExpertTurnCase(
                case_id="heartbeat_then_text",
                question="How should I design this?",
                intent="advice",
                mode="stream",
                cache_state="cold",
            )
        ],
        transport=httpx.MockTransport(hb_handler),
        clock=iter((0.0, 0.120, 0.840, 1.450)).__next__,
        sleeper=_noop_sleep,
    )
    hb_row = hb_report.per_case[0]
    assert hb_row.first_heartbeat_ms == pytest.approx(
        by_id["heartbeat_then_text"]["first_heartbeat_ms"]
    )
    assert hb_row.first_meaningful_text_ms == pytest.approx(
        by_id["heartbeat_then_text"]["first_meaningful_text_ms"]
    )
    assert hb_row.delivered_ms == pytest.approx(
        by_id["heartbeat_then_text"]["delivered_ms"]
    )
    assert hb_row.completed is True
    assert hb_row.terminal_status == "succeeded"

    # 2. http_202_accepted_only
    def ack_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            202,
            json={"run_id": "run-ack-1", "status": "running"},
        )

    ack_report = await expert_bench.run_expert_turn_benchmark(
        _config(poll_terminal=False),
        [
            expert_bench.ExpertTurnCase(
                case_id="http_202_accepted_only",
                question="Run DigitalDesignAgent",
                intent="execute",
                mode="async",
                cache_state="cold",
            )
        ],
        transport=httpx.MockTransport(ack_handler),
        clock=iter((10.0, 10.310)).__next__,
        sleeper=_noop_sleep,
    )
    ack_row = ack_report.per_case[0]
    assert ack_row.http_status == 202
    assert ack_row.accepted_ms == pytest.approx(
        by_id["http_202_accepted_only"]["accepted_ms"]
    )
    assert ack_row.delivered_ms is None
    assert ack_row.completed is False
    assert ack_row.terminal_status == "running"
    assert ack_row.included_in_denominator is True

    # 3. terminal_succeeded (202 -> running -> succeeded)
    poll_calls = 0

    def term_handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_calls
        if request.method == "POST":
            return httpx.Response(
                202, json={"run_id": "run-term-1", "status": "running"}
            )
        poll_calls += 1
        if poll_calls == 1:
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(200, json={"status": "succeeded"})

    term_report = await expert_bench.run_expert_turn_benchmark(
        _config(poll_terminal=True),
        [
            expert_bench.ExpertTurnCase(
                case_id="terminal_succeeded",
                question="Run DeepGenomeAgent",
                intent="execute",
                mode="async",
                cache_state="warm",
            )
        ],
        transport=httpx.MockTransport(term_handler),
        # start=0.0, post_resp=0.295, check1=1.0, check2=1.0, poll1=20.0,
        # check3=20.0, check4=20.0, poll2=48.2
        clock=iter((0.0, 0.295, 1.0, 1.0, 20.0, 20.0, 20.0, 48.200)).__next__,
        sleeper=_noop_sleep,
    )
    term_row = term_report.per_case[0]
    assert term_row.accepted_ms == pytest.approx(
        by_id["terminal_succeeded"]["accepted_ms"]
    )
    assert term_row.delivered_ms == pytest.approx(
        by_id["terminal_succeeded"]["delivered_ms"]
    )
    assert term_row.completed is True
    assert term_row.terminal_status == "succeeded"

    # 4. failed_or_disconnected (heartbeat then disconnect)
    def disc_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream=_AsyncChunks(
                [
                    (
                        b'event: RunStarted\ndata: {"type":"RunStarted",'
                        b'"run_id":"r4"}\n\n'
                    ),
                    b": heartbeat\n\n",
                ]
            ),
        )

    disc_report = await expert_bench.run_expert_turn_benchmark(
        _config(),
        [
            expert_bench.ExpertTurnCase(
                case_id="failed_or_disconnected",
                question="Run and disconnect",
                intent="execute",
                mode="stream",
                cache_state="cold",
            )
        ],
        transport=httpx.MockTransport(disc_handler),
        clock=iter((0.0, 0.150)).__next__,
        sleeper=_noop_sleep,
    )
    disc_row = disc_report.per_case[0]
    assert disc_row.first_heartbeat_ms == pytest.approx(
        by_id["failed_or_disconnected"]["first_heartbeat_ms"]
    )
    assert disc_row.first_meaningful_text_ms is None
    assert disc_row.delivered_ms is None
    assert disc_row.completed is False
    assert disc_row.terminal_status == "failed"
    assert disc_row.failure_reason == "stream_disconnected"
    assert disc_row.included_in_denominator is True


async def test_per_case_timeout_keeps_case_in_denominator() -> None:
    """Per-case poll timeout marks timed_out and stays in denominator."""

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(
                202, json={"run_id": "run-to-1", "status": "running"}
            )
        return httpx.Response(200, json={"status": "running"})

    report = await expert_bench.run_expert_turn_benchmark(
        _config(),
        [
            expert_bench.ExpertTurnCase(
                case_id="case-timeout",
                question="Long job",
                intent="execute",
                mode="async",
                cache_state="cold",
                timeout_seconds=5.0,
            )
        ],
        transport=httpx.MockTransport(handler),
        clock=iter((0.0, 0.250, 1.0, 6.0)).__next__,
        sleeper=_noop_sleep,
    )

    row = report.per_case[0]
    assert row.accepted_ms == pytest.approx(250.0)
    assert row.delivered_ms is None
    assert row.completed is False
    assert row.terminal_status == "timed_out"
    assert row.failure_reason == "poll_timeout"
    assert row.included_in_denominator is True
    assert report.sample_count == 1
    assert report.timeout_count == 1
    assert report.completion_rate == pytest.approx(0.0)
    assert report.timeout_rate == pytest.approx(1.0)


def test_group_summary_counts_percentiles_and_missing_bucket_reasons() -> None:
    """Group by (intent, mode, cache_state) and explain empty buckets."""
    measurements = [
        expert_bench.ExpertTurnMeasurement(
            case_id="c1",
            sample_id="c1",
            intent="advice",
            mode="stream",
            cache_state="cold",
            http_status=200,
            first_heartbeat_ms=100.0,
            first_meaningful_text_ms=300.0,
            delivered_ms=900.0,
            completed=True,
            terminal_status="succeeded",
            estimated_ms=800.0,
            estimation_error_ms=100.0,
            estimation_abs_error_ms=100.0,
        ),
        expert_bench.ExpertTurnMeasurement(
            case_id="c2",
            sample_id="c2",
            intent="advice",
            mode="stream",
            cache_state="cold",
            http_status=200,
            first_heartbeat_ms=200.0,
            first_meaningful_text_ms=500.0,
            delivered_ms=1100.0,
            completed=True,
            terminal_status="succeeded",
            estimated_ms=1200.0,
            estimation_error_ms=-100.0,
            estimation_abs_error_ms=100.0,
        ),
        expert_bench.ExpertTurnMeasurement(
            case_id="c3",
            sample_id="c3",
            intent="execute",
            mode="async",
            cache_state="cold",
            http_status=202,
            accepted_ms=250.0,
            delivered_ms=None,
            completed=False,
            terminal_status="cancelled",
        ),
        expert_bench.ExpertTurnMeasurement(
            case_id="c4",
            sample_id="c4",
            intent="execute",
            mode="async",
            cache_state="cold",
            http_status=202,
            accepted_ms=350.0,
            delivered_ms=None,
            completed=False,
            terminal_status="failed",
        ),
    ]
    report = expert_bench.summarize_turn_measurements(
        measurements,
        expected_groups=(
            ("advice", "stream", "cold"),
            ("advice", "stream", "warm"),
            ("execute", "async", "cold"),
        ),
        missing_group_reasons={
            ("advice", "stream", "warm"): "warm_cache_run_not_scheduled"
        },
    )

    groups = {(g.intent, g.mode, g.cache_state): g for g in report.groups}
    advice_cold = groups[("advice", "stream", "cold")]
    assert advice_cold.sample_count == 2
    assert advice_cold.completed_count == 2
    assert advice_cold.p50_first_meaningful_text_ms == pytest.approx(400.0)
    assert advice_cold.p50_delivered_ms == pytest.approx(1000.0)
    assert advice_cold.p95_delivered_ms == pytest.approx(1090.0)
    assert advice_cold.mae_estimation_ms == pytest.approx(100.0)
    assert advice_cold.missing_group_reason is None

    advice_warm = groups[("advice", "stream", "warm")]
    assert advice_warm.sample_count == 0
    assert advice_warm.p50_delivered_ms is None
    assert advice_warm.missing_group_reason == "warm_cache_run_not_scheduled"

    exec_cold = groups[("execute", "async", "cold")]
    assert exec_cold.sample_count == 2
    assert exec_cold.completed_count == 0
    assert exec_cold.cancelled_count == 1
    assert exec_cold.failed_count == 1
    assert exec_cold.incomplete_count == 2
    assert exec_cold.p50_accepted_ms == pytest.approx(300.0)
    assert exec_cold.p50_delivered_ms is None
    assert exec_cold.completion_rate == pytest.approx(0.0)


def test_cases_from_routing_dataset_reuses_ids_and_estimation_error() -> None:
    """Reuse AgentRoutingCase IDs and verify ETA estimation error math."""
    routing_cases = [
        AgentRoutingCase.model_validate(
            {
                "case_id": "dev-chat-001",
                "question": "What is rice blast?",
                "expected_agent": "ChatAgent",
                "expected_core_args": {"user_query": "What is rice blast?"},
                "language": "en",
                "source": {
                    "kind": "authored_chat",
                    "category": "general_knowledge",
                    "rationale": "Synthetic routing fixture.",
                },
                "transformation": {"kind": "authored_chat"},
            }
        ),
        AgentRoutingCase.model_validate(
            {
                "case_id": "dev-design-001",
                "question": "Design promoter for Os01g0100100.",
                "expected_agent": "DigitalDesignAgent",
                "expected_core_args": {"gene_id": "Os01g0100100"},
                "language": "en",
                "source": {
                    "kind": "authored_chat",
                    "category": "general_knowledge",
                    "rationale": "Synthetic routing fixture.",
                },
                "transformation": {"kind": "authored_chat"},
            }
        ),
    ]
    turn_cases = expert_bench.cases_from_routing_dataset(
        routing_cases,
        estimated_ms_by_case={"dev-design-001": 1000.0},
    )
    assert [c.case_id for c in turn_cases] == [
        "dev-chat-001",
        "dev-design-001",
    ]
    assert turn_cases[0].intent == "advice"
    assert turn_cases[0].mode == "stream"
    assert turn_cases[1].intent == "execute"
    assert turn_cases[1].mode == "async"
    assert turn_cases[1].estimated_ms == 1000.0


def _report_for_pair(
    delivered_ms: float,
    *,
    completed: bool = True,
    terminal_status: str = "succeeded",
    model_id: str = "phyto-chat",
) -> expert_bench.ExpertTurnReport:
    """Build a single-case report for paired comparison tests."""
    return expert_bench.summarize_turn_measurements(
        [
            expert_bench.ExpertTurnMeasurement(
                case_id="case-1",
                sample_id="case-1",
                intent="execute",
                mode="async",
                cache_state="cold",
                http_status=202,
                accepted_ms=200.0,
                delivered_ms=delivered_ms if completed else None,
                completed=completed,
                terminal_status=terminal_status,
                estimated_ms=1000.0,
                estimation_error_ms=(
                    delivered_ms - 1000.0 if completed else None
                ),
                estimation_abs_error_ms=(
                    abs(delivered_ms - 1000.0) if completed else None
                ),
            )
        ],
        config_fingerprint={"model_id": model_id, "max_concurrency": 1},
    )


def test_paired_comparison_blocks_speed_only_superiority() -> None:
    """Speedup never overrides quality regression, missing review, or drops."""
    before = _report_for_pair(2000.0)
    faster_after = _report_for_pair(500.0)

    # 1. Quality regression blocks superiority despite 4x speedup
    regressed = expert_bench.compare_paired_runs(
        before,
        faster_after,
        quality_reviews={
            "case-1": expert_bench.QualityReviewRecord(
                case_id="case-1",
                before_score=0.90,
                after_score=0.70,
                before_verdict="pass",
                after_verdict="fail",
            )
        },
        policy=expert_bench.QualityComparisonPolicy(
            max_acceptable_quality_delta=0.05
        ),
    )
    assert regressed.config_matched is True
    assert regressed.speed_improved is True
    assert regressed.quality_gate_passed is False
    assert regressed.overall_verdict == "rejected_quality_regression"

    # 2. Missing quality review cannot declare superiority
    unreviewed = expert_bench.compare_paired_runs(
        before,
        faster_after,
        policy=expert_bench.QualityComparisonPolicy(
            require_quality_review=True
        ),
    )
    assert unreviewed.overall_verdict == "inconclusive_unreviewed"

    # 3. Acceptable quality + maintained completion -> improved
    improved = expert_bench.compare_paired_runs(
        before,
        faster_after,
        quality_reviewer=lambda _b, _a: expert_bench.QualityReviewRecord(
            case_id="case-1",
            before_score=0.90,
            after_score=0.88,
            before_verdict="pass",
            after_verdict="pass",
        ),
        policy=expert_bench.QualityComparisonPolicy(
            max_acceptable_quality_delta=0.05
        ),
    )
    assert improved.quality_gate_passed is True
    assert improved.completion_gate_passed is True
    assert improved.overall_verdict == "improved"

    # 4. Worse completion/timeout rate blocks superiority
    worse_completion = expert_bench.compare_paired_runs(
        before,
        _report_for_pair(0.0, completed=False, terminal_status="timed_out"),
        quality_reviews={
            "case-1": expert_bench.QualityReviewRecord(
                case_id="case-1",
                before_score=0.90,
                after_score=0.90,
                before_verdict="pass",
                after_verdict="pass",
            )
        },
    )
    assert worse_completion.completion_gate_passed is False
    assert worse_completion.overall_verdict == "rejected_completion_or_timeout"

    # 5. Config mismatch flagged explicitly
    mismatch = expert_bench.compare_paired_runs(
        before,
        _report_for_pair(500.0, model_id="other-model"),
    )
    assert mismatch.config_matched is False
    assert mismatch.overall_verdict == "config_mismatch"


def test_cli_paired_comparison_writes_json_report(tmp_path: Path) -> None:
    """CLI --compare-before/--compare-after compares saved reports cleanly."""
    before_path = tmp_path / "before.json"
    after_path = tmp_path / "after.json"
    reviews_path = tmp_path / "reviews.json"
    out_path = tmp_path / "comparison.json"

    before_path.write_text(
        json.dumps(expert_bench.report_to_dict(_report_for_pair(2000.0))),
        encoding="utf-8",
    )
    after_path.write_text(
        json.dumps(expert_bench.report_to_dict(_report_for_pair(800.0))),
        encoding="utf-8",
    )
    reviews_path.write_text(
        json.dumps(
            [
                {
                    "case_id": "case-1",
                    "before_score": 0.90,
                    "after_score": 0.90,
                    "before_verdict": "pass",
                    "after_verdict": "pass",
                }
            ]
        ),
        encoding="utf-8",
    )

    code = expert_bench.main(
        [
            "--compare-before",
            str(before_path),
            "--compare-after",
            str(after_path),
            "--quality-reviews-json",
            str(reviews_path),
            "--max-acceptable-quality-delta",
            "0.05",
            "--output",
            str(out_path),
        ]
    )
    assert code == 0
    payload: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8"))
    assert payload["overall_verdict"] == "improved"
    assert payload["speed_improved"] is True
    assert payload["quality_gate_passed"] is True


def test_classify_agui_and_sse_frames_separates_protocol_roles() -> None:
    """Verify AG-UI and OpenAI SSE frame classification across all kinds."""
    assert classify_agui_event(AguiEvent(type="Heartbeat", data={})).kind == (
        "heartbeat"
    )
    assert classify_agui_event(custom("heartbeat", {})).kind == "heartbeat"
    assert classify_agui_event(custom("phyto.context_staged", {})).kind == (
        "control"
    )
    assert classify_agui_event(text_message_content("m1", "   ")).kind == (
        "heartbeat"
    )
    assert classify_agui_event(text_message_content("m1", "hi")).kind == (
        "meaningful_text"
    )
    assert classify_agui_event(run_started("r1", None)).kind == "control"
    assert classify_agui_event(step_started("plan")).kind == "control"
    assert classify_agui_event(text_message_start("m1")).kind == "control"
    assert classify_agui_event(text_message_end("m1")).kind == "control"
    assert classify_agui_event(run_finished("r1")).kind == "terminal_success"
    assert classify_agui_event(run_error("err", "boom")).kind == (
        "terminal_error"
    )
    assert classify_agui_event(
        AguiEvent(type="FutureEvent", data={})
    ).kind == ("control")

    assert classify_sse_frame(None, "[DONE]").kind == "done"
    assert classify_sse_frame(None, ": keepalive").kind == "heartbeat"
    assert (
        classify_sse_frame(None, '{"choices":[],"heartbeat":true}').kind
        == "heartbeat"
    )
    assert classify_sse_frame(None, '{"choices":[]}').kind == "control"
    assert (
        classify_sse_frame(None, '{"choices":[{"delta":{}}]}').kind
        == "heartbeat"
    )
    assert (
        classify_sse_frame(
            None, '{"choices":[{"delta":{"heartbeat":true}}]}'
        ).kind
        == "heartbeat"
    )
    assert classify_sse_frame(None, '{"heartbeat":true}').kind == "heartbeat"
    assert classify_sse_frame(None, '{"meta":"ok"}').kind == "control"

    for bad in ("{bad", "[]", '{"choices":{}}', '{"choices":[{"delta":1}]}'):
        with pytest.raises(ValueError):
            classify_sse_frame(None, bad)


async def test_route_payload_satisfies_expert_query_request_schema() -> None:
    """Async route requests always send valid ``allowed_tools``."""
    sent_bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sent_bodies.append(body)
        ExpertQueryRequest.model_validate(body)
        return httpx.Response(200, json={"status": "succeeded"})

    cases = (
        expert_bench.ExpertTurnCase(
            case_id="default-tools",
            question="Explain Os01g0100100.",
            intent="execute",
            mode="async",
        ),
        expert_bench.ExpertTurnCase(
            case_id="forced-only",
            question="Explain Hd1.",
            intent="execute",
            mode="async",
            forced_tool="ChatAgent",
        ),
        expert_bench.ExpertTurnCase(
            case_id="explicit-tools",
            question="Query rice table.",
            intent="execute",
            mode="async",
            allowed_tools=("DataAgent", "ChatAgent"),
        ),
    )
    report = await expert_bench.run_expert_turn_benchmark(
        _config(),
        cases,
        transport=httpx.MockTransport(handler),
        clock=iter((0.0, 0.1, 0.2, 0.3, 0.4, 0.5)).__next__,
        sleeper=_noop_sleep,
    )
    assert report.completed_count == 3
    assert sent_bodies[0]["allowed_tools"] == list(DEFAULT_ROUTE_ALLOWED_TOOLS)
    assert sent_bodies[1]["allowed_tools"] == ["ChatAgent"]
    assert sent_bodies[1]["forced_tool"] == "ChatAgent"
    assert sent_bodies[2]["allowed_tools"] == ["DataAgent", "ChatAgent"]
