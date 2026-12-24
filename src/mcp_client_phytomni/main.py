# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Command-line entrypoint for the Phytomni MCP client.

This module exposes `main` for the installed CLI. Private helpers build the
argument parser, parse JSON tool arguments, list MCP tools, and call a
selected tool through `PhytomniMcpClient`.
"""

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, NoReturn, cast

from mcp_server_phytomni.contracts.genome_delivery import (
    build_consumer_negotiation,
    build_control_params_payload,
)

from .call_output import render_call_output, render_verification_summary
from .claim_reader import (
    AnswerIdentity,
    is_stale_revision,
    validate_verification_request_mapping,
)
from .client import PhytomniMcpClient, server_command_from_target
from .http_client import (
    HttpClientError,
    PhytomniHttpClient,
    RunSnapshot,
    VerifiedRunEvidence,
)

_UNSUCCESSFUL = frozenset({"failed", "cancelled"})


def main() -> NoReturn:
    """Run the command-line client.

    Returns:
        Never returns; exits with the asynchronous command's status code.
    """
    raise SystemExit(asyncio.run(_main()))


async def _main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI arguments and run the selected command.

    Args:
        argv: Optional argument sequence; ``None`` reads the process argv.

    Returns:
        Process-style exit code. HTTP command failures return ``2`` while
        failed remote runs return ``1``; existing stdio success paths return
        ``0``.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command in {"submit", "status", "follow"}:
        return await _run_http_command(args)

    command = server_command_from_target(args.server)
    async with PhytomniMcpClient(command) as client:
        if args.command == "list-tools":
            tools = [
                {
                    "name": str(getattr(tool.name, "value", tool.name)),
                    "description": tool.description,
                    "input_schema": tool.inputSchema,
                }
                for tool in await client.list_tools()
            ]
            print(json.dumps(tools, ensure_ascii=False, indent=2))
            return 0

        if args.command == "call":
            parsed_args = _json_object(args.arguments)
            controls = _build_delivery_controls(args, parsed_args)
            if controls is not None:
                parsed_args = {**parsed_args, "delivery_controls": controls}
            verification = _build_verification_request(args, parsed_args)
            call_kwargs: dict[str, Any] = {}
            if verification is not None:
                call_kwargs["verification"] = verification
            result = await client.call_tool(
                args.tool_name,
                parsed_args,
                **call_kwargs,
            )
            verified_claims = getattr(result, "verified_claims", None)
            try:
                print(
                    render_call_output(
                        result.formatted,
                        verified_claims=verified_claims,
                        claim_delivery_error=getattr(
                            result, "claim_delivery_error", None
                        ),
                    )
                )
            finally:
                _cleanup_verified(verified_claims)
            return 0

    parser.error(f"Unsupported command: {args.command}")


def _build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser."""
    parser = argparse.ArgumentParser(
        description="Call tools exposed by the Phytomni MCP server."
    )
    parser.add_argument(
        "--server",
        default="mcp_server_phytomni.server",
        help="Python file, JS file, or module name for the MCP server.",
    )
    parser.add_argument(
        "--api-url",
        default=None,
        help="HTTP API base URL (defaults to PHYTOMNI_API_URL).",
    )
    parser.add_argument(
        "--delivery-contract-version",
        default=None,
        help="Optional explicit delivery contract version for HTTP calls.",
    )
    parser.add_argument(
        "--confirm-delivery-contract",
        action="store_true",
        default=False,
        help="Explicitly confirm compatibility with the delivery contract.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("list-tools", help="List available MCP tools.")

    call_parser = subparsers.add_parser("call", help="Call one MCP tool.")
    call_parser.add_argument("tool_name", help="Name of the MCP tool to call.")
    call_parser.add_argument(
        "arguments",
        nargs="?",
        default="{}",
        help="JSON object containing tool arguments (omit for recheck).",
    )
    _add_verification_args(call_parser)
    _add_delivery_control_args(call_parser)

    submit_parser = subparsers.add_parser(
        "submit", help="Submit an asynchronous HTTP agent run."
    )
    submit_parser.add_argument("agent", help="HTTP agent slug.")
    submit_parser.add_argument(
        "arguments",
        nargs="?",
        default="{}",
        help="JSON object containing agent arguments (omit for recheck).",
    )
    _add_verification_args(submit_parser)
    _add_delivery_control_args(submit_parser)

    status_parser = subparsers.add_parser(
        "status", help="Read one asynchronous HTTP run snapshot."
    )
    status_parser.add_argument("run_id", help="Owner-scoped HTTP run id.")
    status_parser.add_argument(
        "--execution-id",
        default=None,
        help="Optional V2 execution id for target-content evidence reads.",
    )

    follow_parser = subparsers.add_parser(
        "follow", help="Follow one asynchronous HTTP run to completion."
    )
    follow_parser.add_argument("run_id", help="Owner-scoped HTTP run id.")
    follow_parser.add_argument(
        "--execution-id",
        default=None,
        help="Optional V2 execution id for target-content evidence reads.",
    )
    follow_parser.add_argument(
        "--poll-interval",
        type=float,
        default=5.0,
        help="Seconds between status reads (default: 5.0).",
    )
    follow_parser.add_argument(
        "--wait-timeout",
        type=float,
        default=3600.0,
        help="Maximum local wait in seconds (default: 3600.0).",
    )
    return parser


def _add_verification_args(parser: argparse.ArgumentParser) -> None:
    """Attach explicit C3 verification CLI options without touching query."""
    parser.add_argument(
        "--verification-mode",
        choices=("auto", "all", "selected"),
        default=None,
        help="Explicit C3 verification mode.",
    )
    parser.add_argument(
        "--verification-section",
        action="append",
        default=None,
        help="Target section id for --verification-mode selected.",
    )
    parser.add_argument(
        "--verification-quote",
        action="append",
        default=None,
        help="Target quote text for --verification-mode selected.",
    )
    parser.add_argument(
        "--verification-claim-id",
        action="append",
        default=None,
        help="Target claim id for --verification-mode selected.",
    )
    parser.add_argument(
        "--verification-supplement",
        action="store_true",
        default=False,
        help="Request authorized independent supplemental retrieval.",
    )
    parser.add_argument(
        "--verification-recheck-of",
        default=None,
        help="Verification id to recheck as a new immutable record.",
    )


def _add_delivery_control_args(parser: argparse.ArgumentParser) -> None:
    """Attach independent recompute, reference, confirm, and stop flags."""
    parser.add_argument(
        "--recompute",
        action="store_true",
        default=False,
        help="Request full recomputation without skipping replay dedup.",
    )
    parser.add_argument(
        "--reference-id",
        action="append",
        default=None,
        help="Bind an exact authorized delivered artifact id as input.",
    )
    parser.add_argument(
        "--confirm-id",
        default=None,
        help="Confirm one pending continuation id without recomputing.",
    )
    parser.add_argument(
        "--stop-pending-late-delivery",
        action="store_true",
        default=False,
        help="Stop remaining pending late-delivery grants independently.",
    )


def _build_delivery_controls(
    args: argparse.Namespace, arguments: dict[str, Any]
) -> dict[str, Any] | None:
    """Build independent ``delivery_controls`` dict or reject conflicts."""
    controls = build_control_params_payload(
        recompute=bool(getattr(args, "recompute", False)),
        reference_ids=tuple(getattr(args, "reference_id", None) or ()),
        confirmation_id=getattr(args, "confirm_id", None),
        stop_pending_late_delivery=bool(
            getattr(args, "stop_pending_late_delivery", False)
        ),
    )
    if controls is None:
        return None
    embedded = arguments.get("delivery_controls")
    if embedded is not None and embedded != controls:
        raise ValueError("conflicting delivery_controls options")
    return controls


def _build_verification_request(
    args: argparse.Namespace, arguments: dict[str, Any]
) -> dict[str, Any] | None:
    """Build and validate an explicit verification request mapping."""
    mode = getattr(args, "verification_mode", None)
    sections = getattr(args, "verification_section", None)
    quotes = getattr(args, "verification_quote", None)
    claim_ids = getattr(args, "verification_claim_id", None)
    supplement = bool(getattr(args, "verification_supplement", False))
    recheck_of = getattr(args, "verification_recheck_of", None)
    has_targets = bool(sections or quotes or claim_ids)
    has_cli = any(
        (mode is not None, has_targets, supplement, recheck_of is not None)
    )
    embedded = arguments.get("verification")
    if not has_cli:
        return None
    cli_req: dict[str, Any]
    if recheck_of is not None:
        cli_req = {"request_kind": "recheck", "recheck_of": recheck_of}
        if mode is not None or has_targets or supplement:
            raise ValueError(
                "recheck cannot combine with mode, targets, or supplement"
            )
        if any(k != "verification" for k in arguments):
            raise ValueError("recheck cannot include business arguments")
    else:
        if mode is None:
            raise ValueError("--verification-mode is required")
        cli_req = {"request_kind": "initial", "mode": mode}
        if has_targets:
            cli_req["targets"] = {
                key: values
                for key, values in (
                    ("section_ids", sections),
                    ("quotes", quotes),
                    ("claim_ids", claim_ids),
                )
                if values
            }
        if supplement:
            cli_req["supplement"] = True
    validated = validate_verification_request_mapping(cli_req)
    if embedded is not None and embedded != validated:
        raise ValueError("conflicting verification options")
    return validated


def _json_object(raw_value: str) -> dict[str, Any]:
    """Parse a JSON object from a CLI argument."""
    value = json.loads(raw_value)
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError("arguments must be a JSON object")
    return value


def _http_client_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    """Build optional HTTP client kwargs when delivery flags are set."""
    contract_ver = getattr(args, "delivery_contract_version", None)
    if contract_ver is None:
        return {}
    confirmed = bool(getattr(args, "confirm_delivery_contract", False))
    return {
        "delivery_contract": build_consumer_negotiation(
            "phytomni-cli", contract_ver, confirmed=confirmed
        )
    }


async def _run_http_command(args: argparse.Namespace) -> int:
    """Dispatch one HTTP command without opening the stdio transport."""
    try:
        api_url, api_key = _resolve_http_config(args.api_url)
        if args.command == "follow" and (
            not _positive_number(args.poll_interval)
            or not _positive_number(args.wait_timeout)
        ):
            raise ValueError("poll interval and wait timeout must be positive")
        async with PhytomniHttpClient(
            api_url, api_key, **_http_client_kwargs(args)
        ) as client:
            if args.command == "submit":
                parsed_args = _json_object(args.arguments)
                controls = _build_delivery_controls(args, parsed_args)
                if controls is not None:
                    parsed_args = {
                        **parsed_args,
                        "delivery_controls": controls,
                    }
                verification = _build_verification_request(args, parsed_args)
                if (
                    verification is not None
                    and verification["request_kind"] == "recheck"
                ):
                    rechecked = await client.recheck(
                        verification["recheck_of"], agent=args.agent
                    )
                    print(json.dumps(rechecked, ensure_ascii=False))
                    return 0
                submit_kwargs: dict[str, Any] = {}
                if verification is not None:
                    submit_kwargs["verification"] = verification
                submitted = await client.submit(
                    args.agent,
                    parsed_args,
                    **submit_kwargs,
                )
                print(submitted.run_id)
                _print_submit_metadata(submitted.task_ids, submitted.status)
                return 0

            execution_id = getattr(args, "execution_id", None)
            if args.command == "status":
                evidence = await _fetch_run_or_evidence(
                    client, args.run_id, execution_id=execution_id
                )
                try:
                    _print_snapshot(evidence.snapshot, evidence=evidence)
                finally:
                    _cleanup_verified(evidence.verified_claims)
                return 1 if evidence.snapshot.status in _UNSUCCESSFUL else 0

            return await _follow_http_run(
                client,
                args.run_id,
                poll_interval=args.poll_interval,
                wait_timeout=args.wait_timeout,
                execution_id=execution_id,
            )
    except (HttpClientError, TypeError, ValueError) as exc:
        print(f"error: {_safe_cli_line(str(exc))}", file=sys.stderr)
        return 2


async def _fetch_run_or_evidence(
    client: Any,
    run_id: str,
    *,
    execution_id: str | None = None,
) -> VerifiedRunEvidence:
    """Fetch snapshot plus verified claim evidence when supported by client."""
    fetcher = getattr(client, "fetch_run_claim_evidence", None)
    if callable(fetcher):
        return cast(
            VerifiedRunEvidence,
            await cast(Any, fetcher)(run_id, execution_id=execution_id),
        )
    return VerifiedRunEvidence(snapshot=await client.get_run(run_id))


def _cleanup_verified(verified: Any) -> None:
    cleanup = getattr(verified, "cleanup", None)
    if callable(cleanup):
        cleanup()


def _evidence_identity(evidence: VerifiedRunEvidence) -> AnswerIdentity | None:
    if evidence.verified_claims is not None:
        return evidence.verified_claims.answer_identity
    if evidence.claim_evidence_ref is not None:
        return evidence.claim_evidence_ref.answer_identity
    return None


def _is_stale_evidence(
    latest: VerifiedRunEvidence | None, candidate: VerifiedRunEvidence
) -> bool:
    if latest is None:
        return False
    cand_id = _evidence_identity(candidate)
    if cand_id is None:
        return False
    if is_stale_revision(latest.verified_claims, cand_id):
        return True
    if (
        latest.verified_claims is None
        and latest.claim_evidence_ref is not None
    ):
        cur = latest.claim_evidence_ref.answer_identity
        return (
            cur.kind == "v2"
            and cand_id.kind == "v2"
            and cur.execution_id == cand_id.execution_id
            and cur.message_id == cand_id.message_id
            and cur.output_revision is not None
            and cand_id.output_revision is not None
            and cand_id.output_revision < cur.output_revision
        )
    return False


def _merge_follow_frame(
    latest: RunSnapshot | None,
    latest_evidence: VerifiedRunEvidence | None,
    evidence: VerifiedRunEvidence,
) -> tuple[RunSnapshot, VerifiedRunEvidence]:
    snapshot = evidence.snapshot
    stale_c3 = _is_stale_evidence(latest_evidence, evidence)
    if latest and snapshot.report_revision < latest.report_revision:
        if snapshot.status == "running":
            snapshot = latest
            if evidence.verified_claims is not None and (
                latest_evidence is None
                or evidence.verified_claims
                is not latest_evidence.verified_claims
            ):
                _cleanup_verified(evidence.verified_claims)
            return snapshot, latest_evidence or evidence
        snapshot = replace(
            latest,
            status=snapshot.status,
            degraded=latest.degraded or snapshot.degraded,
            failure_count=(
                snapshot.failure_count
                if snapshot.failure_count is not None
                else latest.failure_count
            ),
        )
        _cleanup_verified(evidence.verified_claims)
        return (
            snapshot,
            (
                replace(latest_evidence, snapshot=snapshot)
                if latest_evidence is not None
                else VerifiedRunEvidence(snapshot=snapshot)
            ),
        )
    if stale_c3 and latest_evidence is not None:
        _cleanup_verified(evidence.verified_claims)
        return snapshot, replace(latest_evidence, snapshot=snapshot)
    if (
        latest_evidence is not None
        and latest_evidence.verified_claims is not None
        and latest_evidence.verified_claims is not evidence.verified_claims
    ):
        _cleanup_verified(latest_evidence.verified_claims)
    return snapshot, evidence


async def _follow_http_run(
    client: PhytomniHttpClient,
    run_id: str,
    *,
    poll_interval: float,
    wait_timeout: float,
    execution_id: str | None = None,
) -> int:
    """Poll one run until terminal or the local monotonic deadline."""
    deadline = time.monotonic() + wait_timeout
    latest: RunSnapshot | None = None
    latest_evidence: VerifiedRunEvidence | None = None
    visible: RunSnapshot | None = None
    try:
        while True:
            raw_evidence = await _fetch_run_or_evidence(
                client, run_id, execution_id=execution_id
            )
            snapshot, evidence = _merge_follow_frame(
                latest, latest_evidence, raw_evidence
            )
            if (
                latest is None
                or snapshot.status != latest.status
                or snapshot.report_revision > latest.report_revision
            ):
                _print_snapshot_metadata(snapshot, evidence=evidence)
            latest = snapshot
            latest_evidence = evidence
            if _new_visible_report(snapshot, visible):
                visible = snapshot
            if snapshot.status != "running":
                _print_snapshot_report(visible or snapshot)
                return 1 if snapshot.status in _UNSUCCESSFUL else 0

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _print_snapshot_report(visible or snapshot)
                return 3
            await asyncio.sleep(min(poll_interval, remaining))
    finally:
        if latest_evidence is not None:
            _cleanup_verified(latest_evidence.verified_claims)


def _new_visible_report(
    snapshot: RunSnapshot, visible: RunSnapshot | None
) -> bool:
    """Retain revisioned reports only; other agents use the current answer."""
    if (
        not snapshot.report_revision
        and snapshot.report_stage == "waiting_for_brief_gene"
    ):
        return False
    if visible and snapshot.report_revision <= visible.report_revision:
        return False
    return _snapshot_text(snapshot) is not None


def _resolve_http_config(api_url: str | None) -> tuple[str, str]:
    """Resolve HTTP URL and key without ever exposing the key in argv."""
    resolved_url = api_url or os.environ.get("PHYTOMNI_API_URL")
    if not isinstance(resolved_url, str) or not resolved_url.strip():
        raise ValueError("PHYTOMNI_API_URL is required")
    api_key = os.environ.get("PHYTOMNI_API_KEY")
    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("PHYTOMNI_API_KEY is required")
    return resolved_url, api_key


def _print_submit_metadata(
    task_ids: Sequence[str], status: str | None
) -> None:
    """Print accepted task metadata on stderr, keeping stdout pipe-safe."""
    task_label = ",".join(_safe_cli_line(task_id) for task_id in task_ids)
    if not task_label:
        task_label = "none"
    fields = [f"task_ids={task_label}"]
    if status:
        fields.append(f"status={_safe_cli_line(status)}")
    print(" ".join(fields), file=sys.stderr)


def _print_snapshot(
    snapshot: RunSnapshot,
    *,
    evidence: VerifiedRunEvidence | None = None,
) -> None:
    """Print the best report to stdout and one progress line to stderr."""
    _print_snapshot_report(snapshot)
    _print_snapshot_metadata(snapshot, evidence=evidence)


def _snapshot_text(snapshot: RunSnapshot) -> str | None:
    """Select visible Markdown, including answers without report metadata."""
    for text in (
        snapshot.final_report,
        snapshot.intermediate_report,
        snapshot.answer,
    ):
        if isinstance(text, str) and text.strip():
            return text
    return None


def _print_snapshot_report(snapshot: RunSnapshot) -> None:
    """Print the best available report or a status line to stdout."""
    report = _snapshot_text(snapshot)
    if report:
        sys.stdout.write(report)
        if not report.endswith("\n"):
            sys.stdout.write("\n")
    else:
        print(f"status={snapshot.status}")


def _print_snapshot_metadata(
    snapshot: RunSnapshot,
    *,
    evidence: VerifiedRunEvidence | None = None,
) -> None:
    """Print one status/progress/degradation line to stderr."""
    fields = [
        f"status={_safe_cli_line(snapshot.status)}",
        f"revision={snapshot.report_revision}",
    ]
    if snapshot.progress:
        progress = ",".join(
            f"{_safe_cli_line(key)}={_safe_cli_line(str(value))}"
            for key, value in snapshot.progress.items()
        )
        fields.append(f"progress={progress}")
    if snapshot.degraded:
        fields.append("degraded=true")
    if snapshot.failure_count is not None:
        fields.append(f"failure_count={snapshot.failure_count}")
    if snapshot.degraded_reason:
        fields.append(
            f"degraded_reason={_safe_cli_line(snapshot.degraded_reason)}"
        )
    delivery_view = (
        getattr(evidence, "delivery_view", None)
        if evidence is not None
        else None
    )
    if isinstance(delivery_view, dict) or (
        delivery_view is not None and hasattr(delivery_view, "get")
    ):
        fields.extend(_format_delivery_view_fields(delivery_view))
    if evidence is not None and evidence.delivery_state is not None:
        pending_ref = (
            evidence.delivery_state == "reference"
            and evidence.verified_claims is None
            and evidence.unavailable_reason is None
        )
        ver_line = render_verification_summary(
            verified_claims=(
                None
                if snapshot.status == "running"
                else evidence.verified_claims
            ),
            claim_delivery_error=evidence.unavailable_reason,
            verification_in_progress=(
                snapshot.status == "running"
                and evidence.unavailable_reason is None
            ),
            pending_reference=pending_ref and snapshot.status != "running",
        )
        if ver_line is not None:
            fields.append(_safe_cli_line(ver_line))
    print(" ".join(fields), file=sys.stderr)


def _format_delivery_view_fields(view: Any) -> list[str]:
    """Render separated delivery fields without merging supplements."""
    out: list[str] = []
    mode = view.get("contract_mode")
    if isinstance(mode, str) and mode:
        out.append(f"delivery_mode={_safe_cli_line(mode)}")
    missing = view.get("formal_missing")
    if isinstance(missing, (list, tuple)) and missing:
        joined = ",".join(_safe_cli_line(str(item)) for item in missing)
        out.append(f"formal_missing={joined}")
    supplements = view.get("supplements")
    if isinstance(supplements, (list, tuple)) and supplements:
        out.append(f"supplements={len(supplements)}")
    for key in (
        "late",
        "complete",
        "historical_service",
        "current_goal_met",
        "reusable",
    ):
        if key in view:
            val = (
                str(view[key]).lower()
                if isinstance(view[key], bool)
                else str(view[key])
            )
            out.append(f"{key}={_safe_cli_line(val)}")
    return out


def _positive_number(value: float) -> bool:
    """Return whether one CLI wait option is finite and strictly positive."""
    return math.isfinite(value) and value > 0


def _safe_cli_line(value: str) -> str:
    """Collapse untrusted metadata to a bounded single-line display value."""
    normalized = " ".join(value.split())
    return normalized[:256]


if __name__ == "__main__":
    main()
