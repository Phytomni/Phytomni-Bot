# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Human-readable stdout rendering for phytomni call results."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .claim_reader import (
    ClaimReaderError,
    VerificationSummary,
    VerifiedContent,
    verify_inline_delivery,
)
from .tool_result_formatters import FormattedToolResult

__all__ = ["render_call_output", "render_verification_summary"]

_FAILURE_DETAIL_LIMIT = 3
_FAILURE_MESSAGE_MAX = 120


def render_verification_summary(
    *,
    verified_claims: VerifiedContent | None = None,
    claim_delivery_error: str | None = None,
    verification_in_progress: bool = False,
    pending_reference: bool = False,
) -> str | None:
    """Format one C3 v2 verification line separating checked vs supported.

    Never emits ``verification=complete`` while running, pending fetch,
    unavailable, incomplete, or not requested.
    """
    if verification_in_progress:
        return "verification=running"
    if claim_delivery_error:
        return f"verification=unavailable reason={claim_delivery_error}"
    if pending_reference:
        return "verification=pending_fetch"
    if verified_claims is None:
        return None
    return _format_summary_line(verified_claims.summary())


def _format_summary_line(summary: VerificationSummary) -> str:
    if (
        summary.inventory_status == "complete"
        and summary.verification_status == "complete"
    ):
        state = "complete"
    elif summary.verification_status == "running":
        state = "running"
    elif (
        summary.inventory_status == "incomplete"
        or summary.verification_status == "incomplete"
    ):
        state = "incomplete"
    elif summary.verification_status == "not_requested":
        state = "not_requested"
    else:
        state = summary.verification_status
    tokens = [
        f"verification={state}",
        f"claims={summary.claim_count}",
        f"checked={summary.checked_claim_count}",
        f"supported={summary.supported_claim_count}",
    ]
    count_fields = (
        ("contradicted", summary.contradicted_claim_count),
        ("conflict", summary.conflict_claim_count),
        ("related_only", summary.related_only_claim_count),
        ("unsupported", summary.unsupported_claim_count),
        ("inaccessible_citations", summary.inaccessible_citation_count),
        ("no_checkable_material", summary.no_checkable_material_count),
        ("incomplete_claims", summary.incomplete_claim_count),
    )
    for label, count in count_fields:
        if count:
            tokens.append(f"{label}={count}")
    if summary.incomplete_reason:
        tokens.append(f"reason={summary.incomplete_reason}")
    return " ".join(tokens)


def _line_from_formatted_delivery(
    formatted: FormattedToolResult,
) -> str | None:
    delivery = getattr(formatted, "claim_delivery", None)
    if not isinstance(delivery, Mapping):
        return None
    state = delivery.get("delivery_state")
    if state == "unavailable":
        raw_reason = delivery.get("unavailable_reason")
        reason = (
            str(raw_reason).strip()
            if isinstance(raw_reason, str) and raw_reason.strip()
            else "unavailable"
        )
        return render_verification_summary(claim_delivery_error=reason)
    if state == "reference":
        return render_verification_summary(pending_reference=True)
    if state == "inline":
        try:
            verified = verify_inline_delivery(delivery)
        except ClaimReaderError as exc:
            return render_verification_summary(
                claim_delivery_error=exc.reason_code
            )
        return render_verification_summary(verified_claims=verified)
    return render_verification_summary(
        claim_delivery_error="invalid_delivery_state"
    )


def render_call_output(
    formatted: FormattedToolResult,
    *,
    verified_claims: VerifiedContent | None = None,
    claim_delivery_error: str | None = None,
    verification_in_progress: bool = False,
) -> str:
    """Return human-readable stdout for one phytomni call result."""
    parts: list[str] = [formatted.answer]

    tabular = formatted.tabular
    if isinstance(tabular, Mapping):
        headers = tabular.get("headers")
        rows = tabular.get("rows")
        if headers is not None and rows is not None:
            parts.append("---")
            parts.append("\t".join(str(cell) for cell in headers))
            for row in rows:
                parts.append("\t".join(str(cell) for cell in row))

    if formatted.references:
        parts.append("---")
        for index, ref in enumerate(formatted.references, start=1):
            title = (
                ref.get("ti") or ref.get("title") or ref.get("file_id") or ""
            )
            parts.append(f"[{index}] {title}")

    verification_line = render_verification_summary(
        verified_claims=verified_claims,
        claim_delivery_error=claim_delivery_error,
        verification_in_progress=verification_in_progress,
    )
    if verification_line is None:
        verification_line = _line_from_formatted_delivery(formatted)
    if verification_line is not None:
        parts.append("---")
        parts.append(verification_line)

    metadata_line = _format_task_metadata_line(formatted.metadata)
    if metadata_line is not None:
        parts.append("---")
        parts.append(metadata_line)
        parts.extend(_failure_detail_lines(formatted.metadata))

    return "\n".join(parts).rstrip()


def _failure_detail_lines(metadata: Mapping[str, Any]) -> list[str]:
    """Return up to three human-readable failure summary lines."""
    failures = metadata.get("failures")
    if not isinstance(failures, Sequence) or isinstance(
        failures, (str, bytes)
    ):
        return []
    lines: list[str] = []
    for item in failures:
        if len(lines) >= _FAILURE_DETAIL_LIMIT:
            break
        if not isinstance(item, Mapping):
            continue
        label = item.get("task_label") or item.get("kind") or "failure"
        message = item.get("message") or item.get("error") or ""
        text = str(message).strip()
        if len(text) > _FAILURE_MESSAGE_MAX:
            text = text[: _FAILURE_MESSAGE_MAX - 3] + "..."
        if not text:
            continue
        lines.append(f"{label}: {text}")
    return lines


def _format_task_metadata_line(
    metadata: Mapping[str, Any],
) -> str | None:
    """Build the optional task metadata line when relevant keys are present."""
    failures = metadata.get("failures")
    has_failures = (
        isinstance(failures, Sequence)
        and not isinstance(failures, (str, bytes))
        and len(failures) > 0
    )
    has_task_fields = any(
        key in metadata for key in ("task_id", "output_dir", "status")
    )
    if not has_task_fields and not has_failures:
        return None

    tokens: list[str] = []
    if "task_id" in metadata:
        tokens.append(f"task_id={metadata['task_id']}")
    if "output_dir" in metadata:
        tokens.append(f"output_dir={metadata['output_dir']}")
    if "status" in metadata:
        tokens.append(f"status={metadata['status']}")
    if (
        isinstance(failures, Sequence)
        and not isinstance(failures, (str, bytes))
        and failures
    ):
        tokens.append(f"failures={len(failures)}")
    return " ".join(tokens)
