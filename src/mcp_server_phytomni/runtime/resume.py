# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Protocol-agnostic resume kernel for human-in-the-loop graphs.

:func:`aresume_graph` drives a paused LangGraph app from its
``interrupt()`` point to the next interrupt or terminal state.  It
knows nothing about HTTP or MCP; both adapters translate their
protocol inputs into a :data:`ResumePayload`, mirroring the
``invoke_tool_enveloped`` single-core discipline.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from typing import Any, TypedDict

from langgraph.types import Command
from mcp.types import ClientCapabilities, ElicitationCapability

from .langgraph_runner import build_runnable_config, invoke_graph

logger = logging.getLogger(__name__)

# The plain approval decision shape both adapters translate into.
ResumePayload = dict[str, Any]

_INTERRUPT_KEY = "__interrupt__"
_PENDING_DRAFT_KEY = "c3_pending_draft"
_TARGET_FIELD_KEYS: tuple[str, ...] = (
    "expected_answer_sha256",
    "answer_sha256",
    "expected_verification_id",
    "verification_id",
    "expected_draft_revision",
    "draft_revision",
    "expected_answer_id",
    "answer_id",
    "verification_binding",
)


class InterruptInfo(TypedDict):
    """The pause-point payload surfaced to an adapter.

    Attributes:
        thread_id: The graph thread id to resume against.
        draft: The value passed to ``interrupt(value)``
            inside the node.
    """

    thread_id: str
    draft: Any


class NoCheckpointError(RuntimeError):
    """Raised when resuming a thread that has no stored pause point."""


class StaleApprovalError(ValueError):
    """Raised when a resume decision targets an outdated or altered draft."""


def _sha256_utf8(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()


def _extract_answer_id(pending: Mapping[str, Any]) -> str | None:
    raw = pending.get("answer_id")
    if isinstance(raw, str) and raw:
        return raw
    ident = pending.get("answer_identity")
    if isinstance(ident, Mapping):
        if ident.get("kind") == "non_v2" and isinstance(
            ident.get("answer_id"), str
        ):
            return ident["answer_id"]
        if ident.get("kind") == "v2":
            return (
                f"{ident.get('execution_id')}:"
                f"{ident.get('message_id')}:"
                f"{ident.get('output_revision')}"
            )
    return None


def _check_str_target(
    payload: Mapping[str, Any],
    keys: tuple[str, ...],
    expected: str | None,
    label: str,
) -> None:
    for key in keys:
        if key not in payload:
            continue
        supplied = payload.get(key)
        if not isinstance(supplied, str) or supplied != expected:
            raise StaleApprovalError(f"stale approval target: {label}")


def _check_revision_target(
    payload: Mapping[str, Any],
    expected: Any,
) -> None:
    for key in ("expected_draft_revision", "draft_revision"):
        if key not in payload:
            continue
        supplied = payload.get(key)
        if (
            isinstance(supplied, bool)
            or not isinstance(supplied, int)
            or isinstance(expected, bool)
            or not isinstance(expected, int)
            or supplied != expected
        ):
            raise StaleApprovalError("stale approval target: draft_revision")


def _check_binding_target(
    payload: Mapping[str, Any],
    pending: Mapping[str, Any],
) -> None:
    if "verification_binding" not in payload:
        return
    supplied = payload.get("verification_binding")
    if not isinstance(supplied, Mapping):
        raise StaleApprovalError("invalid approval verification_binding")
    if supplied.get("answer_sha256") != pending.get("answer_sha256"):
        raise StaleApprovalError("stale approval target: answer_sha256")
    if supplied.get("verification_id") != pending.get("verification_id"):
        raise StaleApprovalError("stale approval target: verification_id")
    expected_ident = pending.get("answer_identity")
    if (
        isinstance(expected_ident, Mapping)
        and supplied.get("answer_identity") != expected_ident
    ):
        raise StaleApprovalError("stale approval target: answer_identity")
    if "draft_revision" in supplied:
        _check_revision_target(supplied, pending.get("draft_revision"))


def _pending_from_mapping(
    raw: Mapping[str, Any] | None,
) -> Mapping[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    if isinstance(raw.get("verification_binding"), Mapping):
        binding = raw["verification_binding"]
        return {
            "answer_sha256": raw.get("answer_sha256")
            or binding.get("answer_sha256"),
            "verification_id": raw.get("verification_id")
            or binding.get("verification_id"),
            "draft_revision": raw.get("draft_revision"),
            "answer_id": raw.get("answer_id"),
            "answer_identity": raw.get("answer_identity")
            or binding.get("answer_identity"),
        }
    if "answer_sha256" in raw and "verification_id" in raw:
        return raw
    return None


def validate_pending_draft_target(
    pending_draft: Mapping[str, Any] | None,
    resume_payload: Any,
    *,
    summary_content: str | None = None,
    require_target: bool = False,
) -> None:
    """Reject stale or mismatched approval targets before resuming."""
    payload = resume_payload if isinstance(resume_payload, Mapping) else {}
    has_target = any(key in payload for key in _TARGET_FIELD_KEYS)
    pending = _pending_from_mapping(pending_draft)
    if pending is None:
        if has_target or require_target:
            raise StaleApprovalError(
                "stale approval target: no pending verified draft"
            )
        return
    if isinstance(summary_content, str):
        expected_sha = pending.get("answer_sha256")
        if isinstance(expected_sha, str) and (
            _sha256_utf8(summary_content) != expected_sha
        ):
            raise StaleApprovalError("stale approval target: draft modified")
    if not has_target:
        if require_target:
            raise StaleApprovalError(
                "stale approval target: missing required target"
            )
        return
    expected_sha = pending.get("answer_sha256")
    expected_ver = pending.get("verification_id")
    _check_str_target(
        payload,
        ("expected_answer_sha256", "answer_sha256"),
        expected_sha if isinstance(expected_sha, str) else None,
        "answer_sha256",
    )
    _check_str_target(
        payload,
        ("expected_verification_id", "verification_id"),
        expected_ver if isinstance(expected_ver, str) else None,
        "verification_id",
    )
    _check_revision_target(payload, pending.get("draft_revision"))
    _check_str_target(
        payload,
        ("expected_answer_id", "answer_id"),
        _extract_answer_id(pending),
        "answer_id",
    )
    _check_binding_target(payload, pending)


def _extract_http_resume_map(
    payload: Mapping[str, Any] | Any,
) -> Mapping[str, Any]:
    if isinstance(payload, Mapping):
        return payload
    dumped = (
        payload.model_dump(mode="json")
        if hasattr(payload, "model_dump")
        else {}
    )
    fields_set = getattr(payload, "model_fields_set", None)
    merged: dict[str, Any] = {}
    if isinstance(dumped, Mapping):
        for key, value in dumped.items():
            if (
                key in _TARGET_FIELD_KEYS
                and isinstance(fields_set, (set, frozenset))
                and key not in fields_set
            ):
                continue
            merged[key] = value
    raw_dict = getattr(payload, "__dict__", None)
    if isinstance(raw_dict, Mapping):
        for key in _TARGET_FIELD_KEYS:
            if key in raw_dict and (
                not isinstance(fields_set, (set, frozenset))
                or key in fields_set
            ):
                merged[key] = raw_dict[key]
    extra = getattr(payload, "model_extra", None)
    if isinstance(extra, Mapping):
        for key in _TARGET_FIELD_KEYS:
            if key in extra:
                merged[key] = extra[key]
    return merged


def validate_http_resume_target(
    stored_result: Mapping[str, Any] | None,
    payload: Mapping[str, Any] | Any,
    *,
    require_target: bool = False,
) -> None:
    """Validate an HTTP resume request against a stored Review pause."""
    resume_map = _extract_http_resume_map(payload)
    draft: Mapping[str, Any] | None = None
    if isinstance(stored_result, Mapping):
        interrupt = stored_result.get("interrupt")
        if isinstance(interrupt, Mapping):
            cand = interrupt.get("draft")
            if isinstance(cand, Mapping):
                draft = cand
    validate_pending_draft_target(
        draft, resume_map, require_target=require_target
    )


async def ahas_checkpoint(app: Any, thread_id: str) -> bool:
    """Return whether a compiled graph has a durable thread checkpoint."""
    checkpointer = getattr(app, "checkpointer", None)
    if checkpointer is None:
        return False
    checkpoint = await checkpointer.aget(build_runnable_config(thread_id))
    return checkpoint is not None


def detect_interrupt(
    final_state: Mapping[str, Any],
    thread_id: str = "",
) -> InterruptInfo | None:
    """Return interrupt info when a graph run paused, else None.

    Args:
        final_state: The dict returned by ``ainvoke`` / ``astream``.
        thread_id: The thread id to echo back into the info.

    Returns:
        ``InterruptInfo`` carrying the first interrupt's ``.value``
        as ``draft`` when the run paused, otherwise ``None``.
    """
    raw = final_state.get(_INTERRUPT_KEY)
    if not raw:
        return None
    first = raw[0]
    draft = getattr(first, "value", first)
    return InterruptInfo(thread_id=thread_id, draft=draft)


def _decision_from_elicit_result(result: Any) -> ResumePayload:
    action = getattr(result, "action", None)
    raw_content = getattr(result, "content", None)
    content = raw_content if isinstance(raw_content, Mapping) else {}
    edits = content.get("edits")
    if action == "accept":
        approved = content.get("approved")
        if approved is True:
            return {
                "approved": True,
                "edits": edits,
                "human_approved": True,
                "approval_origin": "human",
            }
        origin = "rejected" if approved is False else "missing_decision"
        return {
            "approved": False,
            "edits": edits,
            "human_approved": False,
            "approval_origin": origin,
        }
    if action == "cancel":
        return {
            "approved": False,
            "cancelled": True,
            "edits": None,
            "human_approved": False,
            "approval_origin": "cancelled",
        }
    if action in ("decline", "reject"):
        return {
            "approved": False,
            "edits": None,
            "human_approved": False,
            "approval_origin": "rejected",
        }
    return {
        "approved": False,
        "edits": None,
        "human_approved": False,
        "approval_origin": "missing_decision",
    }


async def elicit_review_decision(
    session: Any,
    draft: Any,
) -> ResumePayload:
    """Collect a ReviewAgent approval decision through MCP elicitation.

    Transport form submission (``action="accept"``) is strictly separated
    from the business decision (``content["approved"]``). Missing, non-bool,
    declined, cancelled, or capability-absent paths never fabricate
    ``human_approved=True``.
    """
    capable = session.check_client_capability(
        ClientCapabilities(elicitation=ElicitationCapability())
    )
    if not capable:
        return {
            "approved": True,
            "edits": None,
            "auto_approve": True,
            "human_approved": False,
            "approval_origin": "auto_approve",
        }
    result = await session.elicit(
        message=(
            "Review the drafted summary and approve or reject.\n\n"
            f"Draft:\n{draft}"
        ),
        requestedSchema={
            "type": "object",
            "properties": {
                "approved": {"type": "boolean"},
                "edits": {"type": "string"},
            },
            "required": ["approved"],
        },
    )
    return _decision_from_elicit_result(result)


async def aresume_graph(
    app: Any,
    thread_id: str,
    resume_payload: ResumePayload,
) -> dict[str, Any]:
    """Resume a paused graph from its interrupt point.

    Args:
        app: The compiled LangGraph application (same instance or
            config used for the first run; the checkpointer holds
            the state).
        thread_id: The thread id whose pause point to resume.
        resume_payload: The plain decision payload the interrupted
            node receives as ``interrupt()``'s return value.

    Returns:
        The next final state, which may itself carry a new
        ``__interrupt__`` (a further approval round).

    Raises:
        NoCheckpointError: When the thread has no stored pause point.
        StaleApprovalError: When ``resume_payload`` targets an outdated
            or mismatched pending draft.
    """
    config = build_runnable_config(thread_id)
    checkpointer = getattr(app, "checkpointer", None)
    if checkpointer is not None:
        checkpoint = await checkpointer.aget(config)
        if checkpoint is None:
            raise NoCheckpointError(
                f"No checkpoint found for thread " f"{thread_id!r}"
            )
        channel_values = (
            checkpoint.get("channel_values")
            if isinstance(checkpoint, Mapping)
            else None
        )
        if isinstance(channel_values, Mapping):
            raw_summary = channel_values.get("summary_content")
            validate_pending_draft_target(
                channel_values.get(_PENDING_DRAFT_KEY),
                resume_payload,
                summary_content=(
                    raw_summary if isinstance(raw_summary, str) else None
                ),
            )
    return await invoke_graph(
        app,
        Command(resume=resume_payload),
        config=config,
    )
