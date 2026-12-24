# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure execution-field projection helpers for run registry reports."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .execution_models import ExecutionWarning
from .run_registry_models import _FAILURE_STATUSES
from .submission_outcome import project_submission_warnings

__all__ = [
    "any_degraded",
    "execution_warnings",
    "failed_task_ids",
    "failure_diagnostics",
    "failure_warnings",
    "json_compatible",
    "public_output_dirs",
    "public_task_row",
    "stored_submission_warnings",
]

_KIND_PATTERN = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


def public_task_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Project one reconciled task into the execution-only task shape."""
    task_id = row.get("task_id")
    projected: dict[str, Any] = {
        "id": str(task_id) if task_id is not None else "unknown",
        "accepted": (
            row["accepted"] if isinstance(row.get("accepted"), bool) else True
        ),
    }
    status = row.get("status")
    if isinstance(status, str) and status:
        projected["status"] = status
    if "kind" in row:
        kind = row.get("kind")
        projected["kind"] = (
            kind
            if isinstance(kind, str) and _KIND_PATTERN.fullmatch(kind)
            else ""
        )
    if "error_code" in row:
        error_code = row.get("error_code")
        projected["error_code"] = (
            error_code
            if isinstance(error_code, str)
            and _KIND_PATTERN.fullmatch(error_code)
            else None
        )
    return projected


def public_output_dirs(live: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return nonblank owner-scoped output references in task order."""
    return [
        output_dir
        for row in live
        if isinstance(output_dir := row.get("output_dir"), str) and output_dir
    ]


def execution_warnings(
    warnings: Sequence[Mapping[str, Any]] | None,
) -> tuple[ExecutionWarning, ...]:
    """Convert persisted submit warnings into the canonical warning type."""
    if not warnings:
        return ()
    projected: list[ExecutionWarning] = []
    for item in warnings:
        code = item.get("code")
        if not isinstance(code, str) or not code:
            continue
        stage = item.get("stage")
        projected.append(
            ExecutionWarning(
                code=code,
                retryable=item.get("retryable") is True,
                stage=stage if isinstance(stage, str) else "submission",
            )
        )
    return tuple(projected)


def failure_warnings(
    status: str, live: Sequence[Mapping[str, Any]]
) -> tuple[ExecutionWarning, ...]:
    """Return one stable warning for a failed aggregate run."""
    if status == "succeeded":
        return ()
    code = "task_failed" if failed_task_ids(live) else "run_not_succeeded"
    return (ExecutionWarning(code=code, stage="reconcile"),)


def failure_diagnostics(
    status: str, live: Sequence[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """Return bounded diagnostics without task payloads or exceptions."""
    if status == "succeeded":
        return []
    code = "task_failed" if failed_task_ids(live) else "run_not_succeeded"
    return [{"code": code, "retryable": False, "stage": "reconcile"}]


def failed_task_ids(live: Sequence[Mapping[str, Any]]) -> list[str]:
    """Return stable failed task ids for the terminal error string."""
    return [
        str(row.get("task_id", "?"))
        for row in live
        if str(row.get("status") or "").lower() in _FAILURE_STATUSES
    ]


def json_compatible(value: Any) -> Any:
    """Round-trip ``value`` through JSON to strip non-primitive wrappers."""
    return json.loads(json.dumps(value))


def stored_submission_warnings(
    result: Mapping[str, Any] | None,
) -> list[dict[str, object]]:
    """Carry safe submit-time warnings into the terminal result."""
    if not isinstance(result, Mapping):
        return []
    execution = result.get("execution")
    raw = (
        execution.get("warnings")
        if isinstance(execution, Mapping)
        else result.get("submission_warnings")
    )
    return project_submission_warnings(raw)


def any_degraded(live: Sequence[Mapping[str, Any]]) -> bool:
    """Return True when any reconciled child task is degraded."""
    return any(bool(row.get("degraded")) for row in live)
