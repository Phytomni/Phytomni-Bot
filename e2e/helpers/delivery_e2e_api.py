# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Guarded test-only ASGI factory for fast-terminal real-OBS archive E2E."""

from __future__ import annotations

import inspect
import os
import threading
from collections.abc import Callable, Mapping
from itertools import count
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from mcp_server_phytomni.api.app import create_app
from mcp_server_phytomni.mcp.formatting.models import ResultArchiveDescriptor
from mcp_server_phytomni.runtime import run_registry as run_registry_module
from mcp_server_phytomni.runtime import (
    terminal_artifacts as terminal_artifacts_module,
)
from mcp_server_phytomni.runtime import (
    terminal_report as terminal_report_module,
)
from mcp_server_phytomni.runtime.result_archive import (
    ResultArchiveError,
    ResultArchiveInventory,
)
from mcp_server_phytomni.runtime.run_registry import RunRegistry
from mcp_server_phytomni.runtime.run_registry_delivery import (
    ResultDeliveryDependencies,
    default_result_delivery_dependencies,
)
from mcp_server_phytomni.runtime.task_manager import TaskManager

from .remote_delivery import SYNTHETIC_CHILD_PREFIX

_ALLOWED_FAIL_COUNTS = frozenset({0, 3})


def validate_tmp_tasks_db(environ: Mapping[str, str], label: str) -> str:
    """Require an absolute ``PHYTOMNI_TASKS_DB`` resolving below ``/tmp``."""
    raw_db_path = environ.get("PHYTOMNI_TASKS_DB", "")
    candidate = Path(raw_db_path).expanduser()
    if not raw_db_path or not candidate.is_absolute():
        raise RuntimeError(f"{label} requires an absolute task DB")
    resolved = candidate.resolve()
    temp_root = Path("/tmp").resolve()
    if resolved == temp_root or not resolved.is_relative_to(temp_root):
        raise RuntimeError(f"{label} task DB must resolve below /tmp")
    return str(resolved)


def validate_delivery_e2e_environment(
    environ: Mapping[str, str],
) -> int:
    """Validate strict tmp-DB and opt-in gates; return configured fail count.

    Raises:
        RuntimeError: When integration opt-in, synthetic-delivery flag,
            allowed failure count (0 or 3), or /tmp DB confinement is missing.
    """
    if environ.get("PHYTOMNI_RUN_INTEGRATION") != "1":
        raise RuntimeError("delivery e2e harness requires integration opt-in")
    if environ.get("PHYTOMNI_E2E_SYNTHETIC_DELIVERY") != "1":
        raise RuntimeError(
            "delivery e2e harness requires synthetic delivery opt-in"
        )
    raw_fail_count = environ.get("PHYTOMNI_E2E_DELIVERY_FAIL_COUNT", "0")
    try:
        fail_count = int(raw_fail_count)
    except ValueError as exc:
        raise RuntimeError("invalid delivery fail count") from exc
    if fail_count not in _ALLOWED_FAIL_COUNTS:
        raise RuntimeError("delivery fail count must be 0 or 3")
    validate_tmp_tasks_db(environ, "delivery e2e")
    return fail_count


def build_fail_n_registry_factory(
    fail_count: int,
) -> Callable[[str], RunRegistry]:
    """Return a RunRegistry factory that fails ``fail_count`` publishes."""
    real_delivery = default_result_delivery_dependencies()
    lock = threading.Lock()
    attempts = count()

    async def _fail_then_publish(
        inventory: ResultArchiveInventory,
        agent: str,
        summary_markdown: str,
    ) -> ResultArchiveDescriptor:
        with lock:
            should_fail = next(attempts) < fail_count
        if should_fail:
            raise ResultArchiveError("archive_publish_failed", retryable=True)
        published = real_delivery.publish(inventory, agent, summary_markdown)
        if inspect.isawaitable(published):
            return await published
        return published

    def _registry_factory(db_path: str) -> RunRegistry:
        return RunRegistry(
            db_path,
            delivery_dependencies=ResultDeliveryDependencies(
                publish=_fail_then_publish,
                sleep=real_delivery.sleep,
            ),
        )

    return _registry_factory


def _install_synthetic_child_reconciler(db_path: str) -> None:
    """Short-circuit remote HPC status probes only for synthetic child IDs."""
    current = run_registry_module.reconcile_task
    original_reconcile = getattr(
        current, "_synthetic_delivery_original", current
    )

    async def _reconcile_task_or_synthetic(task_id: str) -> dict[str, Any]:
        if task_id.startswith(SYNTHETIC_CHILD_PREFIX):
            manager = TaskManager(db_path)
            row = manager.get_task(task_id)
            if row is not None:
                return {
                    "task_id": task_id,
                    "status": str(row["status"] or "succeeded"),
                    "output_dir": str(row["output_dir"] or ""),
                    "analysis_id": str(row["analysis_id"] or ""),
                    "live_status": {"status": "SUCCEEDED"},
                    "final_report": manager.get_task_final_report(task_id),
                    "degraded": False,
                    "degraded_reason": None,
                }
        return await original_reconcile(task_id)

    setattr(
        _reconcile_task_or_synthetic,
        "_synthetic_delivery_original",
        original_reconcile,
    )
    setattr(
        run_registry_module,
        "reconcile_task",
        _reconcile_task_or_synthetic,
    )


def build_delivery_e2e_app(
    environ: Mapping[str, str] | None = None,
) -> FastAPI:
    """Build the guarded ASGI app using real OBS publishing and RunRegistry."""
    env = os.environ if environ is None else environ
    fail_count = validate_delivery_e2e_environment(env)
    resolved_db = validate_tmp_tasks_db(env, "delivery e2e")
    scratch_root = Path(resolved_db).parent
    setattr(
        terminal_artifacts_module,
        "_MANIFEST_TEMP_DIR",
        str(scratch_root / "terminal-manifest"),
    )
    setattr(
        terminal_report_module,
        "_REPORT_TEMP_DIR",
        str(scratch_root / "terminal-report"),
    )
    _install_synthetic_child_reconciler(resolved_db)

    if fail_count == 0:
        return create_app()

    return create_app(
        run_registry_factory=build_fail_n_registry_factory(fail_count)
    )
