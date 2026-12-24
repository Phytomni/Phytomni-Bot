# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: maoyc_0316 (maoyc_0316@163.com)
#         xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Analyst retrieve→plan→submit wrapper with input-identity dedup.

Owns ``retrieve_plan_submit``: looks up the local task registry by an
input-identity fingerprint before launching the LangGraph workflow so a
duplicate 30min-3h job collapses into a constant-time reuse hit. The
``.agent`` shim re-exports this so existing
``analyst.agent`` import paths still resolve.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ...runtime.fingerprint_jobs import try_attach_reuse_claim
from ...runtime.genome_execution.coordinator import (
    PrebindRequiredError,
    extract_coordinator_task_id,
    run_coordinator_context,
)
from ...runtime.request_context import current_request_user, current_run_id
from ...runtime.result_run_layout import (
    is_legacy_shared_output_dir,
    is_unallocated_default_output_dir,
)
from ...runtime.task_dedup import (
    analyst_task_fingerprint,
    coerce_experiment_context,
    persist_submitted_fingerprint,
    should_reuse_prior_task,
)
from ...runtime.task_manager import TaskManager, resolve_tasks_db_path
from ..shared.options import resolve_agent_locale
from .defaults import ANALYST_CONFIG
from .submission import _build_submit_agent, _shared_arun_kwargs
from .task_ops import (
    discard_duplicate_job,
    task_delete,
    verified_reuse_task_ids,
)


async def _reuse_live_prior_task(
    prior: dict[str, Any],
    *,
    fingerprint: str,
    compute_resource: object,
    meta_meta: object,
) -> dict[str, Any] | None:
    """Return a reuse payload when the prior remote task is still live."""
    prior_output = str(prior.get("output_dir") or "")
    if is_unallocated_default_output_dir(
        prior_output,
        ANALYST_CONFIG.OUTPUT_DIR,
    ) or is_legacy_shared_output_dir(prior_output):
        return None
    reuse_ids = await verified_reuse_task_ids(
        prior,
        require_terminal_success=False,
    )
    attached = try_attach_reuse_claim(
        resolve_tasks_db_path(),
        fingerprint=fingerprint,
        prior=prior,
        reuse_ids=reuse_ids,
        identity=(
            current_run_id() or (reuse_ids[0] if reuse_ids else ""),
            current_request_user() or "anonymous",
        ),
    )
    if attached is None:
        return None
    caller_task_id, source_task_id = attached
    reused: dict[str, Any] = {
        "task_id": caller_task_id,
        "output_dir": prior["output_dir"],
        "job_name": "",
        "compute_resource": compute_resource,
        "input_fingerprint": fingerprint,
        "source_task_id": source_task_id,
    }
    if meta_meta:
        reused["meta_meta"] = meta_meta
    return reused


def _is_coordinated_request(kwargs: Mapping[str, Any]) -> bool:
    return bool(
        kwargs.get("genome_execution_context") is not None
        or kwargs.get("isolated_execution")
        or getattr(kwargs.get("analyst_config"), "ISOLATED_EXECUTION", False)
        or getattr(ANALYST_CONFIG, "ISOLATED_EXECUTION", False)
    )


def _run_coordinated_retrieve_plan(
    kwargs: Mapping[str, Any], fingerprint: str
) -> dict[str, Any]:
    geo_ctx = kwargs.get("genome_execution_context")
    if not isinstance(geo_ctx, Mapping) or "tx_factory" not in geo_ctx:
        raise PrebindRequiredError(
            "missing_coordinator_context",
            "isolated or coordinated submit requires tx_factory",
        )
    outcome, reused_hit = run_coordinator_context(
        geo_ctx,
        error_message="coordinated retrieve_plan_submit rejected",
    )
    remote = outcome.remote_result or {}
    task_id = extract_coordinator_task_id(outcome)
    result: dict[str, Any] = {
        "task_id": task_id,
        "task_status": "REUSED" if reused_hit else "PENDING",
        "output_dir": str(remote.get("output_dir") or ""),
        "input_fingerprint": fingerprint,
        "coordinator_outcome": outcome,
    }
    if kwargs.get("meta_meta"):
        result["meta_meta"] = kwargs["meta_meta"]
    return result


async def retrieve_plan_submit(
    goal_description: str,
    data_list: dict[str, str],
    obs_file_list: list[str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Retrieve context, plan, and submit an analysis through AnalystAgent.

    Computes an input-identity fingerprint from the stable user-supplied
    inputs and queries ``TaskManager.get_task_by_fingerprint`` before
    launching the LangGraph workflow. A candidate that passes the cheap
    status gate is then verified against the live remote status (the
    local ``tasks.status`` column never advances past ``submitted``, so
    a dead remote task must not be reused). If the prior task is still
    live or succeeded, its ``task_id`` / ``output_dir`` are returned
    without running ``agent.arun``, so a duplicate 30min–3h submission
    collapses into a constant-time lookup.

    Args:
        goal_description: Research goal or analysis objective.
        data_list: Data files and descriptions passed directly to the agent.
        obs_file_list: Optional OBS files to include in retrieval context.
        **kwargs: Optional config, credential, output, compute-resource,
            metadata, user, thread, retry, and model overrides.

    Returns:
        AnalystAgent result payload, optionally augmented with
        ``meta_meta``. Always includes ``input_fingerprint`` so the
        submit chokepoint can persist the dedup key on the new task row.
        On a reuse hit the wrapper mints a fresh caller-owned
        ``task_id`` (never the prior tenant's id) and carries the prior
        remote id under ``source_task_id`` for the server-side
        live-status probe, so the caller polls a row they own while the
        prior remote task stays the data source.
    """
    compute_resource = kwargs.get(
        "compute_resource", ANALYST_CONFIG.COMPUTE_RESOURCE
    )
    fingerprint = analyst_task_fingerprint(
        goal_description=goal_description,
        data_list=data_list,
        obs_file_list=obs_file_list,
        experiment_context=coerce_experiment_context(
            kwargs.get("experiment_context")
        ),
    )
    if _is_coordinated_request(kwargs):
        return _run_coordinated_retrieve_plan(kwargs, fingerprint)
    prior = TaskManager(resolve_tasks_db_path()).get_task_by_fingerprint(
        fingerprint
    )
    if prior is not None and should_reuse_prior_task(prior["status"] or ""):
        reused = await _reuse_live_prior_task(
            prior,
            fingerprint=fingerprint,
            compute_resource=compute_resource,
            meta_meta=kwargs.get("meta_meta"),
        )
        if reused is not None:
            return reused

    agent, output_dir, compute_resource, thread_id = _build_submit_agent(
        kwargs,
        "analyst-retrieve-plan-submit",
        "retrieve-plan-submit",
        "AnalystAgent.retrieve_plan_submit",
    )
    shared_kwargs = _shared_arun_kwargs(
        goal_description,
        output_dir,
        compute_resource,
        data_list,
    )
    result = await agent.arun(
        **shared_kwargs,
        obs_file_list=obs_file_list or [],
        thread_id=thread_id,
        is_auto_select=True,
        is_polling=False,
        input_fingerprint=fingerprint,
        locale=resolve_agent_locale(kwargs.get("locale")),
    )
    if kwargs.get("meta_meta"):
        result["meta_meta"] = kwargs["meta_meta"]
    result["input_fingerprint"] = fingerprint
    rejected_source_id = (
        str(prior.get("source_task_id") or prior["task_id"])
        if prior is not None
        else None
    )
    orphan = persist_submitted_fingerprint(
        result, fingerprint, rejected_ei_task_id=rejected_source_id
    )
    await discard_duplicate_job(orphan, task_delete)
    return result
