# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for the shared analyst dedup helpers.

Pins ``analyst_task_fingerprint`` (input-identity invariants),
``should_reuse_prior_task`` (case-insensitive status matrix), and
``verify_live_status`` (live-probe + is_polling reuse decision) now
shared from ``runtime/task_dedup.py`` by both analyst entry points.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, cast

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from mcp_server_phytomni.agents.analyst import task_ops
from mcp_server_phytomni.runtime import task_dedup
from mcp_server_phytomni.runtime.fingerprint_jobs import (
    FingerprintClaim,
    get_latest_job,
    register_submitted_job,
    try_attach_reuse_claim,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction
from mcp_server_phytomni.runtime.task_dedup import (
    ExperimentContext,
    analyst_task_fingerprint,
    coerce_experiment_context,
    resolve_experiment_plan_digest,
    scope_fingerprint_for_experiment,
    should_reuse_prior_task,
)
from mcp_server_phytomni.runtime.task_manager import Submission, TaskManager

pytestmark = pytest.mark.unit


def test_fingerprint_is_stable_across_data_list_insertion_order() -> None:
    """Dict insertion order MUST NOT affect the fingerprint."""
    fp_a = analyst_task_fingerprint(
        goal_description="goal",
        data_list={"a.csv": "first", "b.csv": "second"},
        obs_file_list=None,
    )
    fp_b = analyst_task_fingerprint(
        goal_description="goal",
        data_list={"b.csv": "second", "a.csv": "first"},
        obs_file_list=None,
    )
    assert fp_a == fp_b


def test_fingerprint_is_stable_across_obs_file_list_order() -> None:
    """OBS upload order MUST NOT affect the fingerprint."""
    fp_a = analyst_task_fingerprint(
        goal_description="goal",
        data_list={},
        obs_file_list=["/obs/x.txt", "/obs/y.txt"],
    )
    fp_b = analyst_task_fingerprint(
        goal_description="goal",
        data_list={},
        obs_file_list=["/obs/y.txt", "/obs/x.txt"],
    )
    assert fp_a == fp_b


def test_fingerprint_treats_none_obs_list_as_empty() -> None:
    """``obs_file_list=None`` MUST hash the same as an empty list."""
    fp_none = analyst_task_fingerprint(
        goal_description="goal", data_list={}, obs_file_list=None
    )
    fp_empty = analyst_task_fingerprint(
        goal_description="goal", data_list={}, obs_file_list=[]
    )
    assert fp_none == fp_empty


def test_fingerprint_changes_with_goal_description() -> None:
    """A different research goal MUST yield a different fingerprint."""
    fp_a = analyst_task_fingerprint(
        goal_description="goal A", data_list={}, obs_file_list=None
    )
    fp_b = analyst_task_fingerprint(
        goal_description="goal B", data_list={}, obs_file_list=None
    )
    assert fp_a != fp_b


def test_fingerprint_changes_with_data_list_description() -> None:
    """A different per-file description MUST yield a different digest."""
    fp_a = analyst_task_fingerprint(
        goal_description="goal",
        data_list={"a.csv": "before"},
        obs_file_list=None,
    )
    fp_b = analyst_task_fingerprint(
        goal_description="goal",
        data_list={"a.csv": "after"},
        obs_file_list=None,
    )
    assert fp_a != fp_b


def test_fingerprint_is_sha256_hex() -> None:
    """Digest is a 64-char lower-hex SHA-256 (not a salted hash())."""
    fp = analyst_task_fingerprint(
        goal_description="x", data_list={}, obs_file_list=None
    )
    assert len(fp) == 64
    assert set(fp) <= set("0123456789abcdef")


@pytest.mark.parametrize(
    "status",
    ["submitted", "running", "pending", "SUCCEEDED", "Done", "completed"],
)
def test_should_reuse_true_for_in_flight_or_succeeded(status: str) -> None:
    """In-flight + succeeded statuses pass the cheap reuse gate."""
    assert should_reuse_prior_task(status) is True


@pytest.mark.parametrize(
    "status",
    [
        "failed",
        "cancelled",
        "error",
        "failed_at_agent_level",
        "unknown",
        "",
    ],
)
def test_should_reuse_false_for_dead_or_unknown(status: str) -> None:
    """Failed / cancelled / unknown statuses fail the gate (resubmit)."""
    assert should_reuse_prior_task(status) is False


_PRIOR = {
    "task_id": "T-prior",
    "status": "submitted",
    "analysis_id": "A-1",
    "output_dir": "/out/prior",
}


def test_verify_reuses_succeeded_for_both_polling_modes() -> None:
    """SUCCEEDED is reusable regardless of require_terminal_success."""
    assert (
        task_dedup.verify_live_status(
            dict(_PRIOR),
            live_status="SUCCEEDED",
            require_terminal_success=True,
        )
        is True
    )
    assert (
        task_dedup.verify_live_status(
            dict(_PRIOR),
            live_status="SUCCEEDED",
            require_terminal_success=False,
        )
        is True
    )


def test_verify_running_reuses_only_for_fire_and_poll() -> None:
    """RUNNING reuses for fire-and-poll but resubmits for a polling caller."""
    assert (
        task_dedup.verify_live_status(
            dict(_PRIOR), live_status="RUNNING", require_terminal_success=False
        )
        is True
    )
    assert (
        task_dedup.verify_live_status(
            dict(_PRIOR), live_status="RUNNING", require_terminal_success=True
        )
        is False
    )


def test_verify_dead_resubmits_and_writes_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """FAILED never reuses and flips the local row to 'failed'."""
    db = str(tmp_path / "tasks.sqlite")
    TaskManager(db).record(
        Submission(
            task_id="T-prior",
            status="submitted",
            output_dir="/out/prior",
            input_fingerprint="fp-x",
        )
    )
    monkeypatch.setattr(task_dedup, "resolve_tasks_db_path", lambda: db)

    verdict = task_dedup.verify_live_status(
        dict(_PRIOR), live_status="FAILED", require_terminal_success=False
    )

    assert verdict is False
    row = TaskManager(db).get_task("T-prior")
    assert row is not None
    assert row["status"] == "failed"


def test_verify_probe_failure_is_fail_safe() -> None:
    """A None live status (probe failure) resolves to no-reuse."""
    assert (
        task_dedup.verify_live_status(
            dict(_PRIOR), live_status=None, require_terminal_success=False
        )
        is False
    )


async def test_probe_live_status_upper_cases_the_status(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """probe_live_status returns the platform status upper-cased."""

    async def fake_status(task_id: str, **kwargs: Any) -> dict:
        del task_id, kwargs
        return {"status": "running"}

    monkeypatch.setattr(task_ops, "task_status", fake_status)

    assert await task_ops.probe_live_status("T-prior") == "RUNNING"


async def test_probe_live_status_none_on_mcperror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A probe McpError surfaces as None so callers fail safe."""

    async def boom(task_id: str, **kwargs: Any) -> dict:
        del task_id, kwargs
        raise McpError(ErrorData(code=INTERNAL_ERROR, message="probe down"))

    monkeypatch.setattr(task_ops, "task_status", boom)

    assert await task_ops.probe_live_status("T-prior") is None


def test_record_dispatch_submission_writes_fingerprint_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The seam writer persists a queryable fingerprint row."""
    db = str(tmp_path / "tasks.sqlite")
    monkeypatch.setattr(task_dedup, "resolve_tasks_db_path", lambda: db)

    task_dedup.record_dispatch_submission("T-seam", "/out/seam", "fp-seam")

    found = TaskManager(db).get_task_by_fingerprint("fp-seam")
    assert found is not None
    assert found["task_id"] == "T-seam"
    assert found["output_dir"] == "/out/seam"
    assert found["status"] == "submitted"


@pytest.mark.parametrize("terminal", ["SUCCEEDED", "FAILED", "CANCELLED"])
@pytest.mark.parametrize("chained", [False, True])
async def test_terminal_probe_updates_only_the_observed_remote_generation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    terminal: str,
    chained: bool,
) -> None:
    """Neither analysis_id nor the latest generation replaces the probe ID."""
    db = str(tmp_path / "tasks.sqlite")
    monkeypatch.setenv("PHYTOMNI_TASKS_DB", db)
    fingerprint = "f" * 64
    task_id = "T-caller" if chained else "EI-observed"
    manager = TaskManager(db)
    manager.record(
        Submission(
            task_id=task_id,
            status="submitted",
            output_dir="/out/prior",
            analysis_id="EI-newer",
            input_fingerprint=fingerprint,
            source_task_id="EI-observed" if chained else None,
        )
    )
    for remote in ("EI-observed", "EI-newer"):
        register_submitted_job(
            db,
            FingerprintClaim(
                fingerprint, remote, "/out/prior", remote, remote, "alice"
            ),
            force_new=True,
        )
    prior = manager.get_task_by_fingerprint(fingerprint)
    assert prior is not None

    async def status(remote_id: str, **_kwargs: Any) -> dict[str, str]:
        assert remote_id == "EI-observed"
        return {"status": terminal}

    monkeypatch.setattr(task_ops, "task_status", status)
    result = await task_ops.verified_reuse_task_ids(
        prior, require_terminal_success=False
    )
    assert (result is not None) == (terminal == "SUCCEEDED")
    with sqlite_transaction(db) as connection:
        assert (
            connection.execute(
                "SELECT status FROM fingerprint_jobs WHERE ei_task_id = ?",
                ("EI-observed",),
            ).fetchone()[0]
            == terminal.lower()
        )
    latest = get_latest_job(db, fingerprint)
    assert latest is not None
    assert latest.ei_task_id == "EI-newer"
    assert latest.status == "running"
    row = manager.get_task(task_id)
    assert row is not None
    assert row["status"] == terminal.lower()


async def test_successful_probe_promotes_missing_fingerprint_job(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The observed success survives first-time claim materialization."""
    db = str(tmp_path / "tasks.sqlite")
    monkeypatch.setenv("PHYTOMNI_TASKS_DB", db)
    task_dedup.record_dispatch_submission("EI-root", "/out/prior", "a" * 64)
    manager = TaskManager(db)
    prior = manager.get_task_by_fingerprint("a" * 64)
    assert prior is not None

    async def succeeded(task_id: str, **_kwargs: Any) -> dict[str, str]:
        assert task_id == "EI-root"
        return {"status": "SUCCEEDED"}

    monkeypatch.setattr(task_ops, "task_status", succeeded)
    reuse_ids = await task_ops.verified_reuse_task_ids(
        prior, require_terminal_success=False
    )
    assert reuse_ids is not None
    attached = try_attach_reuse_claim(
        db,
        fingerprint="a" * 64,
        prior=prior,
        reuse_ids=reuse_ids,
        identity=("run-bob", "bob"),
    )
    assert attached == reuse_ids
    job = get_latest_job(db, "a" * 64)
    assert job is not None
    assert job.status == "succeeded"


def test_success_probe_preserves_a_cancelled_caller_row(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A late live success cannot rewrite an already cancelled owner task."""
    db = str(tmp_path / "tasks.sqlite")
    monkeypatch.setenv("PHYTOMNI_TASKS_DB", db)
    manager = TaskManager(db)
    manager.record(Submission("T-prior", "submitted", "/out/prior"))
    prior = dict(_PRIOR)
    manager.update_task("T-prior", "cancelled", "A-current", "/out/current")
    task_dedup.verify_live_status(
        prior,
        live_status="SUCCEEDED",
        require_terminal_success=False,
    )
    row = manager.get_task("T-prior")
    assert row is not None
    assert row["status"] == "cancelled"
    assert row["analysis_id"] == "A-current"
    assert row["output_dir"] == "/out/current"


def test_fingerprint_default_matches_baseline_production_hash() -> None:
    """Omitting experiment_context MUST produce the exact baseline SHA-256."""
    goal = "Compare drought response"
    data_list = {"b.tsv": "second", "a.tsv": "first"}
    obs_files = ["/obs/z.txt", "/obs/a.txt"]
    expected_payload = {
        "goal_description": goal,
        "data_list": sorted(data_list.items()),
        "obs_file_list": sorted(obs_files),
    }
    expected = hashlib.sha256(
        json.dumps(expected_payload, sort_keys=True).encode("utf-8")
    ).hexdigest()

    assert (
        analyst_task_fingerprint(
            goal_description=goal,
            data_list=data_list,
            obs_file_list=obs_files,
        )
        == expected
    )
    assert (
        analyst_task_fingerprint(
            goal_description=goal,
            data_list=data_list,
            obs_file_list=obs_files,
            experiment_context=None,
        )
        == expected
    )


def test_fingerprint_partitions_experiment_context_dimensions() -> None:
    """Each ExperimentContext field partitions the digest."""
    base_ctx = ExperimentContext(
        workflow_version="wf-v1",
        effective_model="model-a",
        plan_digest="plan-1",
        replicate_id="rep-1",
    )
    prod_fp = analyst_task_fingerprint("goal", {"a": "A"}, None)
    exp_fp = analyst_task_fingerprint(
        "goal", {"a": "A"}, None, experiment_context=base_ctx
    )
    retry_fp = analyst_task_fingerprint(
        "goal", {"a": "A"}, None, experiment_context=base_ctx
    )

    assert exp_fp == retry_fp
    assert exp_fp != prod_fp
    assert exp_fp != analyst_task_fingerprint(
        "goal",
        {"a": "A"},
        None,
        experiment_context=ExperimentContext(
            workflow_version="wf-v2",
            effective_model="model-a",
            plan_digest="plan-1",
            replicate_id="rep-1",
        ),
    )
    assert exp_fp != analyst_task_fingerprint(
        "goal",
        {"a": "A"},
        None,
        experiment_context=ExperimentContext(
            workflow_version="wf-v1",
            effective_model="model-b",
            plan_digest="plan-1",
            replicate_id="rep-1",
        ),
    )
    assert exp_fp != analyst_task_fingerprint(
        "goal",
        {"a": "A"},
        None,
        experiment_context=ExperimentContext(
            workflow_version="wf-v1",
            effective_model="model-a",
            plan_digest="plan-2",
            replicate_id="rep-1",
        ),
    )
    assert exp_fp != analyst_task_fingerprint(
        "goal",
        {"a": "A"},
        None,
        experiment_context=ExperimentContext(
            workflow_version="wf-v1",
            effective_model="model-a",
            plan_digest="plan-1",
            replicate_id="rep-2",
        ),
    )


def test_coerce_experiment_context_normalizes_and_validates() -> None:
    """Mappings coerce cleanly and malformed inputs raise loudly."""
    ctx = ExperimentContext("wf-1", "model-a", "digest-1", "rep-1")
    assert coerce_experiment_context(None) is None
    assert coerce_experiment_context(ctx) is ctx
    assert coerce_experiment_context(
        {
            "workflow_version": "wf-1",
            "effective_model": "model-a",
            "plan_digest": None,
            "replicate_id": "rep-1",
        }
    ) == ExperimentContext("wf-1", "model-a", "", "rep-1")

    with pytest.raises(TypeError, match="ExperimentContext"):
        coerce_experiment_context(cast(Any, "bad-type"))
    with pytest.raises(KeyError):
        coerce_experiment_context({"workflow_version": "wf-1"})
    with pytest.raises(ValueError, match="workflow_version"):
        coerce_experiment_context(
            {"workflow_version": 123, "effective_model": "model-a"}
        )
    with pytest.raises(ValueError, match="replicate_id"):
        coerce_experiment_context(
            {
                "workflow_version": "wf-1",
                "effective_model": "model-a",
                "replicate_id": 99,
            }
        )


def test_resolve_plan_digest_and_scope_explicit_fingerprint() -> None:
    """Plan metadata folds into plan_digest and scopes base fingerprints."""
    ctx_empty_plan = ExperimentContext("wf-1", "model-a", "", "rep-1")
    p1 = resolve_experiment_plan_digest(ctx_empty_plan, "plan-one")
    p2 = resolve_experiment_plan_digest(ctx_empty_plan, "plan-two")
    assert p1.plan_digest != p2.plan_digest
    assert p1 == resolve_experiment_plan_digest(ctx_empty_plan, "plan-one")

    ctx_with_plan = ExperimentContext("wf-1", "model-a", "preset-base", "rep")
    assert resolve_experiment_plan_digest(ctx_with_plan, "") == ctx_with_plan
    assert (
        resolve_experiment_plan_digest(ctx_with_plan, "plan-one").plan_digest
        != resolve_experiment_plan_digest(
            ctx_with_plan, "plan-two"
        ).plan_digest
    )

    assert (
        scope_fingerprint_for_experiment("explicit-fp", None) == "explicit-fp"
    )
    scoped_one = scope_fingerprint_for_experiment("explicit-fp", p1)
    scoped_two = scope_fingerprint_for_experiment("explicit-fp", p2)
    assert scoped_one != "explicit-fp"
    assert scoped_one != scoped_two
    assert scoped_one == scope_fingerprint_for_experiment("explicit-fp", p1)
