# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""deep_genome's terminal finalization write is best-effort and logged.

``_finalize_workflow`` is the background-task done-callback that stamps
the umbrella row's terminal status. A registry write failure there must
not crash the callback (nothing is left to run) and is logged rather
than silently suppressed, so an operator can see the lost poll-surfacing;
the submit-path ``degraded_tracking`` flag does not extend to it.
"""

from __future__ import annotations

import asyncio
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from mcp_server_phytomni.agents.deep_genome import agent as agent_module
from mcp_server_phytomni.agents.deep_genome.agent import DeepGenomeAgents
from mcp_server_phytomni.agents.deep_genome.coordinator import (
    DeepGenomeWorkflowError,
)
from mcp_server_phytomni.runtime.deep_genome_store import DeepGenomeStore
from mcp_server_phytomni.runtime.live_tasks import (
    is_live_running,
    register_live_task,
    request_cancel,
)
from mcp_server_phytomni.runtime.task_manager import TaskManager

pytestmark = pytest.mark.agent


def _boom_manager(_db_path: str) -> Any:
    """Return a TaskManager stand-in whose terminal write always fails."""

    def _update_task(*_args: Any) -> bool:
        raise sqlite3.Error("database is locked")

    return SimpleNamespace(update_task=_update_task)


def _succeeded_task() -> Any:
    """Return a fake completed task reporting success (no exception)."""
    return SimpleNamespace(cancelled=lambda: False, exception=lambda: None)


def _failed_task() -> Any:
    """Return a fake task carrying the all-failed workflow error."""
    error = DeepGenomeWorkflowError("no usable analysis result")
    return SimpleNamespace(cancelled=lambda: False, exception=lambda: error)


def _cancelled_task() -> Any:
    """Return a fake task that was cancelled by the event loop."""
    return SimpleNamespace(cancelled=lambda: True, exception=lambda: None)


class _FinalizeProbe(DeepGenomeAgents):
    """Expose ``_finalize_workflow`` via a public in-hierarchy proxy.

    Mirrors ``_FollowUpProbe`` in ``test_deep_genome_report``: the
    protected call rides ``self`` inside the subclass so it never trips
    ``protected-access``.
    """

    def run_finalize(
        self, task: Any, *, umbrella_id: str, output_dir: str
    ) -> None:
        """Public proxy for ``_finalize_workflow``."""
        self._finalize_workflow(
            task, umbrella_id=umbrella_id, output_dir=output_dir
        )


def test_finalize_workflow_logs_and_swallows_terminal_write_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A terminal-status registry write failure is logged, not raised."""
    monkeypatch.setattr(
        agent_module,
        "resolve_tasks_db_path",
        lambda: str(tmp_path / "ignored.db"),
    )
    monkeypatch.setattr(agent_module, "TaskManager", _boom_manager)
    warned: list[Any] = []
    monkeypatch.setattr(
        agent_module.logger,
        "warning",
        lambda *args, **_kwargs: warned.append(args),
    )
    agent = _FinalizeProbe(knowledge_agent=None, analyst_agent=None)

    agent.run_finalize(
        _succeeded_task(), umbrella_id="dg-fin", output_dir="/obs/o"
    )

    assert warned, "a terminal-write failure must be logged"
    assert "dg-fin" in warned[0]


def test_finalize_workflow_deregisters_umbrella(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The done-callback removes the umbrella from the live registry."""
    monkeypatch.setattr(
        agent_module,
        "resolve_tasks_db_path",
        lambda: str(tmp_path / "ignored.db"),
    )
    monkeypatch.setattr(
        agent_module,
        "TaskManager",
        lambda _p: SimpleNamespace(update_task=lambda *_a: True),
    )
    register_live_task(
        "dg-dereg",
        cast("asyncio.Task[object]", SimpleNamespace(done=lambda: False)),
    )
    assert is_live_running("dg-dereg") is True
    agent = _FinalizeProbe(knowledge_agent=None, analyst_agent=None)

    agent.run_finalize(
        _succeeded_task(), umbrella_id="dg-dereg", output_dir="/obs/o"
    )

    assert is_live_running("dg-dereg") is False


def test_finalize_workflow_marks_no_usable_result_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The concrete-outcome failure reaches the terminal task status."""
    updates: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        agent_module,
        "TaskManager",
        lambda _p: SimpleNamespace(
            update_task=lambda *args: updates.append(args)
        ),
    )
    agent = _FinalizeProbe(knowledge_agent=None, analyst_agent=None)

    agent.run_finalize(
        _failed_task(), umbrella_id="dg-no-usable", output_dir="/obs/o"
    )

    assert updates == [("dg-no-usable", "failed", "", "/obs/o")]


def test_finalize_owner_cancel_does_not_fail_umbrella(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Owner cancel must not stamp failed before POST /cancel settles."""
    updates: list[tuple[Any, ...]] = []
    monkeypatch.setattr(
        agent_module,
        "TaskManager",
        lambda _p: SimpleNamespace(
            update_task=lambda *args: updates.append(args)
        ),
    )
    failed: list[str] = []
    monkeypatch.setattr(
        agent_module,
        "DeepGenomeStore",
        lambda _p: SimpleNamespace(
            get_snapshot=lambda _id: SimpleNamespace(
                status="running", final_report=""
            ),
            fail_umbrella=lambda _id, **_k: failed.append(_id),
        ),
    )
    request_cancel("dg-owner-cancel")
    register_live_task(
        "dg-owner-cancel",
        cast("asyncio.Task[object]", SimpleNamespace(done=lambda: False)),
    )
    agent = _FinalizeProbe(knowledge_agent=None, analyst_agent=None)

    agent.run_finalize(
        _cancelled_task(),
        umbrella_id="dg-owner-cancel",
        output_dir="/obs/o",
    )

    assert not updates
    assert not failed
    assert is_live_running("dg-owner-cancel") is False


def test_finalize_success_without_report_fails_umbrella(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished graph without a published report is not succeeded."""
    db_path = str(tmp_path / "tasks.db")
    monkeypatch.setattr(agent_module, "resolve_tasks_db_path", lambda: db_path)
    store = DeepGenomeStore(db_path)
    store.reserve_run(
        run_id="run-empty-success",
        umbrella_task_id="dg-empty-success",
        owner="alice",
        output_dir="/obs/o",
    )
    agent = _FinalizeProbe(knowledge_agent=None, analyst_agent=None)

    agent.run_finalize(
        _succeeded_task(),
        umbrella_id="dg-empty-success",
        output_dir="/obs/o",
    )

    snapshot = store.get_snapshot("dg-empty-success")
    assert snapshot is not None
    assert snapshot.status == "failed"
    assert snapshot.final_report is None
    assert snapshot.report_stage == "waiting_for_brief_gene"
    assert snapshot.report_revision == 0
    row = TaskManager(db_path).get_task("dg-empty-success")
    assert row is not None
    assert row["status"] == "failed"


def test_finalize_success_with_report_keeps_succeeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A finished graph that already published a report stays succeeded."""
    db_path = str(tmp_path / "tasks.db")
    monkeypatch.setattr(agent_module, "resolve_tasks_db_path", lambda: db_path)
    store = DeepGenomeStore(db_path)
    store.reserve_run(
        run_id="run-with-report",
        umbrella_task_id="dg-with-report",
        owner="alice",
        output_dir="/obs/o",
    )
    TaskManager(db_path).set_task_final_report(
        "dg-with-report", "# Report\n\nbody\n"
    )
    agent = _FinalizeProbe(knowledge_agent=None, analyst_agent=None)

    agent.run_finalize(
        _succeeded_task(),
        umbrella_id="dg-with-report",
        output_dir="/obs/o",
    )

    snapshot = store.get_snapshot("dg-with-report")
    assert snapshot is not None
    assert snapshot.status == "succeeded"
    assert snapshot.final_report == "# Report\n\nbody\n"


async def test_arun_registers_umbrella_in_live_set(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """arun registers the spawned umbrella task under its task_id."""
    monkeypatch.setattr(
        agent_module,
        "resolve_tasks_db_path",
        lambda: str(tmp_path / "tasks.db"),
    )
    captured: dict[str, Any] = {}

    async def _hang(*_args: Any, **_kwargs: Any) -> None:
        await asyncio.Event().wait()

    def _capture(tid: str, task: Any) -> None:
        captured[tid] = task

    monkeypatch.setattr(agent_module, "ainvoke_graph", lambda *a, **k: _hang())
    monkeypatch.setattr(agent_module, "register_live_task", _capture)
    agent = DeepGenomeAgents(knowledge_agent=None, analyst_agent=None)

    envelope = await agent.arun(species_code="osa", gene_id="Os01g0177400")
    task_id = envelope["task_id"]

    try:
        assert task_id in captured, "arun must register the umbrella task"
    finally:
        captured[task_id].cancel()
