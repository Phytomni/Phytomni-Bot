# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 Review fan-out ordering, draft substitution, and approval tests."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest
from langgraph.checkpoint.memory import MemorySaver

from mcp_server_phytomni.agents.review import _c5_review
from mcp_server_phytomni.agents.review import agent as review_agent_mod
from mcp_server_phytomni.agents.review.agent import (
    DeepResearchAgent,
    review_stream_target,
)
from mcp_server_phytomni.agents.review.state import DeepResearchState
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.config.defaults import ReviewConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    Recorder,
    cell_scope,
    resolve_role,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from mcp_server_phytomni.runtime.langgraph_runner import ainvoke_graph
from mcp_server_phytomni.runtime.resume import aresume_graph, detect_interrupt
from tests.support.c5_review_fakes import (
    ReviewFakeDriver,
    build_review_context,
    sha256_text,
)

pytestmark = pytest.mark.agent

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    """Keep agent registry isolated across Review C5 tests."""
    clear_agent_registry()
    yield
    clear_agent_registry()


async def _close_saver(saver: Any) -> None:
    """Close an async SQLite checkpointer cleanly without type waivers."""
    conn = getattr(saver, "conn", None)
    if conn is not None:
        await conn.close()


async def _run_three_chapter_selection_flow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> tuple[Any, Recorder, CellObserver]:
    """Execute 3-chapter out-of-order fan-out, draft fallback, and reentry."""
    ctx, cell, recorder = build_review_context(
        experiment_id="exp-review-sel",
        cell_id="cell-rev-sel-1",
    )
    observer = CellObserver()
    agent = DeepResearchAgent(
        checkpointer=build_default_checkpointer(str(tmp_path / "sel.sqlite")),
        review_config=ReviewConfig(),
        sensitive_config=SensitiveConfig.load(),
    )
    dims = ["Chapter 1", "Chapter 2", "Chapter 3"]
    drafts = ["Draft text 1", "Draft text 2", "Draft text 3"]
    try:
        with cell_scope(ctx, cell=cell, observer=observer):
            await agent.draft_prepare_tasks_node(
                cast(
                    DeepResearchState,
                    {
                        "dimension_params": [
                            {"subtopic": d, "knowledge": f"k-{i}"}
                            for i, d in enumerate(dims)
                        ]
                    },
                )
            )
            await agent.draft_reduce_node(
                cast(
                    DeepResearchState,
                    {
                        "dimension_params": [
                            {"subtopic": d, "knowledge": f"k-{i}"}
                            for i, d in enumerate(dims)
                        ],
                        "draft_indexed_results": [
                            (2, drafts[2]),
                            (0, drafts[0]),
                            (1, drafts[1]),
                        ],
                    },
                )
            )
            await agent.revised_prepare_tasks_node(
                cast(
                    DeepResearchState,
                    {
                        "research_dimensions": dims,
                        "draft_contents": drafts,
                        "review_contents": ["{}", "{}", "{}"],
                        "all_raw_doc_list": [],
                    },
                )
            )
            # Record chapter 2 retry + failure cost before returning empty
            _c5_review.record_review_unit_attempt_cost(
                "revise",
                unit_index=2,
                attempt_count=2,
                error_code="revision_empty_after_retry",
                failure_cost={
                    "model_calls": 2,
                    "tool_attempts_charged": 1,
                    "tool_attempts_pending": 0,
                    "failed_attempts": 2,
                    "duration_ms": 140,
                    "cost_usd": 0.004,
                },
            )
            reduced = await agent.revised_reduce_node(
                cast(
                    DeepResearchState,
                    {
                        "research_dimensions": dims,
                        "draft_contents": drafts,
                        # Out-of-order return: 3, 1, 2 (indices 2, 0, 1)
                        "revised_indexed_results": [
                            (2, "Revised text 3"),
                            (0, "Revised text 1"),
                            (1, ""),
                        ],
                    },
                )
            )
            assert reduced["revised_contents"] == [
                "Revised text 1",
                "Draft text 2",
                "Revised text 3",
            ]
            # Summary entry 1 -> plain rejection -> re-enter summary entry 2
            _c5_review.begin_summary_stage(
                cast(DeepResearchState, {"research_dimensions": dims})
            )
            _c5_review.observe_summary_post(
                cast(DeepResearchState, {"research_dimensions": dims}),
                "Summary v1 draft.",
            )
            monkeypatch.setattr(
                review_agent_mod,
                "interrupt",
                lambda _payload: {"approved": False, "reason": "too_brief"},
            )
            appr1 = await agent.approval_node(
                cast(
                    DeepResearchState,
                    {
                        "summary_content": "Summary v1 draft.",
                        "approval_decision": {},
                        "a2ui_round": 0,
                    },
                )
            )
            assert (
                agent.route_after_approval(cast(DeepResearchState, appr1))
                == "summary_prep_node"
            )
            _c5_review.begin_summary_stage(
                cast(DeepResearchState, {"research_dimensions": dims})
            )
            _c5_review.observe_summary_post(
                cast(DeepResearchState, {"research_dimensions": dims}),
                "Summary v2 revised.",
            )
    finally:
        await _close_saver(agent.checkpointer)
    summary = recorder.review_selection_summary()
    return summary, recorder, observer


async def test_review_selection(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Register 3 chapters, return 3,1,2, fallback ch2 to draft, re-enter."""
    r, recorder, _observer = await _run_three_chapter_selection_flow(
        monkeypatch, tmp_path
    )
    assert r.order == (1, 2, 3) and r.revision_failed == (2,)
    assert r.selected[2].source == "draft" and len(r.summary_stage_ids) == 2

    assert len(set(r.summary_stage_ids)) == 2
    assert r.selected[1].source == "unit_output"
    assert r.selected[3].source == "unit_output"
    ch2 = r.selected[2]
    assert ch2.unit_status == "failed"
    assert ch2.selected_output_status == "draft_substituted"
    assert ch2.substitution_source_unit_id is not None
    assert ch2.substitution_reason == "revision_empty_after_retry"
    assert ch2.attempt_count == 2
    assert ch2.failure_cost["failed_attempts"] == 2
    assert ch2.selected_output_digest == sha256_text("Draft text 2")
    assert ch2.actual_output_digest is None
    assert len(ch2.versions) >= 2

    # Prior summary version preserved intact alongside summary re-entry
    summary_stages = recorder.stage_instances("summary")
    assert len(summary_stages) == 2
    assert summary_stages[0]["stage_id"] != summary_stages[1]["stage_id"]
    assert summary_stages[0]["stage_entry_seq"] == 1
    assert summary_stages[1]["stage_entry_seq"] == 2
    assert summary_stages[1]["prior_stage_id"] == summary_stages[0]["stage_id"]
    s1_out = recorder.selected_outputs(str(summary_stages[0]["stage_id"]))[1]
    s2_out = recorder.selected_outputs(str(summary_stages[1]["stage_id"]))[1]
    assert s1_out["selected_output_digest"] == sha256_text("Summary v1 draft.")
    assert s2_out["selected_output_digest"] == sha256_text(
        "Summary v2 revised."
    )


def _patch_review_runtime(
    monkeypatch: pytest.MonkeyPatch, driver: ReviewFakeDriver
) -> None:
    """Bind compiled fake chat/knowledge apps and _feedback_rag for Review."""
    fake_chat = driver.build_chat_app()
    fake_ka = driver.build_knowledge_app()
    monkeypatch.setattr(review_agent_mod, "CHAT_APP", fake_chat)
    monkeypatch.setattr(chat_subgraph, "CHAT_APP", fake_chat)
    monkeypatch.setattr(
        review_agent_mod,
        "build_knowledge_app",
        lambda **_kwargs: fake_ka,
    )
    monkeypatch.setattr(
        DeepResearchAgent,
        "_feedback_rag",
        driver.make_feedback_rag(),
    )


def _realpath_str(value: str | Path) -> str:
    return os.path.realpath(str(value))


def _assert_stream_reentry_summary(
    recorder: Recorder, driver: ReviewFakeDriver
) -> None:
    r = recorder.review_selection_summary()
    assert r.order == (1, 2, 3, 4)
    assert r.revision_failed == (2,)
    assert r.selected[2].source == "draft"
    assert r.selected[2].attempt_count == 2
    assert r.selected[2].failure_cost["failed_attempts"] == 2
    assert r.selected[2].failure_cost["model_calls"] == 2
    assert len(r.summary_stage_ids) == 2
    assert len(set(r.summary_stage_ids)) == 2
    expected_roles = {
        "plan": ("plan", "planner"),
        "evidence": ("evidence", "retriever"),
        "draft": ("draft", "drafter"),
        "critique": ("critique", "critic"),
        "revise": ("revise", "reviser"),
        "summary": ("summary", "synthesizer"),
        "follow_up": ("follow_up", "follow_up_generator"),
    }
    observed_labels = {item["label"] for item in driver.observed_contexts}
    assert observed_labels == set(expected_roles)
    fanout_seen: dict[str, list[int]] = {
        "evidence": [],
        "draft": [],
        "critique": [],
        "revise": [],
    }
    for item in driver.observed_contexts:
        assert item["cell_id"] == "cell-rev-stream-1"
        assert item["stage_role"] == expected_roles[item["label"]]
        if item["label"] in fanout_seen:
            uidx = item["unit_index"]
            assert item["stage_id"] == f"st-{item['label']}-1"
            assert item["work_unit_id"] == f"wu-{item['label']}-1-{uidx}"
            assert uidx == item["chapter_no"]
            fanout_seen[item["label"]].append(int(uidx))
    for indices in fanout_seen.values():
        assert sorted(indices) == [1, 2, 3, 4]


def _assert_all_review_roles_registered() -> None:
    for stage_key, role_key in _c5_review.REVIEW_STAGE_ROLES:
        role_row = resolve_role(stage_key, role_key)
        assert role_row["stage_key"] == stage_key
        assert role_row["role_key"] == role_key


async def _drive_reject_then_approve(
    app: Any,
    initial_state: Any,
    driver: ReviewFakeDriver,
    thread_id: str,
) -> None:
    paused1 = await ainvoke_graph(app, initial_state, thread_id=thread_id)
    info1 = detect_interrupt(paused1, thread_id)
    assert info1 is not None
    assert "Plant Drought Review (v1)" in str(info1["draft"]["draft"])

    counts_before = dict(driver.call_counts)
    assert counts_before["plan"] == 1
    assert counts_before["evidence"] == 4
    assert counts_before["draft"] == 4
    assert counts_before["critique"] == 4
    assert counts_before["revise"] == 4
    assert counts_before["summary"] == 1

    # Plain reject below cap -> re-enters summary only
    paused2 = await aresume_graph(
        app, thread_id, {"approved": False, "edits": None}
    )
    info2 = detect_interrupt(paused2, thread_id)
    assert info2 is not None
    assert "Plant Drought Review (v2)" in str(info2["draft"]["draft"])

    # Completed independent chapter units MUST NOT re-execute!
    for stage_name in ("plan", "evidence", "draft", "critique", "revise"):
        assert driver.call_counts[stage_name] == counts_before[stage_name]
    assert driver.call_counts["summary"] == 2

    # Approve round 2 -> follow_up -> terminal
    final = await aresume_graph(
        app, thread_id, {"approved": True, "edits": None}
    )
    assert detect_interrupt(final, thread_id) is None
    assert final["final_response"]["choices"][0]["message"][
        "content"
    ].startswith("# Plant Drought Review (v2)")
    assert driver.call_counts["follow_up"] == 1


async def test_review_stream_target_isolated_checkpointer_reject_reentry(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Real review_stream_target + SQLite checkpointer + interrupt + resume."""
    driver = ReviewFakeDriver()
    _patch_review_runtime(monkeypatch, driver)
    ckpt_path = tmp_path / "isolated_review_ckpt.sqlite"
    saver = build_default_checkpointer(str(ckpt_path))
    ctx, cell, recorder = build_review_context(
        experiment_id="exp-review-stream",
        cell_id="cell-rev-stream-1",
    )
    try:
        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver),
        ):
            _assert_all_review_roles_registered()
            app, initial_state = review_stream_target(
                "How do Arabidopsis and rice respond to drought stress?"
            )
            ckpt_info = _c5_review.verify_isolated_persistent_checkpointer(
                app, allowed_root=tmp_path
            )
            assert ckpt_info["persistent"] is True
            assert _realpath_str(str(ckpt_info["db_path"])) == _realpath_str(
                ckpt_path
            )
            await _drive_reject_then_approve(
                app, initial_state, driver, "review-c5-thread-1"
            )
    finally:
        await saver.conn.close()

    _assert_stream_reentry_summary(recorder, driver)


@dataclass(frozen=True, slots=True)
class _ApprovalBranchCase:
    name: str
    resumes: tuple[dict[str, Any], ...]
    expected_summaries: int
    expected_outcomes: tuple[str, ...]


def _assert_branch_outcome(
    recorder: Recorder,
    observer: CellObserver,
    driver: ReviewFakeDriver,
    case: _ApprovalBranchCase,
) -> None:
    r = recorder.review_selection_summary()
    assert len(r.summary_stage_ids) == case.expected_summaries
    assert driver.call_counts["summary"] == case.expected_summaries
    assert driver.call_counts["follow_up"] == 1
    snap = observer.snapshot()
    approve_stages = [
        st for st in snap["stages"] if st["stage_key"] == "approve"
    ]
    assert tuple(st["approval_outcome"] for st in approve_stages) == (
        case.expected_outcomes
    )
    assert all(st["auto_approve"] is False for st in approve_stages)
    if case.name in ("form_submit", "choice_submit"):
        assert any(
            ev.get("event_type") == "approval_supplement"
            for ev in snap["events"]
        )


@pytest.mark.parametrize(
    "case",
    [
        _ApprovalBranchCase(
            "approve",
            ({"approved": True, "edits": None},),
            1,
            ("approved",),
        ),
        _ApprovalBranchCase(
            "form_submit",
            ({"approved": True, "fields": {"focus": "xylem"}},),
            1,
            ("form_or_selection_submit",),
        ),
        _ApprovalBranchCase(
            "choice_submit",
            ({"approved": False, "selected": ["branch_b"]},),
            1,
            ("form_or_selection_submit",),
        ),
        _ApprovalBranchCase(
            "cancel",
            ({"cancelled": True},),
            1,
            ("cancelled",),
        ),
        _ApprovalBranchCase(
            "reject_at_cap",
            ({"approved": False}, {"approved": False}),
            2,
            ("rejected_reenter_summary", "rejected_at_cap"),
        ),
    ],
    ids=lambda c: c.name,
)
async def test_review_stream_target_approval_branches(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: _ApprovalBranchCase,
) -> None:
    """Cover approve, form/choice submit, cancel, and reject-at-cap."""
    driver = ReviewFakeDriver(fail_revise_chapters=frozenset())
    _patch_review_runtime(monkeypatch, driver)
    saver = build_default_checkpointer(str(tmp_path / f"{case.name}.sqlite"))
    ctx, cell, recorder = build_review_context(
        experiment_id=f"exp-branch-{case.name}",
        cell_id=f"cell-{case.name}",
    )
    observer = CellObserver()
    thread_id = f"thread-{case.name}"
    try:
        with (
            cell_scope(ctx, cell=cell, observer=observer),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, initial_state = review_stream_target(
                "Plant drought stress signaling review"
            )
            state = await ainvoke_graph(
                app, initial_state, thread_id=thread_id
            )
            assert detect_interrupt(state, thread_id) is not None
            for payload in case.resumes:
                state = await aresume_graph(app, thread_id, payload)
            assert detect_interrupt(state, thread_id) is None
            assert "choices" in state["final_response"]
    finally:
        await saver.conn.close()

    _assert_branch_outcome(recorder, observer, driver, case)


async def test_product_auto_approve_observed_separately_and_never_human(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Product auto_approve=True never masquerades as human approval."""
    driver = ReviewFakeDriver(fail_revise_chapters=frozenset())
    _patch_review_runtime(monkeypatch, driver)
    saver = build_default_checkpointer(str(tmp_path / "auto.sqlite"))
    ctx, cell, _recorder = build_review_context(
        experiment_id="exp-prod-auto",
        cell_id="cell-prod-auto",
        execution_mode="product_baseline",
    )
    observer = CellObserver()
    agent = DeepResearchAgent(
        checkpointer=saver,
        review_config=ReviewConfig(),
        sensitive_config=SensitiveConfig.load(),
    )
    try:
        with cell_scope(ctx, cell=cell, observer=observer):
            result = await agent.arun(
                "Plant drought stress review",
                thread_id="prod-auto-thread",
                auto_approve=True,
            )
    finally:
        await saver.conn.close()

    assert result["choices"][0]["message"]["content"].startswith(
        "# Plant Drought Review (v1)"
    )
    snap = observer.snapshot()
    approve_stages = [
        st for st in snap["stages"] if st["stage_key"] == "approve"
    ]
    assert len(approve_stages) == 1
    assert approve_stages[0]["approval_source"] == "product_auto_approve"
    assert approve_stages[0]["auto_approve"] is True
    assert approve_stages[0]["human_approved"] is False
    assert _c5_review.is_human_approval(approve_stages[0]) is False
    assert any(
        ev.get("event_type") == "review_auto_approved"
        and ev.get("human_approved") is False
        for ev in snap["events"]
    )


async def test_isolated_checkpointer_rejects_memory_and_outside(
    tmp_path: Path,
) -> None:
    """Fail closed on MemorySaver, missing checkpointer, or outside root."""
    mem_agent = DeepResearchAgent(
        checkpointer=MemorySaver(),
        review_config=ReviewConfig(),
        sensitive_config=SensitiveConfig.load(),
    )
    with pytest.raises(ValueError, match="non_persistent_checkpointer"):
        _c5_review.verify_isolated_persistent_checkpointer(
            mem_agent.app, allowed_root=tmp_path
        )

    outside_dir = tmp_path / "outside"
    allowed_dir = tmp_path / "allowed"
    outside_dir.mkdir()
    allowed_dir.mkdir()
    outside_saver = build_default_checkpointer(str(outside_dir / "bad.sqlite"))
    try:
        out_agent = DeepResearchAgent(
            checkpointer=outside_saver,
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        with pytest.raises(ValueError, match="checkpointer_outside_root"):
            _c5_review.verify_isolated_persistent_checkpointer(
                out_agent.app, allowed_root=allowed_dir
            )
    finally:
        await _close_saver(outside_saver)


def test_recorder_expect_units_and_select_output_contracts() -> None:
    """Validate closed keys, bool rejection, forks, and partial export."""
    rec = Recorder()
    stage: Row = freeze_row({"stage_id": "st-rev-1", "stage_key": "revise"})
    units = (
        freeze_row({"work_unit_id": "wu-3", "unit_index": 3}),
        freeze_row({"work_unit_id": "wu-1", "unit_index": 1}),
        freeze_row({"work_unit_id": "wu-2", "unit_index": 2}),
    )
    rec.expect_units(stage, units)
    assert [u["unit_index"] for u in rec.expected_units("st-rev-1")] == [
        1,
        2,
        3,
    ]

    # Reject bool-as-int
    with pytest.raises(ExperimentError) as bad_bool:
        rec.expect_units(
            freeze_row({"stage_id": "st-bad", "stage_key": "draft"}),
            (freeze_row({"work_unit_id": "wu-b", "unit_index": True}),),
        )
    assert bad_bool.value.code == "invalid_type"

    # Reject overwriting frozen stage
    with pytest.raises(ExperimentError) as overwrite_stage:
        rec.expect_units(stage, units[:2])
    assert overwrite_stage.value.code == "key_conflict"

    # Select unit 1 only -> partial export still has all 3 units
    rec.select_output(
        freeze_row({"stage_id": "st-rev-1", "work_unit_id": "wu-1"}),
        freeze_row(
            {
                "source": "unit_output",
                "unit_status": "succeeded",
                "selected_output_digest": sha256_text("out-1"),
                "actual_output_digest": sha256_text("out-1"),
            }
        ),
    )
    # Reject conflicting overwrite on unit 1
    with pytest.raises(ExperimentError) as conflict_err:
        rec.select_output(
            freeze_row({"stage_id": "st-rev-1", "work_unit_id": "wu-1"}),
            freeze_row(
                {
                    "source": "unit_output",
                    "unit_status": "succeeded",
                    "selected_output_digest": sha256_text("out-1-other"),
                    "actual_output_digest": sha256_text("out-1-other"),
                }
            ),
        )
    assert conflict_err.value.code == "conflicting_output_selection"

    # Reject ambiguous fork candidates on unit 3
    with pytest.raises(ExperimentError) as fork_err:
        rec.select_output(
            freeze_row({"stage_id": "st-rev-1", "work_unit_id": "wu-3"}),
            freeze_row(
                {
                    "source": "unit_output",
                    "unit_status": "succeeded",
                    "selected_output_digest": sha256_text("fork-a"),
                    "candidates": (
                        {
                            "candidate_id": "cand-a",
                            "eligible": True,
                            "output_digest": sha256_text("fork-a"),
                        },
                        {
                            "candidate_id": "cand-b",
                            "eligible": True,
                            "output_digest": sha256_text("fork-b"),
                        },
                    ),
                }
            ),
        )
    assert fork_err.value.code == "ambiguous_fork_selection"

    # Reject draft substitution claiming revision succeeded
    with pytest.raises(ExperimentError) as bad_sub:
        rec.select_output(
            freeze_row({"stage_id": "st-rev-1", "work_unit_id": "wu-2"}),
            freeze_row(
                {
                    "source": "draft",
                    "unit_status": "succeeded",
                    "selected_output_digest": sha256_text("draft-2"),
                    "substitution_source_unit_id": "wu-draft-2",
                    "substitution_reason": "revision_empty_after_retry",
                }
            ),
        )
    assert bad_sub.value.code == "invalid_selection_state"

    exports = rec.stage_unit_exports("st-rev-1")
    assert [u["unit_index"] for u in exports] == [1, 2, 3]
    assert [u["unit_status"] for u in exports] == [
        "succeeded",
        "not_started",
        "not_started",
    ]


async def test_ordinary_review_unchanged_without_experiment_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ordinary Review preserves identical text, fallback, and approval."""
    driver = ReviewFakeDriver()
    _patch_review_runtime(monkeypatch, driver)
    agent = DeepResearchAgent(
        checkpointer=MemorySaver(),
        review_config=ReviewConfig(),
        sensitive_config=SensitiveConfig.load(),
    )
    initial = agent.initial_state("Plant drought stress signaling review")
    paused = await ainvoke_graph(agent.app, initial, thread_id="ord-rev-1")
    assert detect_interrupt(paused, "ord-rev-1") is not None
    final = await aresume_graph(
        agent.app, "ord-rev-1", {"approved": True, "edits": None}
    )
    assert final["final_response"]["choices"][0]["message"][
        "content"
    ].startswith("# Plant Drought Review (v1)")
    assert _c5_review.current_review_unit_context() is None
    assert _c5_review.current_review_checkpointer() is None


def test_stripped_env_experiments_import_and_review_boundary(
    tmp_path: Path,
) -> None:
    """Stripped env imports experiments cleanly and Review never imports it."""
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}",
        "HOME": str(tmp_path),
    }
    code = (
        "import importlib, sys; "
        "mod = importlib.import_module('mcp_server_phytomni.experiments'); "
        "assert hasattr(mod.Recorder, 'expect_units'); "
        "assert hasattr(mod.Recorder, 'select_output'); "
        "assert 'mcp_server_phytomni.agents.review' not in sys.modules; "
        "assert 'mcp_server_phytomni.mcp' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(tmp_path),
        capture_output=True,
        check=False,
        env=env,
        text=True,
        timeout=25,
    )
    assert proc.returncode == 0, proc.stderr
    assert not (tmp_path / ".cache").exists()

    review_dir = (
        _REPO_ROOT / "src" / "mcp_server_phytomni" / "agents" / "review"
    )
    for py_file in sorted(review_dir.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "experiments" not in alias.name
            elif isinstance(node, ast.ImportFrom):
                assert "experiments" not in (node.module or "")
