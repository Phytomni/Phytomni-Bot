# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial TDD regressions for C5 Review isolation and recovery."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from langgraph.checkpoint.memory import MemorySaver
from mcp.shared.exceptions import McpError
from mcp.types import INTERNAL_ERROR, ErrorData

from mcp_server_phytomni.agents.review import _c5_review
from mcp_server_phytomni.agents.review import agent as review_agent_mod
from mcp_server_phytomni.agents.review.agent import (
    DeepResearchAgent,
    review_stream_target,
)
from mcp_server_phytomni.agents.review.state import DeepResearchState
from mcp_server_phytomni.agents.shared import chat_subgraph
from mcp_server_phytomni.agents.shared.profiles import (
    current_controlled_hook,
    current_work_unit,
    suspend_stage_and_template_scope,
)
from mcp_server_phytomni.config.defaults import ReviewConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.contracts.bot_run_config import Row
from mcp_server_phytomni.experiments import (
    CellObserver,
    ExperimentError,
    Recorder,
    RunContext,
    cell_scope,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
    resolve_checkpoints_db_path,
)
from mcp_server_phytomni.runtime.langgraph_runner import ainvoke_graph
from mcp_server_phytomni.runtime.resume import aresume_graph, detect_interrupt
from mcp_server_phytomni.runtime.task_manager import resolve_tasks_db_path
from tests.support.c5_review_fakes import (
    ReviewFakeDriver,
    build_review_context,
    build_review_multi_cell_context,
    make_review_doc,
    sha256_text,
)

pytestmark = pytest.mark.agent


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    """Keep agent registry isolated across adversarial Review C5 tests."""
    clear_agent_registry()
    yield
    clear_agent_registry()


def _patch_driver(
    monkeypatch: pytest.MonkeyPatch, driver: ReviewFakeDriver
) -> None:
    monkeypatch.setattr(chat_subgraph, "CHAT_APP", driver.build_chat_app())
    monkeypatch.setattr(review_agent_mod, "CHAT_APP", driver.build_chat_app())
    monkeypatch.setattr(
        review_agent_mod,
        "build_knowledge_app",
        lambda *_a, **_kw: driver.build_knowledge_app(),
    )
    monkeypatch.setattr(
        DeepResearchAgent, "_feedback_rag", driver.make_feedback_rag()
    )


def _assert_b1_scopes_and_mismatches(
    ctx: RunContext, cell_a: Row, rec: Recorder
) -> None:
    for fn in (
        rec.review_selection_summary,
        lambda: rec.stage_instances("summary"),
        lambda: rec.expected_units("st-revise-1"),
    ):
        with pytest.raises(ExperimentError) as amb:
            fn()
        assert amb.value.code == "ambiguous_scope"

    sum_a = rec.review_selection_summary(
        scope=("exp-concurrent", "cell-rev-a", "")
    )
    sum_b = rec.review_selection_summary(
        scope=("exp-concurrent", "cell-rev-b", "")
    )
    assert sum_a.order == (1, 2, 3, 4) and sum_a.revision_failed == (2,)
    assert sum_b.order == (1, 2, 3, 4) and sum_b.revision_failed == (2,)

    with cell_scope(ctx, cell=cell_a):
        hook = current_controlled_hook()
        assert hook is not None
        with pytest.raises(ExperimentError) as bad_exp:
            hook.expect_units(
                {
                    "experiment_id": "wrong-exp",
                    "stage_id": "st-bad-1",
                    "stage_key": "draft",
                },
                ({"work_unit_id": "wu-x-1", "unit_index": 1},),
            )
        assert bad_exp.value.code == "parent_mismatch"
        with pytest.raises(ExperimentError) as bad_cell:
            hook.select_output(
                {
                    "cell_id": "cell-rev-b",
                    "stage_id": "st-revise-1",
                    "work_unit_id": "wu-revise-1-1",
                },
                {"source": "none", "unit_status": "failed"},
            )
        assert bad_cell.value.code == "parent_mismatch"


async def test_b1_concurrent_cells_shared_recorder_and_ambiguous_scope(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two concurrent C5 cells + ordinary Review isolate scopes cleanly."""
    _patch_driver(
        monkeypatch, ReviewFakeDriver(fail_revise_chapters=frozenset({2}))
    )
    ctx, cells, rec = build_review_multi_cell_context(
        ("cell-rev-a", "cell-rev-b"), experiment_id="exp-concurrent"
    )
    saver_a = build_default_checkpointer(str(tmp_path / "a.sqlite"))
    saver_b = build_default_checkpointer(str(tmp_path / "b.sqlite"))

    async def _run_cell(cell: Row, saver: Any, tid: str) -> None:
        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, init = review_stream_target("Plant drought signaling")
            paused = await ainvoke_graph(app, init, thread_id=tid)
            assert detect_interrupt(paused, tid) is not None
            done = await aresume_graph(
                app, tid, {"approved": True, "edits": None}
            )
            assert detect_interrupt(done, tid) is None

    async def _run_ordinary() -> str:
        agent = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        paused = await ainvoke_graph(
            agent.app, agent.initial_state("drought"), thread_id="ord-conc"
        )
        assert detect_interrupt(paused, "ord-conc") is not None
        final = await aresume_graph(
            agent.app, "ord-conc", {"approved": True, "edits": None}
        )
        return str(final["final_response"]["choices"][0]["message"]["content"])

    try:
        _, _, ord_text = await asyncio.gather(
            _run_cell(cells[0], saver_a, "tid-a"),
            _run_cell(cells[1], saver_b, "tid-b"),
            _run_ordinary(),
        )
    finally:
        await saver_a.conn.close()
        await saver_b.conn.close()

    assert ord_text.startswith("# Plant Drought Review")
    _assert_b1_scopes_and_mismatches(ctx, cells[0], rec)


def test_b2_duplicate_and_oob_indexed_results_fail_closed() -> None:
    """Duplicate indices never KeyError; out-of-bounds indices fail closed."""
    ctx, cell, rec = build_review_context(cell_id="cell-b2-dup")
    with cell_scope(ctx, cell=cell):
        _c5_review.freeze_fanout_stage("draft", "drafter", 2)
        _c5_review.observe_indexed_reduce(
            "draft",
            "drafter",
            [(0, "same-0"), (0, "same-0"), (1, "body-1")],
            expected_count=2,
        )
        _c5_review.observe_revised_reduce(
            {"research_dimensions": ["Ch1"]},
            [(0, "rev-1"), (0, "rev-1")],
            ["draft-1"],
        )
    assert len(rec.stage_unit_exports("st-draft-1")) == 2
    assert len(rec.stage_unit_exports("st-revise-1")) == 1

    for bad_idx in (-1, 2):
        oob_ctx, oob_cell, _ = build_review_context(
            cell_id=f"cell-oob-d-{abs(bad_idx)}"
        )
        with cell_scope(oob_ctx, cell=oob_cell):
            _c5_review.freeze_fanout_stage("draft", "drafter", 2)
            with pytest.raises(ExperimentError) as exc_d:
                _c5_review.observe_indexed_reduce(
                    "draft",
                    "drafter",
                    [(0, "ok"), (bad_idx, "rogue")],
                    expected_count=2,
                )
            assert exc_d.value.code == "unexpected_unit"

        oob_r_ctx, oob_r_cell, _ = build_review_context(
            cell_id=f"cell-oob-r-{abs(bad_idx)}"
        )
        with cell_scope(oob_r_ctx, cell=oob_r_cell):
            _c5_review.freeze_fanout_stage("revise", "reviser", 2)
            with pytest.raises(ExperimentError) as exc_r:
                _c5_review.observe_revised_reduce(
                    {"research_dimensions": ["Ch1", "Ch2"]},
                    [(0, "ok"), (bad_idx, "rogue")],
                    ["d1", "d2"],
                )
            assert exc_r.value.code == "unexpected_unit"


async def test_b3_prod_db_internal_symlink_and_streaming_isolation(
    tmp_path: Path,
) -> None:
    """Reject prod DBs, internal symlinks, unscoped C5, and global leaks."""
    prod_ckpt = build_default_checkpointer(resolve_checkpoints_db_path())
    try:
        with pytest.raises(ValueError, match="production_checkpointer"):
            _c5_review.verify_isolated_persistent_checkpointer(
                SimpleNamespace(checkpointer=prod_ckpt), allowed_root=None
            )
    finally:
        await prod_ckpt.conn.close()

    prod_tasks = build_default_checkpointer(resolve_tasks_db_path())
    try:
        with pytest.raises(ValueError, match="production_checkpointer"):
            _c5_review.verify_isolated_persistent_checkpointer(
                SimpleNamespace(checkpointer=prod_tasks), allowed_root=None
            )
    finally:
        await prod_tasks.conn.close()

    # Symlink INSIDE allowed_root pointing to another file INSIDE allowed_root
    target_db = tmp_path / "real_inside.sqlite"
    link_db = tmp_path / "alias_inside.sqlite"
    s_real = build_default_checkpointer(str(target_db))
    await s_real.conn.close()
    link_db.symlink_to(target_db)
    s_link = build_default_checkpointer(str(link_db))
    try:
        with pytest.raises(ValueError, match="symlink_forbidden"):
            _c5_review.verify_isolated_persistent_checkpointer(
                SimpleNamespace(checkpointer=s_link), allowed_root=tmp_path
            )
    finally:
        await s_link.conn.close()

    # Controlled experiment without review_checkpointer_scope fails closed
    ctx, cell, _ = build_review_context(cell_id="cell-no-ckpt")
    with (
        cell_scope(ctx, cell=cell),
        pytest.raises(RuntimeError, match="isolated_checkpointer"),
    ):
        review_stream_target("Plant drought review")

    # Scoped checkpointer outside isolated registry must NOT leak globally
    saver1 = build_default_checkpointer(str(tmp_path / "iso1.sqlite"))
    saver2 = build_default_checkpointer(str(tmp_path / "iso2.sqlite"))
    try:
        with _c5_review.review_checkpointer_scope(saver1):
            _, tok1 = _c5_review.current_review_checkpointer_binding()
            app1, _ = review_stream_target("Plant drought review")
            assert app1.checkpointer is saver1
        app_after, _ = review_stream_target("Plant drought review")
        assert app_after.checkpointer is not saver1
        with _c5_review.review_checkpointer_scope(saver2):
            _, tok2 = _c5_review.current_review_checkpointer_binding()
            assert tok1 is not None and tok2 is not None and tok2 > tok1
    finally:
        await saver1.conn.close()
        await saver2.conn.close()


async def test_m1_retry_then_succeed_unit_attempt_wiring_and_mcp_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Retry-then-succeed keeps cost; McpError is recorded before raise."""
    ctx, cell, rec = build_review_context(cell_id="cell-m1-retry")
    obs = CellObserver()
    with cell_scope(ctx, cell=cell, observer=obs):
        agent = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        _c5_review.freeze_fanout_stage("draft", "drafter", 1)
        with _c5_review.review_unit_scope("draft", "drafter", task_index=0):
            hook = current_controlled_hook()
            assert hook is not None
            hook.record_attempt(
                {
                    "outcome": "failed",
                    "call_category": "model",
                    "error_code": "timeout",
                    "prompt_tokens": 10,
                    "completion_tokens": 0,
                    "duration_ms": 42,
                }
            )
            _c5_review.observe_worker_outcome(
                "draft", 0, succeeded=False, error_code="timeout"
            )
            hook.record_attempt(
                {
                    "outcome": "succeeded",
                    "call_category": "model",
                    "prompt_tokens": 12,
                    "completion_tokens": 20,
                    "duration_ms": 50,
                }
            )
            _c5_review.observe_worker_outcome("draft", 0, succeeded=True)
        _c5_review.observe_indexed_reduce(
            "draft", "drafter", [(0, "Recovered draft")], expected_count=1
        )

        # Non-model retrieval failure must NOT increment model_calls
        _c5_review.freeze_fanout_stage("evidence", "retriever", 1)
        with _c5_review.review_unit_scope(
            "evidence", "retriever", task_index=0
        ):
            hook = current_controlled_hook()
            assert hook is not None
            hook.record_attempt(
                {
                    "outcome": "failed",
                    "call_category": "retrieval",
                    "error_code": "css_timeout",
                    "duration_ms": 30,
                }
            )
            _c5_review.observe_worker_outcome(
                "evidence", 0, succeeded=False, error_code="css_timeout"
            )
        _c5_review.observe_evidence_reduce(
            {"research_dimensions": ["Ch1"]}, {}, {0}
        )

        # Verify revised_worker_node records failure BEFORE re-raising McpError
        async def _boom_mcp(*_a: Any, **_kw: Any) -> dict[str, Any]:
            raise McpError(
                ErrorData(code=INTERNAL_ERROR, message="retrieval down")
            )

        monkeypatch.setattr(agent, "_feedback_rag", _boom_mcp)
        _c5_review.freeze_fanout_stage("revise", "reviser", 1)
        with pytest.raises(McpError):
            await agent.revised_worker_node(
                cast(
                    DeepResearchState,
                    {
                        "task_index": 0,
                        "subtopic": "Ch1",
                        "draft_content": "d1",
                        "review_content": "{}",
                        "raw_doc_list": [make_review_doc(1)],
                        "original_user_query": "drought",
                    },
                )
            )
        _c5_review.observe_revised_reduce(
            {"research_dimensions": ["Ch1"]}, [(0, "")], ["d1"]
        )

    draft_exp = rec.stage_unit_exports("st-draft-1")[0]
    assert draft_exp["unit_status"] == "succeeded"
    assert draft_exp["source"] == "unit_output"
    assert draft_exp["attempt_count"] == 2
    assert draft_exp["failure_cost"]["failed_attempts"] == 1
    assert draft_exp["failure_cost"]["model_calls"] == 1
    assert draft_exp["failure_cost"]["prompt_tokens"] == 10

    ev_exp = rec.stage_unit_exports("st-evidence-1")[0]
    assert ev_exp["unit_status"] == "failed"
    assert ev_exp["attempt_count"] == 1
    assert ev_exp["failure_cost"]["failed_attempts"] == 1
    assert ev_exp["failure_cost"]["duration_ms"] == 30
    assert "model_calls" not in ev_exp["failure_cost"]

    attempts = obs.snapshot()["attempts"]
    assert len(attempts) == 3
    draft_attempts = [a for a in attempts if a.get("stage_id") == "st-draft-1"]
    assert len(draft_attempts) == 2
    assert all(a.get("work_unit_id") == "wu-draft-1-1" for a in draft_attempts)
    assert all(a.get("unit_index") == 1 for a in draft_attempts)

    rev_exp = rec.stage_unit_exports("st-revise-1")[0]
    assert rev_exp["source"] == "draft"
    assert rev_exp["failure_cost"]["failed_attempts"] == 1
    assert rev_exp["error_code"] == "revision_mcp_error"


def test_r2_m1_suspend_stage_and_template_scope_suspends_work_unit() -> None:
    """suspend_stage_and_template_scope suspends work_unit and attempt sink."""
    ctx, cell, rec = build_review_context(cell_id="cell-suspend-wu")
    obs = CellObserver()
    with cell_scope(ctx, cell=cell, observer=obs):
        _c5_review.freeze_fanout_stage("draft", "drafter", 1)
        with _c5_review.review_unit_scope("draft", "drafter", task_index=0):
            outer_unit = current_work_unit()
            assert outer_unit is not None
            assert outer_unit["work_unit_id"] == "wu-draft-1-1"
            hook = current_controlled_hook()
            assert hook is not None
            with suspend_stage_and_template_scope():
                assert current_work_unit() is None
                hook.record_attempt(
                    {
                        "outcome": "failed",
                        "call_category": "model",
                        "prompt_tokens": 99,
                    }
                )
            assert current_work_unit() == outer_unit
        _c5_review.observe_indexed_reduce(
            "draft", "drafter", [(0, "Clean outer draft")], expected_count=1
        )
    inner_attempt = obs.snapshot()["attempts"][0]
    assert inner_attempt.get("work_unit_id") is None
    assert inner_attempt.get("stage_id") is None
    draft_exp = rec.stage_unit_exports("st-draft-1")[0]
    assert draft_exp["attempt_count"] == 1
    assert draft_exp["failure_cost"] == {}


def test_m2_all_failed_draft_critique_and_unsubstituted_revise_failed() -> (
    None
):
    """All-failed draft, critique, and unsubstituted revise report failed."""
    ctx, cell, _rec = build_review_context(cell_id="cell-m2-allfail")
    obs = CellObserver()
    with cell_scope(ctx, cell=cell, observer=obs):
        _c5_review.freeze_fanout_stage("draft", "drafter", 2)
        _c5_review.observe_indexed_reduce(
            "draft", "drafter", [(0, ""), (1, "")], expected_count=2
        )
        _c5_review.freeze_fanout_stage("critique", "critic", 2)
        _c5_review.observe_indexed_reduce(
            "critique",
            "critic",
            [(0, "{}"), (1, "{}")],
            expected_count=2,
            empty_sentinel="{}",
        )
        _c5_review.freeze_fanout_stage("revise", "reviser", 2)
        _c5_review.observe_revised_reduce(
            {"research_dimensions": ["Ch1", "Ch2"]},
            [(0, ""), (1, "")],
            ["", ""],
        )
    stages = {st["stage_key"]: st for st in obs.snapshot()["stages"]}
    for key in ("draft", "critique", "revise"):
        assert stages[key]["stage_status"] == "failed"
        assert stages[key]["aggregation_status"] == "failed"


def test_m3_is_human_approval_strict_whitelist() -> None:
    """is_human_approval accepts ONLY approval_source == 'human_resume'."""
    valid = {
        "auto_approve": False,
        "approval_source": "human_resume",
        "human_approved": True,
        "approval_outcome": "approved",
    }
    assert _c5_review.is_human_approval(valid) is True
    for bad_source in (
        None,
        "",
        "human_interrupt",
        "product_auto_approve",
        "script_override",
    ):
        assert (
            _c5_review.is_human_approval(
                {**valid, "approval_source": bad_source}
            )
            is False
        )
    no_src = {k: v for k, v in valid.items() if k != "approval_source"}
    assert _c5_review.is_human_approval(no_src) is False


def test_m4_zero_eligible_candidates_exact_paths_and_prior_stage_checks() -> (
    None
):
    """Zero eligible candidates, exact missing paths, prior_stage checks."""
    rec = Recorder()
    rec.expect_units(
        {"stage_id": "st-sum-1", "stage_key": "summary", "stage_entry_seq": 1},
        ({"work_unit_id": "wu-sum-1", "unit_index": 1},),
    )
    # 0 eligible candidates when source != none
    with pytest.raises(ExperimentError) as zero_cand:
        rec.select_output(
            {"stage_id": "st-sum-1", "work_unit_id": "wu-sum-1"},
            {
                "source": "unit_output",
                "unit_status": "succeeded",
                "selected_output_digest": sha256_text("s1"),
                "candidates": (
                    {
                        "candidate_id": "c1",
                        "eligible": False,
                        "output_digest": sha256_text("s1"),
                    },
                ),
            },
        )
    assert zero_cand.value.code == "no_eligible_candidate"

    # Exact missing field paths for source == "draft"
    rec.expect_units(
        {"stage_id": "st-rev-1", "stage_key": "revise", "stage_entry_seq": 1},
        ({"work_unit_id": "wu-r-1", "unit_index": 1},),
    )
    for payload, expected_path in (
        (
            {
                "source": "draft",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("d"),
                "substitution_reason": "r",
            },
            "output.substitution_source_unit_id",
        ),
        (
            {
                "source": "draft",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("d"),
                "substitution_source_unit_id": "wu-d-1",
            },
            "output.substitution_reason",
        ),
        (
            {
                "source": "draft",
                "unit_status": "failed",
                "substitution_source_unit_id": "wu-d-1",
                "substitution_reason": "r",
            },
            "output.selected_output_digest",
        ),
    ):
        with pytest.raises(ExperimentError) as miss:
            rec.select_output(
                {"stage_id": "st-rev-1", "work_unit_id": "wu-r-1"}, payload
            )
        assert miss.value.code == "missing_field"
        assert miss.value.path == expected_path

    # prior_stage_id wrong stage_key -> parent_mismatch
    with pytest.raises(ExperimentError) as bad_key:
        rec.expect_units(
            {
                "stage_id": "st-rev-2",
                "stage_key": "revise",
                "stage_entry_seq": 2,
                "prior_stage_id": "st-sum-1",
            },
            ({"work_unit_id": "wu-r-2", "unit_index": 1},),
        )
    assert bad_key.value.code == "parent_mismatch"

    # prior_stage_id non-monotonic entry_seq -> invalid_value
    rec.expect_units(
        {"stage_id": "st-sum-3", "stage_key": "summary", "stage_entry_seq": 3},
        ({"work_unit_id": "wu-sum-3", "unit_index": 1},),
    )
    with pytest.raises(ExperimentError) as non_mono:
        rec.expect_units(
            {
                "stage_id": "st-sum-2",
                "stage_key": "summary",
                "stage_entry_seq": 2,
                "prior_stage_id": "st-sum-3",
            },
            ({"work_unit_id": "wu-sum-2", "unit_index": 1},),
        )
    assert non_mono.value.code == "invalid_value"


async def test_minor2_plan_prefreeze_before_llm() -> None:
    """Plan pre-freezes st-plan-1 before LLM so failures still export."""
    ctx_p, cell_p, rec_p = build_review_context(cell_id="cell-plan-pre")
    with cell_scope(ctx_p, cell=cell_p):
        agent = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        await agent.plan_query_prep_node(agent.initial_state("drought"))
    plan_stages = rec_p.stage_instances("plan")
    assert len(plan_stages) == 1
    assert (
        rec_p.stage_unit_exports(plan_stages[0]["stage_id"])[0]["unit_status"]
        == "not_started"
    )


async def test_minor4_cross_scope_resume_hydrates_tracker(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resuming in a fresh cell_scope hydrates stage_seq and prior digest."""
    _patch_driver(
        monkeypatch, ReviewFakeDriver(fail_revise_chapters=frozenset())
    )
    saver = build_default_checkpointer(str(tmp_path / "cross.sqlite"))
    ctx, cell, rec = build_review_context(cell_id="cell-cross-scope")
    tid = "cross-scope-thread"
    try:
        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, init = review_stream_target("Plant drought stress review")
            assert (
                detect_interrupt(
                    await ainvoke_graph(app, init, thread_id=tid), tid
                )
                is not None
            )

        with (
            cell_scope(ctx, cell=cell, observer=CellObserver()),
            _c5_review.review_checkpointer_scope(saver),
        ):
            app, _ = review_stream_target("Plant drought stress review")
            assert (
                detect_interrupt(
                    await aresume_graph(
                        app,
                        tid,
                        {"approved": False, "reason": "needs_detail"},
                    ),
                    tid,
                )
                is not None
            )
            assert (
                detect_interrupt(
                    await aresume_graph(
                        app, tid, {"approved": True, "edits": None}
                    ),
                    tid,
                )
                is None
            )
    finally:
        await saver.conn.close()

    r = rec.review_selection_summary()
    assert len(r.summary_stage_ids) == 2
    s1_out = rec.selected_outputs(r.summary_stage_ids[0])[1]
    s2_out = rec.selected_outputs(r.summary_stage_ids[1])[1]
    assert s2_out["prior_output_digest"] == s1_out["selected_output_digest"]
    assert s2_out["rejection_reason"] == "needs_detail"
