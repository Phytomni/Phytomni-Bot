# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial regression tests for C5 Review unit and recorder contracts."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
from langgraph.checkpoint.memory import MemorySaver
from mcp.shared.exceptions import McpError

from mcp_server_phytomni.agents.review import _c5_review
from mcp_server_phytomni.agents.review import summary as review_summary_mod
from mcp_server_phytomni.agents.review.agent import DeepResearchAgent
from mcp_server_phytomni.agents.review.state import DeepResearchState
from mcp_server_phytomni.agents.shared.profiles import current_stage_role
from mcp_server_phytomni.config.defaults import ReviewConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.experiments import (
    ExperimentError,
    Recorder,
    cell_scope,
)
from mcp_server_phytomni.runtime.agent_registry import clear_agent_registry
from mcp_server_phytomni.runtime.checkpoint_backend import (
    build_default_checkpointer,
)
from tests.support.c5_review_fakes import (
    build_review_context,
    make_review_chat_response,
    make_review_doc,
    sha256_text,
)

pytestmark = pytest.mark.agent


@pytest.fixture(autouse=True)
def _clean_registry() -> Any:
    """Keep agent registry isolated across Review C5 regression tests."""
    clear_agent_registry()
    yield
    clear_agent_registry()


def _stage(
    stage_id: str = "st-rev-1",
    *,
    stage_key: str = "revise",
    seq: int = 1,
    **extra: Any,
) -> dict[str, Any]:
    return {
        "stage_id": stage_id,
        "stage_key": stage_key,
        "stage_entry_seq": seq,
        **extra,
    }


def _units(
    count: int = 2, prefix: str = "wu-rev"
) -> tuple[dict[str, Any], ...]:
    return tuple(
        {"work_unit_id": f"{prefix}-{i}", "unit_index": i}
        for i in range(1, count + 1)
    )


def _uref(
    stage_id: str = "st-rev-1", uid: str = "wu-rev-1", **extra: Any
) -> dict[str, Any]:
    return {"stage_id": stage_id, "work_unit_id": uid, **extra}


def _ok_out(label: str = "rev-1", **extra: Any) -> dict[str, Any]:
    dig = sha256_text(label)
    return {
        "source": "unit_output",
        "unit_status": "succeeded",
        "selected_output_digest": dig,
        "actual_output_digest": dig,
        **extra,
    }


def _cand(
    cid: str,
    *,
    eligible: Any = True,
    label: str = "rev-1",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "candidate_id": cid,
        "eligible": eligible,
        "output_digest": sha256_text(label),
        **extra,
    }


@pytest.mark.parametrize(
    ("stage", "units", "code"),
    [
        ("not-a-map", _units(), "invalid_type"),
        ({"stage_key": "revise"}, _units(), "missing_field"),
        (_stage(secret_extra_key=1), _units(), "unexpected_field"),
        (_stage("bad id!"), _units(), "invalid_id"),
        (_stage(seq=0), _units(), "invalid_value"),
        (_stage(stage_entry_seq=True), _units(), "invalid_type"),
        (_stage(stage_order=-1), _units(), "invalid_value"),
        (_stage(upstream_input_source="rogue"), _units(), "invalid_value"),
        (_stage(stage_input_digest="not-sha"), _units(), "invalid_sha256"),
        (_stage(reentry_reason="bad reason!"), _units(), "invalid_format"),
        (_stage(prior_stage_id="st-missing"), _units(), "unknown_stage"),
        (_stage(), "not-a-sequence", "invalid_type"),
        (
            _stage(),
            (
                {"work_unit_id": "wu-1", "unit_index": 1},
                {"work_unit_id": "wu-1", "unit_index": 2},
            ),
            "duplicate_key",
        ),
        (
            _stage(),
            (
                {"work_unit_id": "wu-1", "unit_index": 1},
                {"work_unit_id": "wu-2", "unit_index": 1},
            ),
            "duplicate_key",
        ),
        (
            _stage(),
            ({"work_unit_id": "wu-1", "unit_index": True},),
            "invalid_type",
        ),
    ],
)
def test_recorder_expect_units_parser_rejections(
    stage: Any, units: Any, code: str
) -> None:
    """expect_units rejects malformed payloads without echoing unknown keys."""
    rec = Recorder()
    with pytest.raises(ExperimentError) as exc_info:
        rec.expect_units(stage, units)
    assert exc_info.value.code == code
    assert "secret_extra_key" not in str(exc_info.value)


def test_recorder_expect_units_scope_and_entry_seq_conflicts() -> None:
    """Scope checks, duplicate stage_entry_seq, and cross-stage unit IDs."""
    biz = Recorder(scope_mode="business")
    with pytest.raises(ExperimentError) as biz_exc:
        biz.expect_units(_stage(), _units(1))
    assert biz_exc.value.code == "business_write_forbidden"

    exp_rec = Recorder(scope_mode="exploratory", allowed_stages=("revise",))
    exp_rec.expect_units(_stage("st-exp-1"), _units(1, prefix="wu-e"))
    exp_rec.select_output(_uref("st-exp-1", "wu-e-1"), _ok_out("exp-1"))
    assert len(exp_rec.expected_units("st-exp-1")) == 1
    with pytest.raises(ExperimentError) as unauth_stage:
        exp_rec.expect_units(
            _stage("st-exp-draft", stage_key="draft"), _units(1, prefix="wu-d")
        )
    assert unauth_stage.value.code == "stage_not_authorized"

    rec = Recorder()
    rec.expect_units(_stage("st-rev-1"), _units(2))
    with pytest.raises(ExperimentError) as dup_seq:
        rec.expect_units(_stage("st-rev-dup", seq=1), _units(1, "wu-other"))
    assert dup_seq.value.code == "key_conflict"

    with pytest.raises(ExperimentError) as dup_uid:
        rec.expect_units(
            _stage("st-rev-2", seq=2),
            ({"work_unit_id": "wu-rev-1", "unit_index": 1},),
        )
    assert dup_uid.value.code == "duplicate_key"


@pytest.mark.parametrize(
    ("unit", "output", "code"),
    [
        (_uref("st-missing"), _ok_out(), "unknown_stage"),
        (_uref(stage_key="draft"), _ok_out(), "parent_mismatch"),
        (_uref(uid="wu-unknown"), _ok_out(), "unexpected_unit"),
        (_uref(unit_index=2), _ok_out(), "parent_mismatch"),
        (
            _uref(),
            {
                "source": "bogus",
                "unit_status": "succeeded",
                "selected_output_digest": sha256_text("x"),
            },
            "invalid_value",
        ),
        (
            _uref(),
            {
                "source": "unit_output",
                "unit_status": "bogus",
                "selected_output_digest": sha256_text("x"),
            },
            "invalid_value",
        ),
        (
            _uref(),
            {
                "source": "draft",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("d"),
            },
            "missing_field",
        ),
        (
            _uref(),
            _ok_out(substitution_source_unit_id="wu-draft-1"),
            "invalid_selection_state",
        ),
        (
            _uref(),
            {
                "source": "unit_output",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("x"),
            },
            "invalid_selection_state",
        ),
        (
            _uref(),
            {
                "source": "none",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("x"),
            },
            "invalid_selection_state",
        ),
        (_uref(), _ok_out(failure_cost={"cost_usd": True}), "invalid_type"),
        (
            _uref(),
            _ok_out(failure_cost={"cost_usd": float("nan")}),
            "invalid_value",
        ),
        (_uref(), _ok_out(failure_cost={"cost_usd": -0.5}), "invalid_value"),
        (_uref(), _ok_out(versions="not-a-seq"), "invalid_type"),
        (
            _uref(),
            _ok_out(
                versions=(
                    {"version_id": "v1", "kind": "draft", "status": "empty"},
                    {
                        "version_id": "v1",
                        "kind": "revision",
                        "status": "empty",
                    },
                )
            ),
            "duplicate_key",
        ),
        (
            _uref(),
            _ok_out(
                versions=(
                    {"version_id": "v1", "kind": "bad", "status": "succeeded"},
                )
            ),
            "invalid_value",
        ),
        (
            _uref(),
            _ok_out(
                versions=(
                    {"version_id": "v1", "kind": "draft", "status": "bad"},
                )
            ),
            "invalid_value",
        ),
        (_uref(), _ok_out(missing_evidence_reasons="no"), "invalid_type"),
        (_uref(), _ok_out(missing_evidence_reasons=(None,)), "invalid_format"),
        (_uref(), _ok_out(candidates="not-seq"), "invalid_type"),
        (
            _uref(),
            _ok_out(candidates=(_cand("c1"), _cand("c1", eligible=False))),
            "duplicate_key",
        ),
        (
            _uref(),
            _ok_out(candidates=(_cand("c1", eligible=1),)),
            "invalid_type",
        ),
        (
            _uref(),
            _ok_out(candidates=(_cand("c1", source="bad_src"),)),
            "invalid_value",
        ),
        (
            _uref(),
            _ok_out(candidates=(_cand("c1", label="other", rank=0),)),
            "ambiguous_fork_selection",
        ),
        (
            _uref(),
            _ok_out(candidates=(_cand("c1", source="draft"),)),
            "ambiguous_fork_selection",
        ),
    ],
)
def test_recorder_select_output_parser_and_consistency_rejections(
    unit: Any, output: Any, code: str
) -> None:
    """select_output enforces strict keys, types, versions, and candidates."""
    rec = Recorder()
    rec.expect_units(_stage(), _units(2))
    with pytest.raises(ExperimentError) as exc_info:
        rec.select_output(unit, output)
    assert exc_info.value.code == code


def test_recorder_idempotency_cycles_and_summary_queries() -> None:
    """Verify idempotency, substitution cycle checks, and query edge paths."""
    rec = Recorder()
    empty_summary = rec.review_selection_summary()
    assert empty_summary.revise_stage_id is None
    assert not empty_summary.order

    for method in (
        rec.expected_units,
        rec.selected_outputs,
        rec.stage_unit_exports,
    ):
        with pytest.raises(ExperimentError) as unk:
            method("st-unknown")
        assert unk.value.code == "unknown_stage"

    rec.expect_units(_stage("st-rev-1"), _units(3))
    out1 = _ok_out(
        "rev-1",
        failure_cost={"failed_attempts": 0, "cost_usd": 0.25},
        missing_evidence_reasons=("low_recall",),
        candidates=(
            _cand("c-win", source="unit_output", rank=0),
            _cand("c-drop", eligible=False, label="rev-drop"),
        ),
    )
    unit1 = _uref(stage_key="revise", unit_index=1)
    rec.select_output(unit1, out1)
    rec.select_output(unit1, out1)

    with pytest.raises(ExperimentError) as self_cyc:
        rec.select_output(
            _uref(uid="wu-rev-2"),
            {
                "source": "draft",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("d2"),
                "substitution_source_unit_id": "wu-rev-2",
                "substitution_reason": "self_ref",
            },
        )
    assert self_cyc.value.code == "substitution_cycle"

    rec.select_output(
        _uref(uid="wu-rev-2"),
        {
            "source": "draft",
            "unit_status": "failed",
            "selected_output_digest": sha256_text("d2"),
            "substitution_source_unit_id": "wu-rev-3",
            "substitution_reason": "chain_a",
        },
    )
    with pytest.raises(ExperimentError) as two_cyc:
        rec.select_output(
            _uref(uid="wu-rev-3"),
            {
                "source": "draft",
                "unit_status": "failed",
                "selected_output_digest": sha256_text("d3"),
                "substitution_source_unit_id": "wu-rev-2",
                "substitution_reason": "chain_b",
            },
        )
    assert two_cyc.value.code == "substitution_cycle"

    assert set(rec.selected_outputs("st-rev-1").keys()) == {1, 2}
    assert len(rec.stage_instances()) == 1
    summary = rec.review_selection_summary(revise_stage_id="st-rev-1")
    assert summary.order == (1, 2, 3)
    assert summary.revision_failed == (2, 3)
    assert summary.stage_unit_exports[2]["unit_status"] == "not_started"

    biz = Recorder(scope_mode="business")
    with pytest.raises(ExperimentError) as biz_sel:
        biz.select_output(unit1, out1)
    assert biz_sel.value.code == "business_write_forbidden"


async def test_evidence_partial_and_total_failure_exports_all_units() -> None:
    """Evidence reduce exports every expected unit on partial/total failure."""
    ctx_partial, cell_partial, rec_partial = build_review_context(
        cell_id="cell-ev-partial"
    )
    with cell_scope(ctx_partial, cell=cell_partial):
        agent = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        dims = ["Ch1", "Ch2", "Ch3"]
        state = cast(
            DeepResearchState,
            {**agent.initial_state("drought"), "research_dimensions": dims},
        )
        await agent.retrieve_prepare_tasks_node(state)
        _c5_review.observe_worker_outcome("evidence", 0, succeeded=True)
        _c5_review.observe_worker_outcome(
            "evidence",
            1,
            succeeded=False,
            error_code="retrieval_timeout",
        )
        _c5_review.observe_worker_outcome("evidence", 2, succeeded=True)
        await agent.retrieve_reduce_node(
            cast(
                DeepResearchState,
                {
                    **state,
                    "retrieve_indexed_results": [
                        (0, [make_review_doc(1)]),
                        (2, [make_review_doc(3)]),
                    ],
                    "retrieve_failed_indices": [1],
                },
            )
        )
    ev_stage = rec_partial.stage_instances("evidence")[0]
    ev_exports = rec_partial.stage_unit_exports(ev_stage["stage_id"])
    assert [u["unit_status"] for u in ev_exports] == [
        "succeeded",
        "failed",
        "succeeded",
    ]
    assert ev_exports[1]["source"] == "none"

    ctx_all_fail, cell_all_fail, rec_all_fail = build_review_context(
        cell_id="cell-ev-all-fail"
    )
    with cell_scope(ctx_all_fail, cell=cell_all_fail):
        agent_fail = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        state_fail = cast(
            DeepResearchState,
            {
                **agent_fail.initial_state("drought"),
                "research_dimensions": ["Ch1", "Ch2"],
                "retrieve_indexed_results": [],
                "retrieve_failed_indices": [0, 1],
            },
        )
        await agent_fail.retrieve_prepare_tasks_node(state_fail)
        with pytest.raises(McpError):
            await agent_fail.retrieve_reduce_node(state_fail)
    fail_stage = rec_all_fail.stage_instances("evidence")[0]
    fail_exports = rec_all_fail.stage_unit_exports(fail_stage["stage_id"])
    assert [u["unit_status"] for u in fail_exports] == ["failed", "failed"]


async def test_draft_and_revise_edge_failures_and_ambiguous_forks() -> None:
    """Draft failure, empty draft, failure record, and ambiguous forks."""
    _c5_review.record_review_unit_attempt_cost(
        "revise", unit_index=1, attempt_count=2
    )
    ctx, cell, rec = build_review_context(cell_id="cell-edge-forks")
    with cell_scope(ctx, cell=cell):
        _c5_review.record_review_unit_attempt_cost(
            "revise", unit_index=1, attempt_count=2
        )
        agent = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(),
            sensitive_config=SensitiveConfig.load(),
        )
        base = cast(
            DeepResearchState,
            {
                **agent.initial_state("drought"),
                "research_dimensions": ["Ch1", "Ch2"],
                "dimension_params": [
                    {"subtopic": "Ch1"},
                    {"subtopic": "Ch2"},
                ],
            },
        )
        await agent.draft_prepare_tasks_node(base)
        _c5_review.observe_worker_outcome(
            "draft", 1, succeeded=False, error_code=None
        )
        await agent.draft_reduce_node(
            cast(
                DeepResearchState,
                {
                    **base,
                    "draft_indexed_results": [(0, "Draft 1 body"), (1, "")],
                },
            )
        )
        draft_stage = rec.stage_instances("draft")[0]["stage_id"]
        assert [
            u["unit_status"] for u in rec.stage_unit_exports(draft_stage)
        ] == ["succeeded", "failed"]

        await agent.revised_prepare_tasks_node(
            cast(
                DeepResearchState,
                {
                    **base,
                    "draft_contents": ["Draft 1 body", ""],
                    "review_contents": ["Fix 1", "Fix 2"],
                },
            )
        )
        await agent.revised_reduce_node(
            cast(
                DeepResearchState,
                {
                    **base,
                    "draft_contents": ["Draft 1 body", ""],
                    "revised_indexed_results": [(0, ""), (1, "")],
                    "failures": [{"task_label": "revised:0"}],
                },
            )
        )
        rev_stage = rec.stage_instances("revise")[0]["stage_id"]
        rev_exports = rec.stage_unit_exports(rev_stage)
        assert rev_exports[0]["source"] == "draft"
        assert (
            rev_exports[0]["substitution_reason"]
            == "revision_failed_fallback_to_draft"
        )
        assert rev_exports[1]["source"] == "none"

    for stage_kind in ("draft", "revise"):
        fork_ctx, fork_cell, _fork_rec = build_review_context(
            cell_id=f"cell-fork-{stage_kind}"
        )
        with (
            cell_scope(fork_ctx, cell=fork_cell),
            pytest.raises(ExperimentError) as exc_info,
        ):
            if stage_kind == "draft":
                _c5_review.observe_indexed_reduce(
                    "draft", "drafter", [(0, "fork-A"), (0, "fork-B")], 1
                )
            else:
                _c5_review.observe_revised_reduce(
                    {"research_dimensions": ["Ch1"]},
                    [(0, "rev-A"), (0, "rev-B")],
                    ["draft-1"],
                )
        assert exc_info.value.code == "ambiguous_fork_selection"


async def _fake_verify_claims(
    *,
    answer_text: str,
    doc_list: Any,
    verifier_chat: Any,
    verify_enabled: bool,
    verify_limits: tuple[int, int],
) -> list[dict[str, Any]]:
    assert verify_enabled and doc_list and verify_limits[0] > 0
    await verifier_chat("verify claims")
    if "EMPTY_CLAIMS" in answer_text:
        return []
    return [
        {
            "claim_id": "claim-001",
            "claim_text": "ABA regulates stomata",
            "evidence": [
                {
                    "doc_id": "document 001",
                    "doc_version": None,
                    "locator": None,
                    "snippet": "Arabidopsis and rice drought",
                    "relation": "supports",
                }
            ],
        }
    ]


async def test_summary_claim_verifier_and_report_nested_role_scopes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify nested role scopes in summary claim verifier and report.py."""
    seen_roles: list[tuple[str, str] | None] = []
    docs = [{**make_review_doc(1), "number": "001", "doc_id": "document 001"}]
    monkeypatch.setattr(
        review_summary_mod,
        "verify_claim_evidence_post_hoc",
        _fake_verify_claims,
    )

    ctx, cell, _rec = build_review_context(cell_id="cell-nested-roles")
    with cell_scope(ctx, cell=cell):
        agent = DeepResearchAgent(
            checkpointer=MemorySaver(),
            review_config=ReviewConfig(CLAIM_EVIDENCE_VERIFY_ENABLED=True),
            sensitive_config=SensitiveConfig.load(),
        )

        async def _fake_chat(_prompt: str, **_kwargs: Any) -> Any:
            seen_roles.append(current_stage_role())
            return make_review_chat_response("Revised section text [001]")

        monkeypatch.setattr(agent, "_chat", _fake_chat)
        base_state = agent.initial_state("drought")

        res_claims = await agent.summary_post_node(
            cast(
                DeepResearchState,
                {
                    **base_state,
                    "chat_response": make_review_chat_response(
                        "ABA regulates stomata [001]"
                    ),
                    "all_raw_doc_list": docs,
                    "add_doc_list": [],
                },
            )
        )
        assert "final_response" in res_claims

        follow_delta = await agent.follow_up_prep_node(
            cast(
                DeepResearchState,
                {
                    **base_state,
                    "summary_content": res_claims["summary_content"],
                    "all_raw_doc_list": docs,
                    "add_doc_list": [],
                    "final_response": res_claims["final_response"],
                },
            )
        )
        assert "final_response" in follow_delta

        _c5_review.begin_summary_stage(base_state)
        res_empty = await agent.summary_post_node(
            cast(
                DeepResearchState,
                {
                    **base_state,
                    "chat_response": make_review_chat_response("EMPTY_CLAIMS"),
                    "all_raw_doc_list": docs,
                    "add_doc_list": [],
                },
            )
        )
        assert "final_response" not in res_empty

        async def _fake_ka_arun(**kwargs: Any) -> list[dict[str, Any]]:
            assert kwargs.get("user_query")
            seen_roles.append(current_stage_role())
            return [
                {
                    **make_review_doc(2),
                    "number": "002",
                    "doc_id": "plant-ch-2",
                }
            ]

        monkeypatch.setattr(agent.ka, "arun", _fake_ka_arun)
        feedback_out = await agent.feedback_rag(
            0,
            "Initial Arabidopsis drought draft [001]",
            (
                '{"has_critical_gaps": true, '
                '"search_queries": ["Arabidopsis rice drought pathway"]}'
            ),
            docs,
            original_query="Arabidopsis rice drought stress",
            subtopic="Arabidopsis rice drought pathway",
        )
        assert feedback_out["revised_content"] and feedback_out["add_doc_list"]

    assert ("summary", "claim_verifier") in seen_roles
    assert ("revise", "supplementary_retriever") in seen_roles
    assert ("revise", "reviser") in seen_roles
    assert ("revise", "citation_auditor") in seen_roles


async def test_checkpointer_edge_rejections(tmp_path: Path) -> None:
    """Reject None, MemorySaver, :memory: SQLite, and outside/symlink DBs."""
    with pytest.raises(ValueError, match="missing_checkpointer"):
        _c5_review.verify_isolated_persistent_checkpointer(
            SimpleNamespace(checkpointer=None), allowed_root=tmp_path
        )
    with pytest.raises(ValueError, match="non_persistent_checkpointer"):
        _c5_review.verify_isolated_persistent_checkpointer(
            SimpleNamespace(checkpointer=MemorySaver()), allowed_root=tmp_path
        )

    mem_sqlite = build_default_checkpointer(":memory:")
    try:
        with pytest.raises(ValueError, match="non_persistent_checkpointer"):
            _c5_review.verify_isolated_persistent_checkpointer(
                SimpleNamespace(checkpointer=mem_sqlite), allowed_root=tmp_path
            )
    finally:
        await mem_sqlite.conn.close()

    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    real_db = outside_dir / "real.sqlite"
    inside_dir = tmp_path / "inside"
    inside_dir.mkdir()
    link_db = inside_dir / "link.sqlite"
    saver = build_default_checkpointer(str(real_db))
    try:
        link_db.symlink_to(real_db)
        with pytest.raises(ValueError, match="checkpointer_outside_root"):
            _c5_review.verify_isolated_persistent_checkpointer(
                SimpleNamespace(checkpointer=saver), allowed_root=inside_dir
            )
        link_saver = build_default_checkpointer(str(link_db))
        try:
            with pytest.raises(
                ValueError, match="checkpointer_outside_root|symlink_forbidden"
            ):
                _c5_review.verify_isolated_persistent_checkpointer(
                    SimpleNamespace(checkpointer=link_saver),
                    allowed_root=inside_dir,
                )
        finally:
            await link_saver.conn.close()
    finally:
        await saver.conn.close()


def test_human_approval_guard_and_unknown_action() -> None:
    """is_human_approval rejects non-human sources; resume handles unknowns."""
    base_ok = {
        "auto_approve": False,
        "approval_source": "human_resume",
        "human_approved": True,
        "approval_outcome": "approved",
    }
    assert _c5_review.is_human_approval(cast(Any, "not-a-mapping")) is False
    assert (
        _c5_review.is_human_approval({**base_ok, "auto_approve": True})
        is False
    )
    assert (
        _c5_review.is_human_approval(
            {**base_ok, "approval_source": "product_auto_approve"}
        )
        is False
    )
    assert (
        _c5_review.is_human_approval(
            {**base_ok, "approval_source": "human_interrupt"}
        )
        is False
    )
    assert (
        _c5_review.is_human_approval({**base_ok, "approval_source": None})
        is False
    )
    assert (
        _c5_review.is_human_approval({**base_ok, "human_approved": False})
        is False
    )
    assert (
        _c5_review.is_human_approval(
            {**base_ok, "approval_outcome": "rejected"}
        )
        is False
    )
    assert _c5_review.is_human_approval(base_ok) is True
    assert (
        _c5_review.is_human_approval(
            {**base_ok, "approval_outcome": "form_or_selection_submit"}
        )
        is True
    )

    _c5_review.observe_auto_approve_resume("t-noop")
    ctx, cell, rec = build_review_context(cell_id="cell-unknown-action")
    with cell_scope(ctx, cell=cell):
        _c5_review.observe_approval_resume(
            {"review_round": 0},
            {"action": "custom_noop"},
            3,
        )
    assert rec.stage_instances("approve")
