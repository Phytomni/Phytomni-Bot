# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 Task 17 tests: whole-chain switch, stage replay, and downstream scope."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    Rows,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.experiments import (
    ExperimentError,
    Recorder,
    RunContext,
    StageReplayResult,
    bind_intervention,
    cell_scope,
    current_intervention_bindings,
    default_stage_catalog,
    evaluate_effective_change_scope,
    partition_2x2_bindings,
    replay_stage,
    run_cell,
    verify_provenance_chain,
)
from tests.support.c5_intervention_fakes import (
    InterventionReplayExecutor,
    ReplayExecConfig,
    build_continued_unit,
    build_intervention_context,
    build_ordered_section_inputs,
    build_provenance_hop_record,
    build_replay_section,
    model_only_cell_spec,
    review_single_stage_bindings,
    sha256_text,
)

pytestmark = pytest.mark.agent

_REPO_ROOT = Path(__file__).resolve().parents[2]


async def _verify_three_strata(bindings: Rows, ctx: RunContext) -> None:
    """Replay baseline, candidate, and independent cross-sections."""
    for kind in ("baseline", "candidate", "independent"):
        in_rows, in_dig = build_ordered_section_inputs(
            (1, 2), stage_key="revise", role="reviser", salt=f"stratum-{kind}"
        )
        sec = build_replay_section(
            {
                "section_id": f"sec-{kind}-1",
                "section_kind": kind,
                "replay_kind": "local_replay",
                "bindings": bindings,
                "ordered_inputs": in_rows,
                "section_digest": in_dig,
                "source_run_id": f"run-src-{kind}",
                "expected_unit_indices": (1, 2),
                "target_unit_indices": (1, 2),
                "budget_id": f"rbudget-{kind}",
            }
        )
        res = await replay_stage(sec, ctx)
        assert res.section_kind == kind and res.stage_complete
        assert not res.adds_independent_sample
        assert res.independent_sample_delta == 0


async def _run_downstream_pair(
    recorder: Recorder,
) -> tuple[StageReplayResult, StageReplayResult]:
    """Run stale-input and fresh-input downstream replays over critique."""
    crit_bindings = review_single_stage_bindings(stage_key="critique")
    old_crit = sha256_text("critique-old-baseline")
    new_crit = sha256_text("critique-new-candidate")
    frozen_rules = sha256_text("frozen-revise-rules-v1")
    ds_in, ds_dig = build_ordered_section_inputs(
        (1,), stage_key="revise", role="reviser", salt="ds-pair"
    )
    ds_spec = {
        "upstream_stage_key": "critique",
        "downstream_stage_key": "revise",
        "old_upstream_output_digest": old_crit,
        "new_upstream_output_digest": new_crit,
        "local_output_observed": True,
        "frozen_downstream_rules_digest": frozen_rules,
    }
    results: list[StageReplayResult] = []
    for tag, consumed in (("stale", old_crit), ("fresh", new_crit)):
        ex = InterventionReplayExecutor(
            ReplayExecConfig(
                bound_model="phyto-model-a",
                overrides={
                    "downstream_input_override": consumed,
                    "downstream_rules_override": frozen_rules,
                },
            )
        )
        ctx, _, _ = build_intervention_context(
            ex, {"stage_key": "critique"}, recorder=recorder
        )
        sec = build_replay_section(
            {
                "section_id": f"sec-ds-{tag}",
                "section_kind": "independent",
                "replay_kind": "downstream_replay",
                "bindings": crit_bindings,
                "ordered_inputs": ds_in,
                "section_digest": ds_dig,
                "source_run_id": "run-src-ds-1",
                "expected_unit_indices": (1,),
                "target_unit_indices": (1,),
                "budget_id": f"rbudget-ds-{tag}",
                "downstream_spec": ds_spec,
            }
        )
        results.append(await replay_stage(sec, ctx))
    return results[0], results[1]


def _assert_reentry_and_rogue_stage(bindings: Rows) -> None:
    """Check re-entry missed swap and unauthorized non-target stage drift."""
    sum_bindings = review_single_stage_bindings(stage_key="summary")
    reentry_scope = evaluate_effective_change_scope(
        sum_bindings,
        freeze_row(
            {
                "expected_units": {"summary": [1]},
                "observations": [
                    build_provenance_hop_record(
                        {
                            "stage_key": "summary",
                            "node_name": "summary_post_node",
                            "role": "synthesizer",
                            "bound_model": "phyto-model-b",
                            "stage_entry_seq": 1,
                            "stage_id": "st-sum-1",
                        }
                    ),
                    build_provenance_hop_record(
                        {
                            "stage_key": "summary",
                            "node_name": "summary_post_node",
                            "role": "synthesizer",
                            "bound_model": "phyto-model-a",
                            "model_profile": "model-profile-a",
                            "deployment_version": "deploy-a-2026.12",
                            "stage_entry_seq": 2,
                            "stage_id": "st-sum-2",
                        }
                    ),
                ],
            }
        ),
    )
    assert not reentry_scope.stage_complete
    assert not reentry_scope.reentry_complete
    assert "reentry_swap_missed" in reentry_scope.reasons

    rogue_scope = evaluate_effective_change_scope(
        bindings,
        freeze_row(
            {
                "expected_units": {"revise": [1]},
                "observations": [
                    build_provenance_hop_record(
                        {
                            "stage_key": "revise",
                            "node_name": "revised_worker_node",
                            "role": "reviser",
                            "bound_model": "phyto-model-b",
                        }
                    ),
                    build_provenance_hop_record(
                        {
                            "stage_key": "draft",
                            "node_name": "draft_worker_node",
                            "role": "drafter",
                            "bound_model": "phyto-model-b",
                        }
                    ),
                ],
            }
        ),
    )
    assert not rogue_scope.stage_complete and rogue_scope.confounded
    assert "unauthorized_stage_change" in rogue_scope.reasons
    assert len(rogue_scope.unauthorized_stage_changes) == 1


async def test_effective_change_scope() -> None:
    """Cover 3 cross-sections, 1/10, 10/10, reentry, 9+1, rogue, and stale."""
    bindings = review_single_stage_bindings(stage_key="revise")
    ten = tuple(range(1, 11))
    in_10, dig_10 = build_ordered_section_inputs(ten, stage_key="revise")
    ctx, _cell, recorder = build_intervention_context(
        InterventionReplayExecutor()
    )

    await _verify_three_strata(bindings, ctx)

    partial = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-partial-1of10",
                "section_kind": "baseline",
                "replay_kind": "local_replay",
                "bindings": bindings,
                "ordered_inputs": in_10,
                "section_digest": dig_10,
                "source_run_id": "run-src-10ch",
                "expected_unit_indices": ten,
                "target_unit_indices": (1,),
                "budget_id": "rbudget-partial",
            }
        ),
        ctx,
    )
    full = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-full-10of10",
                "section_kind": "candidate",
                "replay_kind": "local_replay",
                "bindings": bindings,
                "ordered_inputs": in_10,
                "section_digest": dig_10,
                "source_run_id": "run-src-10ch-full",
                "expected_unit_indices": ten,
                "target_unit_indices": ten,
                "budget_id": "rbudget-full",
                "max_unit_executions": 10,
            }
        ),
        ctx,
    )
    assert full.stage_complete and not full.unit_only and full.new_units == 10

    _assert_reentry_and_rogue_stage(bindings)

    continued_9 = tuple(
        build_continued_unit(idx, {"source_run_id": "run-src-recover-1"})
        for idx in range(1, 10)
    )
    recovered = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-recovered-9plus1",
                "section_kind": "baseline",
                "replay_kind": "local_replay",
                "bindings": bindings,
                "ordered_inputs": in_10,
                "section_digest": dig_10,
                "source_run_id": "run-src-recover-1",
                "expected_unit_indices": ten,
                "target_unit_indices": (10,),
                "continued_units": continued_9,
                "budget_id": "rbudget-recover",
                "max_unit_executions": 2,
            }
        ),
        ctx,
    )
    assert recovered.continued_units == 9 and recovered.total_units == 10

    stale, fresh = await _run_downstream_pair(recorder)
    assert fresh.local_observed and fresh.propagated
    assert fresh.effective_scope.stage_complete and not fresh["reasons"]

    # Exact Plan L738-740 assertions
    assert partial.unit_only and not partial.stage_complete
    assert recovered.stage_complete and recovered.new_units == 1
    assert stale.local_observed and not stale.propagated


def _assert_broken_provenance_hops() -> None:
    """Reject profile-only claims and every broken hop in the 5-hop chain."""
    rev_bindings = review_single_stage_bindings(stage_key="revise")
    base = thaw_row(
        build_provenance_hop_record(
            {
                "stage_key": "revise",
                "node_name": "revised_worker_node",
                "role": "reviser",
                "bound_model": "phyto-model-b",
            }
        )
    )
    mutations: tuple[tuple[str, Any], ...] = (
        (
            "profile_only_unverified",
            lambda d: d.update(wrapper=None, final_request=None, witness=None),
        ),
        (
            "final_request_model_mismatch",
            lambda d: d["final_request"].update(bound_model="phyto-model-a"),
        ),
        (
            "witness_dispatch_mismatch",
            lambda d: d["witness"].update(dispatch_id="disp-other"),
        ),
        (
            "branch_node_mismatch",
            lambda d: d["branch"].update(node_name="wrong_node"),
        ),
        (
            "witness_unconfirmed",
            lambda d: d["witness"].update(
                dispatch_confirmation="send_unknown"
            ),
        ),
        (
            "wrapper_model_mismatch",
            lambda d: d["wrapper"].update(bound_model="phyto-model-a"),
        ),
        (
            "witness_digest_mismatch",
            lambda d: d["witness"].update(request_digest="0" * 64),
        ),
        (
            "witness_model_mismatch",
            lambda d: d["witness"].update(observed_model="phyto-model-a"),
        ),
    )
    for expected_break, mutate in mutations:
        broken = thaw_row(base)
        mutate(broken)
        verdict = verify_provenance_chain(freeze_row(broken), rev_bindings)
        assert not verdict["verified"]
        assert expected_break in verdict["breaks"]


def test_full_provenance_chain_across_four_agents_and_broken_hops() -> None:
    """Verify 5-hop chain across Chat/Knowledge/Data/Review and break traps."""
    cases = (
        (
            "chat",
            "chat-direct-v1",
            "wf-chat-direct-v1",
            "generate",
            "generate_node",
            "generator",
        ),
        (
            "knowledge",
            "knowledge-hybrid-v1",
            "wf-knowledge-hybrid-v1",
            "generate",
            "generate_prep_node",
            "generator",
        ),
        (
            "data",
            "data-rewrite-v1",
            "wf-data-rewrite-v1",
            "rewrite",
            "rewrite_prep_node",
            "rewriter",
        ),
        (
            "review",
            "review-deep-v1",
            "wf-review-deep-v1",
            "revise",
            "revised_worker_node",
            "reviser",
        ),
    )
    for fam, wf_p, wf_v, st_k, node, role in cases:
        bindings = bind_intervention(
            model_only_cell_spec(
                f"cell-{fam}-1",
                fam,
                {
                    "workflow_profile": wf_p,
                    "workflow_version": wf_v,
                    "intervention_scope": "single_stage",
                    "stage_key": st_k,
                },
            ),
            default_stage_catalog(fam),
        )
        obs = build_provenance_hop_record(
            {
                "workflow_family": fam,
                "stage_key": st_k,
                "node_name": node,
                "role": role,
                "bound_model": "phyto-model-b",
                "workflow_profile": wf_p,
                "workflow_version": wf_v,
            }
        )
        verdict = verify_provenance_chain(obs, bindings)
        assert verdict["verified"] is True and verdict["breaks"] == ()
    _assert_broken_provenance_hops()


def test_unit_statuses_are_never_interchangeable() -> None:
    """Keep unreachable/skipped/missing/failed/succeeded/substituted apart."""
    bindings = review_single_stage_bindings(stage_key="revise")
    statuses = ("succeeded", "substituted", "failed", "skipped", "unreachable")
    obs = [
        build_provenance_hop_record(
            {
                "stage_key": "revise",
                "node_name": "revised_worker_node",
                "role": "reviser",
                "bound_model": "phyto-model-b",
                "unit_index": idx,
                "unit_status": status,
            }
        )
        for idx, status in enumerate(statuses, start=1)
    ]
    scope = evaluate_effective_change_scope(
        bindings,
        freeze_row(
            {
                "expected_units": {"revise": [1, 2, 3, 4, 5, 6]},
                "observations": obs,
            }
        ),
    )
    assert not scope.stage_complete and scope.swapped_unit_count == 1
    assert dict(scope.status_counts) == {
        "unreachable": 1,
        "skipped": 1,
        "missing": 1,
        "failed": 1,
        "succeeded": 1,
        "substituted": 1,
    }
    for code in (
        "unit_unreachable",
        "unit_skipped",
        "unit_missing",
        "unit_failed",
        "unit_substituted",
    ):
        assert code in scope.reasons


def test_2x2_matrix_separates_single_factor_edges_and_diagonal() -> None:
    """Never merge 2x2 single-factor edges with the combined diagonal."""
    cat_v1 = default_stage_catalog("chat", workflow_version="wf-chat-v1")
    cat_v2 = default_stage_catalog("chat", workflow_version="wf-chat-v2")
    specs = (
        (
            "cell-2x2-base",
            "none",
            "baseline",
            "wf-chat-v1",
            "chat-direct-v1",
            "phyto-model-a",
            "model-profile-a",
            cat_v1,
        ),
        (
            "cell-2x2-model",
            "whole_chain",
            "model_only",
            "wf-chat-v1",
            "chat-direct-v1",
            "phyto-model-b",
            "model-profile-b",
            cat_v1,
        ),
        (
            "cell-2x2-wf",
            "whole_chain",
            "workflow_only",
            "wf-chat-v2",
            "chat-direct-v2",
            "phyto-model-a",
            "model-profile-a",
            cat_v2,
        ),
        (
            "cell-2x2-diag",
            "whole_chain",
            "model_and_workflow",
            "wf-chat-v2",
            "chat-direct-v2",
            "phyto-model-b",
            "model-profile-b",
            cat_v2,
        ),
    )
    groups = tuple(
        bind_intervention(
            freeze_row(
                {
                    "cell_id": cid,
                    "workflow_family": "chat",
                    "workflow_profile": wfp,
                    "baseline_workflow_profile": "chat-direct-v1",
                    "workflow_version": wfv,
                    "baseline_workflow_version": "wf-chat-v1",
                    "catalog_version": "cat-v1",
                    "intervention_scope": sc,
                    "design_role": role,
                    "model_profile": mp,
                    "baseline_model_profile": "model-profile-a",
                    "bound_model": bm,
                    "baseline_bound_model": "phyto-model-a",
                }
            ),
            cat,
        )
        for cid, sc, role, wfv, wfp, bm, mp, cat in specs
    )
    part = partition_2x2_bindings(groups)
    assert part["baseline"] == ("cell-2x2-base",)
    assert part["single_factor_edges"]["model_only"] == ("cell-2x2-model",)
    assert part["single_factor_edges"]["workflow_only"] == ("cell-2x2-wf",)
    assert part["combined_diagonal"] == ("cell-2x2-diag",)
    assert set(part["single_factor_cell_ids"]).isdisjoint(
        set(part["diagonal_cell_ids"])
    )
    with pytest.raises(ExperimentError) as conf_err:
        bind_intervention(
            model_only_cell_spec(
                "cell-2x2-bad",
                "chat",
                {
                    "workflow_profile": "chat-direct-v2",
                    "baseline_workflow_profile": "chat-direct-v1",
                    "workflow_version": "wf-chat-v2",
                    "baseline_workflow_version": "wf-chat-v1",
                },
            ),
            cat_v2,
        )
    assert conf_err.value.code == "factor_conflation"


async def test_scope_and_runner_wiring() -> None:
    """Verify ``cell_scope``, ``run_cell``, and ``Recorder`` integration."""
    cat = default_stage_catalog("chat")
    bindings = bind_intervention(
        model_only_cell_spec(
            "cell-chat-wire-1",
            "chat",
            {
                "experiment_id": "exp-wire-1",
                "arm_id": "arm-chat-b",
                "workflow_profile": "chat-direct-v1",
                "workflow_version": "wf-chat-direct-v1",
            },
        ),
        cat,
    )
    seen: list[Rows] = []

    async def _wire_exec(_cell_input: Row, _ctx: Any) -> Row:
        seen.append(current_intervention_bindings())
        return freeze_row(
            {
                "outcome": "succeeded",
                "output_digest": sha256_text("chat-wire-out"),
                "reported_model": "phyto-model-b-srv",
            }
        )

    ctx, cell, recorder = build_intervention_context(
        _wire_exec,
        {
            "experiment_id": "exp-wire-1",
            "cell_id": "cell-chat-wire-1",
            "arm_id": "arm-chat-b",
            "workflow_profile": "chat-direct-v1",
            "workflow_version": "wf-chat-direct-v1",
            "intervention_scope": "full_workflow",
            "stage_key": None,
            "selected_agent": "chat",
            "evidence_mode": "none",
        },
    )
    assert current_intervention_bindings() == ()
    with cell_scope(ctx, cell=cell, intervention_bindings=bindings):
        assert len(current_intervention_bindings()) == len(bindings)
    assert current_intervention_bindings() == ()

    await run_cell(cell, ctx, intervention_catalog=cat)
    assert len(seen) == 1 and len(seen[0]) == len(bindings)
    assert len(recorder.intervention_bindings("cell-chat-wire-1")) == len(
        bindings
    )

    biz_rec = Recorder(scope_mode="business")
    with pytest.raises(ExperimentError) as biz_err:
        biz_rec.record_intervention_bindings(bindings)
    assert biz_err.value.code == "business_write_forbidden"


def test_stripped_env_experiments_import(tmp_path: Path) -> None:
    """Stripped env imports experiments cleanly with zero eager agent/cache."""
    probe_script = "\n".join(
        (
            "import importlib, sys",
            "exp = importlib.import_module('mcp_server_phytomni.experiments')",
            "assert callable(exp.bind_intervention)",
            "assert callable(exp.replay_stage)",
            "disallowed = (",
            "    'mcp_server_phytomni.agents.chat',",
            "    'mcp_server_phytomni.agents.knowledge',",
            "    'mcp_server_phytomni.agents.data',",
            "    'mcp_server_phytomni.agents.review',",
            "    'mcp_server_phytomni.mcp',",
            ")",
            "assert all(mod not in sys.modules for mod in disallowed)",
        )
    )
    minimal_env = {
        "HOME": str(tmp_path),
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "PYTHONPATH": f"{_REPO_ROOT / 'src'}:{_REPO_ROOT}",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    completed = subprocess.run(
        (sys.executable, "-B", "-c", probe_script),
        env=minimal_env,
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=25,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert not (tmp_path / ".cache").exists()
