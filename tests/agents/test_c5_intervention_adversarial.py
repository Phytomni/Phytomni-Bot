# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Adversarial TDD tests covering BLOCKER-1..5, MAJOR-1..3, and MINOR-1..2."""

from __future__ import annotations

from typing import Any, cast

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.experiments import (
    ExperimentError,
    Recorder,
    bind_intervention,
    cell_scope,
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
    downstream_spec_payload,
    model_only_cell_spec,
    review_single_stage_bindings,
    revise_hop_record,
    sha256_text,
)

pytestmark = pytest.mark.agent


async def test_blocker1_downstream_order_and_stale_continuation() -> None:
    """Reject upstream>=downstream order and stale continued units."""
    crit_b = review_single_stage_bindings(stage_key="critique")
    old_c, new_c = sha256_text("crit-old"), sha256_text("crit-new")
    rules = sha256_text("revise-frozen-rules")
    ds_in, ds_dig = build_ordered_section_inputs((1,), stage_key="revise")
    base_ds = downstream_spec_payload(old_c, new_c, rules)
    ctx_ok, _, _ = build_intervention_context(
        InterventionReplayExecutor(
            ReplayExecConfig(
                bound_model="phyto-model-a",
                node_name="revised_worker_node",
                overrides={
                    "downstream_input_override": new_c,
                    "downstream_rules_override": rules,
                },
            )
        )
    )

    bad_order_sec = build_replay_section(
        {
            "section_id": "sec-b1-order",
            "section_kind": "independent",
            "replay_kind": "downstream_replay",
            "target_stage_key": "revise",
            "bindings": crit_b,
            "ordered_inputs": ds_in,
            "section_digest": ds_dig,
            "expected_unit_indices": (1,),
            "target_unit_indices": (1,),
            "downstream_spec": {**base_ds, "upstream_stage_key": "summary"},
        }
    )
    with pytest.raises(ExperimentError) as ord_err:
        await replay_stage(bad_order_sec, ctx_ok)
    assert ord_err.value.code == "invalid_stage_order"

    ds_in2, ds_dig2 = build_ordered_section_inputs((1, 2), stage_key="revise")
    stale_cont = build_continued_unit(
        1, {"source_run_id": "run-src-001", "bound_model": "phyto-model-a"}
    )
    with pytest.raises(ExperimentError) as cont_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-b1-cont",
                    "section_kind": "baseline",
                    "replay_kind": "downstream_replay",
                    "target_stage_key": "revise",
                    "bindings": crit_b,
                    "ordered_inputs": ds_in2,
                    "section_digest": ds_dig2,
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (2,),
                    "continued_units": (stale_cont,),
                    "downstream_spec": base_ds,
                }
            ),
            ctx_ok,
        )
    assert cont_err.value.code == "stale_continuation_unit"


async def test_blocker1_downstream_empty_output_and_confound() -> None:
    """Empty downstream output or rogue model/non-target drift blocks prop."""
    new_c = sha256_text("crit-new-2")
    rules = sha256_text("revise-rules-2")
    ds_in, ds_dig = build_ordered_section_inputs((1,), stage_key="revise")
    sec_base = {
        "section_kind": "independent",
        "replay_kind": "downstream_replay",
        "target_stage_key": "revise",
        "bindings": review_single_stage_bindings(stage_key="critique"),
        "ordered_inputs": ds_in,
        "section_digest": ds_dig,
        "expected_unit_indices": (1,),
        "target_unit_indices": (1,),
        "downstream_spec": downstream_spec_payload(
            sha256_text("crit-old-2"), new_c, rules
        ),
    }

    async def _empty_ds_exec(payload: Row, _ctx: Any) -> Row:
        prov = revise_hop_record(
            {
                "bound_model": "phyto-model-a",
                "model_profile": "model-profile-a",
                "deployment_version": "deploy-a-2026.12",
                "unit_index": 1,
                "work_unit_id": str(payload["work_unit_id"]),
            }
        )
        return freeze_row(
            {
                "unit_status": "succeeded",
                "output_digest": sha256_text("raw"),
                "bound_model": "phyto-model-a",
                "tool_calls": 0,
                "provenance": prov,
                "observed_downstream_input_digest": new_c,
                "observed_downstream_rules_digest": rules,
                "downstream_reexecuted": True,
                "downstream_output_digest": None,
            }
        )

    ctx_empty, _, _ = build_intervention_context(_empty_ds_exec)
    empty_res = await replay_stage(
        build_replay_section({**sec_base, "section_id": "sec-b1-empty"}),
        ctx_empty,
    )
    assert empty_res.local_observed and not empty_res.propagated

    ds_ov = {
        "downstream_input_override": new_c,
        "downstream_rules_override": rules,
    }
    rogue_ctx, _, _ = build_intervention_context(
        InterventionReplayExecutor(
            ReplayExecConfig(
                bound_model="phyto-model-c",
                node_name="revised_worker_node",
                overrides=ds_ov,
            )
        )
    )
    rogue_res = await replay_stage(
        build_replay_section({**sec_base, "section_id": "sec-b1-rogue-ds"}),
        rogue_ctx,
    )
    assert not rogue_res.propagated and rogue_res.effective_scope.confounded

    ctx_ok, _, _ = build_intervention_context(
        InterventionReplayExecutor(
            ReplayExecConfig(
                bound_model="phyto-model-a",
                node_name="revised_worker_node",
                overrides=ds_ov,
            )
        )
    )
    conf_res = await replay_stage(
        build_replay_section(
            {
                **sec_base,
                "section_id": "sec-b1-confound",
                "non_target_observations": (
                    revise_hop_record(
                        {
                            "stage_key": "draft",
                            "node_name": "draft_worker_node",
                            "role": "drafter",
                        }
                    ),
                ),
            }
        ),
        ctx_ok,
    )
    assert not conf_res.propagated and conf_res.effective_scope.confounded


def test_blocker2_provenance_nan_coupling_and_role_match() -> None:
    """Reject NaN, non-masking witness forgery, and unknown stage role."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    base = thaw_row(revise_hop_record())

    nan_obs = thaw_row(base)
    nan_obs["wrapper"]["bad_float"] = float("nan")
    with pytest.raises(ExperimentError) as nan_err:
        verify_provenance_chain(freeze_row(nan_obs), rev_b)
    assert nan_err.value.code == "invalid_value"

    coupled_forged = thaw_row(base)
    coupled_forged["branch"]["routing_changed"] = True
    coupled_forged["witness"]["dispatch_id"] = "disp-forged"
    v_cf = verify_provenance_chain(freeze_row(coupled_forged), rev_b)
    assert "routing_coupling_violation" in v_cf["breaks"]
    assert "witness_dispatch_mismatch" in v_cf["breaks"]

    bad_role = thaw_row(base)
    bad_role["role"] = "ghost_role"
    v_role = verify_provenance_chain(freeze_row(bad_role), rev_b)
    assert not v_role["verified"]
    assert "unregistered_stage_observation" in v_role["breaks"]


def test_blocker2_provenance_witness_deploy_and_rerank() -> None:
    """Enforce witness fields, deployment drift, non-exec, and rerank."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    base = thaw_row(revise_hop_record())

    no_w_dig = thaw_row(base)
    no_w_dig["witness"]["request_digest"] = None
    assert not verify_provenance_chain(freeze_row(no_w_dig), rev_b)["verified"]

    no_w_mod = thaw_row(base)
    no_w_mod["witness"]["observed_model"] = None
    assert not verify_provenance_chain(freeze_row(no_w_mod), rev_b)["verified"]

    dep_drift = thaw_row(base)
    dep_drift["final_request"]["deployment_verified_version"] = "deploy-rogue"
    dep_drift["witness"]["deployment_verified_version"] = "deploy-rogue"
    assert not verify_provenance_chain(freeze_row(dep_drift), rev_b)[
        "verified"
    ]

    bad_skip = thaw_row(base)
    bad_skip["unit_status"] = "skipped"
    bad_skip["branch"]["unit_status"] = "skipped"
    bad_skip["branch"]["execution_occurred"] = False
    bad_skip["witness"]["dispatch_confirmation"] = "confirmed_sent"
    v_sk = verify_provenance_chain(freeze_row(bad_skip), rev_b)
    assert "non_executed_status_conflict" in v_sk["breaks"]

    kn_b = bind_intervention(
        model_only_cell_spec(
            "cell-kn-1",
            "knowledge",
            {"workflow_version": "wf-knowledge-hybrid-v1"},
        ),
        default_stage_catalog("knowledge"),
    )
    kn_rerank = build_provenance_hop_record(
        {
            "workflow_family": "knowledge",
            "stage_key": "external_rerank",
            "node_name": "retrieve_node",
            "role": "reranker",
            "bound_model": "rerank-svc",
            "workflow_profile": "knowledge-hybrid-v1",
            "workflow_version": "wf-knowledge-hybrid-v1",
            "call_category": "external_rerank",
            "external_rerank_calls": 1,
        }
    )
    v_kn = verify_provenance_chain(kn_rerank, kn_b)
    assert "rerank_coupling_violation" not in v_kn["breaks"]


async def test_blocker3_whole_chain_subset_continued_and_exec() -> None:
    """Block 1-stage whole_chain, bad continued units, and forged subject."""
    rev_wc = bind_intervention(
        model_only_cell_spec(
            "cell-rev-wc",
            "review",
            {"workflow_version": "wf-review-deep-v1"},
        ),
        default_stage_catalog("review"),
    )
    one_stage_obs = build_provenance_hop_record(
        {
            "stage_key": "plan",
            "node_name": "plan_query_post_node",
            "role": "planner",
            "bound_model": "phyto-model-b",
        }
    )
    sc = evaluate_effective_change_scope(
        rev_wc,
        freeze_row(
            {"expected_units": {"plan": [1]}, "observations": [one_stage_obs]}
        ),
    )
    assert not sc.whole_chain_complete and not sc.stage_complete

    rev_b = review_single_stage_bindings(stage_key="revise")
    with pytest.raises(ExperimentError) as unv_err:
        evaluate_effective_change_scope(
            rev_b,
            freeze_row(
                {
                    "expected_units": {"revise": [1]},
                    "continued_units": [
                        build_continued_unit(1, {"verified": False})
                    ],
                }
            ),
        )
    assert unv_err.value.code == "unverified_continuation_unit"

    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    ctx, _, _ = build_intervention_context(InterventionReplayExecutor())
    no_cell_cont = thaw_row(
        build_continued_unit(1, {"source_run_id": "run-src-001"})
    )
    del no_cell_cont["source_cell_id"]
    with pytest.raises(ExperimentError) as cc_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-b3-nocell",
                    "bindings": rev_b,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (2,),
                    "continued_units": (freeze_row(no_cell_cont),),
                }
            ),
            ctx,
        )
    assert cc_err.value.code == "cross_cell_continuation_forbidden"

    bad_wid = build_continued_unit(
        1, {"source_run_id": "run-src-001", "work_unit_id": "wu-revise-999"}
    )
    with pytest.raises(ExperimentError) as wid_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-b3-wid",
                    "bindings": rev_b,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (2,),
                    "continued_units": (bad_wid,),
                }
            ),
            ctx,
        )
    assert wid_err.value.code == "parent_mismatch"


async def test_blocker3_executor_provenance_subject_and_type() -> None:
    """Reject executor non-Mapping provenance or mismatched unit subject."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    base_sec = {
        "bindings": rev_b,
        "ordered_inputs": inputs,
        "section_digest": digest,
        "expected_unit_indices": (1, 2),
        "target_unit_indices": (1,),
    }

    async def _wrong_subject(_payload: Row, _ctx: Any) -> Row:
        return freeze_row(
            {
                "unit_status": "succeeded",
                "output_digest": sha256_text("x"),
                "bound_model": "phyto-model-b",
                "tool_calls": 0,
                "provenance": revise_hop_record({"unit_index": 99}),
            }
        )

    bad_ctx, _, _ = build_intervention_context(_wrong_subject)
    with pytest.raises(ExperimentError) as subj_err:
        await replay_stage(
            build_replay_section({**base_sec, "section_id": "sec-b3-subj"}),
            bad_ctx,
        )
    assert subj_err.value.code == "provenance_subject_mismatch"

    async def _non_mapping_prov(_payload: Row, _ctx: Any) -> Row:
        return freeze_row(
            {
                "unit_status": "succeeded",
                "output_digest": sha256_text("y"),
                "bound_model": "phyto-model-b",
                "tool_calls": 0,
                "provenance": "not-a-mapping",
            }
        )

    bad_ctx2, _, _ = build_intervention_context(_non_mapping_prov)
    with pytest.raises(ExperimentError) as typ_err:
        await replay_stage(
            build_replay_section({**base_sec, "section_id": "sec-b3-type"}),
            bad_ctx2,
        )
    assert typ_err.value.code == "invalid_type"


async def test_blocker4_tampered_binding_digest_rejected_pre_budget() -> None:
    """Tampered binding_digest must fail before replay ID or budget touch."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    tampered = tuple(
        (
            freeze_row(
                {**thaw_row(r), "expected_bound_model": "phyto-model-evil"}
            )
            if r["stage_key"] == "revise"
            else r
        )
        for r in rev_b
    )
    inputs, digest = build_ordered_section_inputs((1,), stage_key="revise")
    ex = InterventionReplayExecutor()
    ctx, cell, _ = build_intervention_context(ex)

    with (
        pytest.raises(ExperimentError) as sc_err,
        cell_scope(ctx, cell=cell, intervention_bindings=tampered),
    ):
        pass
    assert sc_err.value.code == "binding_digest_mismatch"

    with pytest.raises(ExperimentError) as rp_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-b4-tamper",
                    "bindings": tampered,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1,),
                    "target_unit_indices": (1,),
                    "budget_id": "rbudget-b4",
                }
            ),
            ctx,
        )
    assert rp_err.value.code == "binding_digest_mismatch"
    assert ex.call_count() == 0


async def test_blocker5_cost_overrun_persistent_and_exploratory_gate() -> None:
    """Enforce max_cost_usd, persistent overrun lock, exploratory, no bool."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")

    async def _costly_exec(payload: Row, _ctx: Any) -> Row:
        u_idx = int(payload["unit_index"])
        return freeze_row(
            {
                "unit_status": "succeeded",
                "output_digest": sha256_text(f"c-{u_idx}"),
                "bound_model": "phyto-model-b",
                "tool_calls": 2,
                "cost_usd": 1.5,
                "provenance": revise_hop_record(
                    {
                        "unit_index": u_idx,
                        "work_unit_id": str(payload["work_unit_id"]),
                    }
                ),
            }
        )

    ctx, _, recorder = build_intervention_context(_costly_exec)
    base_b5 = {
        "bindings": rev_b,
        "ordered_inputs": inputs,
        "section_digest": digest,
        "expected_unit_indices": (1, 2),
        "budget_id": "rbudget-b5",
        "max_unit_executions": 5,
        "max_tool_calls": 1,
    }
    with pytest.raises(ExperimentError) as err:
        await replay_stage(
            build_replay_section(
                {
                    **base_b5,
                    "section_id": "sec-b5-over",
                    "target_unit_indices": (1,),
                }
            ),
            ctx,
        )
    assert err.value.code == "replay_budget_exceeded"

    with pytest.raises(ExperimentError) as err:
        await replay_stage(
            build_replay_section(
                {
                    **base_b5,
                    "section_id": "sec-b5-after",
                    "target_unit_indices": (2,),
                }
            ),
            ctx,
        )
    assert err.value.code == "replay_budget_exhausted"

    with pytest.raises(ExperimentError) as err:
        await replay_stage(
            build_replay_section(
                {
                    **base_b5,
                    "section_id": "sec-b5-cap-conflict",
                    "target_unit_indices": (2,),
                    "max_unit_executions": 9,
                }
            ),
            ctx,
        )
    assert err.value.code == "key_conflict"

    cost_sec = thaw_row(
        build_replay_section(
            {
                **base_b5,
                "section_id": "sec-b5-cost",
                "target_unit_indices": (1,),
                "budget_id": "rbudget-b5-cost",
                "max_tool_calls": 10,
            }
        )
    )
    cost_sec["replay_budget"]["max_cost_usd"] = 1.0
    with pytest.raises(ExperimentError) as err:
        await replay_stage(freeze_row(cost_sec), ctx)
    assert err.value.code == "replay_budget_exceeded"

    exp_ctx, _, _ = build_intervention_context(
        InterventionReplayExecutor(),
        recorder=Recorder(scope_mode="exploratory", allowed_stages=["draft"]),
    )
    with pytest.raises(ExperimentError) as err:
        await replay_stage(
            build_replay_section(
                {
                    **base_b5,
                    "section_id": "sec-b5-exp",
                    "target_unit_indices": (1,),
                    "budget_id": "rbudget-b5-exp",
                }
            ),
            exp_ctx,
        )
    assert err.value.code == "stage_not_authorized"

    with pytest.raises(ExperimentError) as err:
        recorder.replay_store.record_replay(
            freeze_row(
                {
                    "replay_id": "r-bool-delta",
                    "replay_kind": "local_replay",
                    "adds_independent_sample": False,
                    "independent_sample_delta": False,
                }
            )
        )
    assert err.value.code == "replay_cannot_add_sample"


async def test_major1_factor_lock_deploy_drift_and_unknown_family() -> None:
    """Enforce 2x2 factor lock, deployment drift check, and family fail-end."""
    cat_chat = default_stage_catalog("chat")
    with pytest.raises(ExperimentError) as dim_err:
        bind_intervention(
            model_only_cell_spec(
                "cell-m1-dim",
                "chat",
                {
                    "workflow_version": "wf-chat-direct-v1",
                    "swappable_dimensions": ["model", "workflow"],
                },
            ),
            cat_chat,
        )
    assert dim_err.value.code == "factor_conflation"

    with pytest.raises(ExperimentError) as none_err:
        bind_intervention(
            model_only_cell_spec(
                "cell-m1-none",
                "chat",
                {
                    "workflow_version": "wf-chat-direct-v1",
                    "intervention_scope": "none",
                },
            ),
            cat_chat,
        )
    assert none_err.value.code == "factor_conflation"

    cat_v2 = default_stage_catalog("chat", workflow_version="wf-chat-v2")
    with pytest.raises(ExperimentError) as dep_err:
        bind_intervention(
            freeze_row(
                {
                    "cell_id": "cell-m1-dep",
                    "workflow_family": "chat",
                    "workflow_version": "wf-chat-v2",
                    "baseline_workflow_version": "wf-chat-v1",
                    "catalog_version": "cat-v1",
                    "intervention_scope": "whole_chain",
                    "design_role": "workflow_only",
                    "model_profile": "model-profile-a",
                    "baseline_model_profile": "model-profile-a",
                    "bound_model": "phyto-model-a",
                    "baseline_bound_model": "phyto-model-a",
                    "deployment_verified_version": "deploy-new",
                    "baseline_deployment_version": "deploy-old",
                }
            ),
            cat_v2,
        )
    assert dep_err.value.code == "factor_conflation"

    ctx_unk, cell_unk, _ = build_intervention_context(
        InterventionReplayExecutor(),
        {
            "cell_id": "cell-m1-unk",
            "workflow_profile": "custom-unknown-v1",
            "workflow_version": "wf-custom-v1",
            "selected_agent": "mystery",
            "intervention_scope": "full_workflow",
            "stage_key": None,
        },
    )
    with pytest.raises(ExperimentError) as fam_err:
        await run_cell(cell_unk, ctx_unk, intervention_catalog=cat_chat)
    assert fam_err.value.code == "unknown_workflow_family"


async def test_major2_major3_and_minors_clock_roles_and_snapshots() -> None:
    """Verify MAJOR-2 clock/types, MAJOR-3 roles, and MINOR-1/MINOR-2."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1,), stage_key="revise")
    ctx, _, _ = build_intervention_context(InterventionReplayExecutor())

    exp_sec = thaw_row(
        build_replay_section(
            {
                "section_id": "sec-m2-exp",
                "bindings": rev_b,
                "ordered_inputs": inputs,
                "section_digest": digest,
                "expected_unit_indices": (1,),
                "target_unit_indices": (1,),
            }
        )
    )
    exp_sec["usage_authorization"][
        "valid_from_ts"
    ] = "2026-12-18T00:00:00.000Z"
    exp_sec["usage_authorization"]["expires_at"] = "2026-12-19T00:00:00.000Z"
    with pytest.raises(ExperimentError) as err:
        await replay_stage(freeze_row(exp_sec), ctx)
    assert err.value.code == "section_not_authorized"

    str_sec = thaw_row(
        build_replay_section(
            {
                "section_id": "sec-m2-str",
                "bindings": rev_b,
                "ordered_inputs": inputs,
                "section_digest": digest,
                "expected_unit_indices": (1,),
                "target_unit_indices": (1,),
            }
        )
    )
    str_sec["non_target_observations"] = "not-a-list"
    with pytest.raises(ExperimentError) as err:
        await replay_stage(freeze_row(str_sec), ctx)
    assert err.value.code == "invalid_type"

    with pytest.raises(ExperimentError) as err:
        partition_2x2_bindings(cast(Any, (("not-a-mapping",),)))
    assert err.value.code == "invalid_type"

    rev_pairs = {
        (str(r["stage_key"]), str(r["role"]))
        for r in default_stage_catalog("review")
    }
    assert {
        ("revise", "supplementary_retriever"),
        ("revise", "citation_auditor"),
        ("summary", "claim_verifier"),
    }.issubset(rev_pairs)

    minor1 = evaluate_effective_change_scope(
        rev_b,
        freeze_row(
            {
                "expected_units": {"revise": [1]},
                "observations": [revise_hop_record({"unit_status": "failed"})],
            }
        ),
    )
    assert not minor1.stage_complete and minor1.reentry_complete

    in2, dig2 = build_ordered_section_inputs((1, 2), stage_key="revise")
    first = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-min2-run",
                "bindings": rev_b,
                "ordered_inputs": in2,
                "section_digest": dig2,
                "expected_unit_indices": (1, 2),
                "target_unit_indices": (1,),
                "budget_id": "rbudget-min2",
                "max_unit_executions": 5,
            }
        ),
        ctx,
    )
    assert first["replay_budget"]["units_debited"] == 1
    cont_only = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-min2-cont",
                "bindings": rev_b,
                "ordered_inputs": in2,
                "section_digest": dig2,
                "expected_unit_indices": (1, 2),
                "target_unit_indices": (),
                "continued_units": (
                    build_continued_unit(1, {"source_run_id": "run-src-001"}),
                    build_continued_unit(2, {"source_run_id": "run-src-001"}),
                ),
                "budget_id": "rbudget-min2",
                "max_unit_executions": 5,
            }
        ),
        ctx,
    )
    assert cont_only.local_observed and cont_only.stage_complete
    assert cont_only["replay_budget"]["units_debited"] == 1


def _whole_chain_no_deploy_bindings() -> Any:
    """Bind whole-chain review without expected_deployment_version."""
    spec = thaw_row(
        model_only_cell_spec(
            "cell-rev-wc-r2",
            "review",
            {"workflow_version": "wf-review-deep-v1"},
        )
    )
    spec.pop("deployment_verified_version", None)
    spec.pop("baseline_deployment_version", None)
    return bind_intervention(freeze_row(spec), default_stage_catalog("review"))


async def test_major_r2_1_path_a_whole_chain_downstream_model_miss() -> None:
    """Whole-chain targeted downstream stage running baseline blocks prop."""
    wc_b = _whole_chain_no_deploy_bindings()
    old_c, new_c = sha256_text("wc-old-a"), sha256_text("wc-new-a")
    rules = sha256_text("wc-rules-a")
    ds_in, ds_dig = build_ordered_section_inputs((1,), stage_key="revise")
    ctx_base, _, _ = build_intervention_context(
        InterventionReplayExecutor(
            ReplayExecConfig(
                bound_model="phyto-model-a",
                node_name="revised_worker_node",
                overrides={
                    "downstream_input_override": new_c,
                    "downstream_rules_override": rules,
                },
            )
        ),
        {"cell_id": "cell-rev-wc-r2", "intervention_scope": "full_workflow"},
    )
    res = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-r2-path-a",
                "section_kind": "independent",
                "replay_kind": "downstream_replay",
                "target_stage_key": "revise",
                "cell_id": "cell-rev-wc-r2",
                "bindings": wc_b,
                "ordered_inputs": ds_in,
                "section_digest": ds_dig,
                "expected_unit_indices": (1,),
                "target_unit_indices": (1,),
                "downstream_spec": downstream_spec_payload(
                    old_c, new_c, rules
                ),
            }
        ),
        ctx_base,
    )
    assert res.local_observed and not res.propagated
    assert "target_model_not_swapped" in res.effective_scope.reasons


async def test_major_r2_1_path_b_downstream_reentry_miss() -> None:
    """Downstream replay with re-entry reverting to baseline blocks prop."""
    wc_b = _whole_chain_no_deploy_bindings()
    old_c, new_c = sha256_text("wc-old-b"), sha256_text("wc-new-b")
    rules = sha256_text("wc-rules-b")
    ds_in, ds_dig = build_ordered_section_inputs((1,), stage_key="revise")
    ctx_ok, _, _ = build_intervention_context(
        InterventionReplayExecutor(
            ReplayExecConfig(
                bound_model="phyto-model-b",
                node_name="revised_worker_node",
                overrides={
                    "downstream_input_override": new_c,
                    "downstream_rules_override": rules,
                },
            )
        ),
        {"cell_id": "cell-rev-wc-r2", "intervention_scope": "full_workflow"},
    )
    reentry_revert = revise_hop_record(
        {
            "bound_model": "phyto-model-a",
            "model_profile": "model-profile-a",
            "deployment_version": "deploy-a-2026.12",
            "stage_entry_seq": 2,
            "stage_id": "st-rev-reentry-2",
        }
    )
    res = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-r2-path-b",
                "section_kind": "independent",
                "replay_kind": "downstream_replay",
                "target_stage_key": "revise",
                "cell_id": "cell-rev-wc-r2",
                "bindings": wc_b,
                "ordered_inputs": ds_in,
                "section_digest": ds_dig,
                "expected_unit_indices": (1,),
                "target_unit_indices": (1,),
                "reentry_observations": (reentry_revert,),
                "downstream_spec": downstream_spec_payload(
                    old_c, new_c, rules
                ),
            }
        ),
        ctx_ok,
    )
    assert res.local_observed and not res.propagated
    assert not res.effective_scope.reentry_complete


def test_minor_r2_1_continued_unknown_role_rejected() -> None:
    """Explicit unknown role on continued_units fails closed."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    bad_cont = thaw_row(build_continued_unit(1))
    bad_cont["role"] = "ghost_role"
    with pytest.raises(ExperimentError) as err:
        evaluate_effective_change_scope(
            rev_b,
            freeze_row(
                {
                    "expected_units": {"revise": [1]},
                    "continued_units": [bad_cont],
                }
            ),
        )
    assert err.value.code == "unknown_role"


async def test_minor_r2_2_executor_non_bool_sample_flag_rejected() -> None:
    """Non-bool adds_independent_sample=1 from executor fails closed."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1,), stage_key="revise")

    async def _bad_flag_exec(payload: Row, _ctx: Any) -> Row:
        return freeze_row(
            {
                "unit_status": "succeeded",
                "output_digest": sha256_text("f"),
                "bound_model": "phyto-model-b",
                "tool_calls": 0,
                "adds_independent_sample": 1,
                "provenance": revise_hop_record(
                    {"work_unit_id": str(payload["work_unit_id"])}
                ),
            }
        )

    ctx, _, _ = build_intervention_context(_bad_flag_exec)
    with pytest.raises(ExperimentError) as err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-r2-flag",
                    "bindings": rev_b,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1,),
                    "target_unit_indices": (1,),
                }
            ),
            ctx,
        )
    assert err.value.code == "invalid_type"


def test_minor_r2_3_branch_bool_unit_index_and_entry_seq_rejected() -> None:
    """Reject bool True masquerading as int 1 in branch hop fields."""
    rev_b = review_single_stage_bindings(stage_key="revise")
    bool_uidx = thaw_row(revise_hop_record())
    bool_uidx["branch"]["unit_index"] = True
    v1 = verify_provenance_chain(freeze_row(bool_uidx), rev_b)
    assert not v1["verified"] and "branch_unit_index_mismatch" in v1["breaks"]

    bool_seq = thaw_row(revise_hop_record())
    bool_seq["branch"]["stage_entry_seq"] = True
    v2 = verify_provenance_chain(freeze_row(bool_seq), rev_b)
    assert not v2["verified"] and "branch_entry_seq_mismatch" in v2["breaks"]
