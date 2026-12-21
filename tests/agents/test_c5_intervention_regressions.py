# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Regression and adversarial tests for C5 Task 17 intervention/replay."""

from __future__ import annotations

from typing import Any

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.experiments import (
    ExperimentError,
    bind_intervention,
    cell_scope,
    default_stage_catalog,
    evaluate_effective_change_scope,
    partition_2x2_bindings,
    replay_stage,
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
    sha256_text,
)

pytestmark = pytest.mark.agent


def _assert_err(fn: Any, expected_code: str) -> None:
    """Assert synchronous callable ``fn`` raises exact ``ExperimentError``."""
    with pytest.raises(ExperimentError) as exc_info:
        fn()
    assert exc_info.value.code == expected_code


def test_catalog_versioning_non_coupling_and_validation_traps() -> None:
    """Reject bad catalogs, non-swappable targets, coupling, and NaN/bool."""
    assert len(default_stage_catalog()) >= 20
    _assert_err(
        lambda: default_stage_catalog(workflow_version="wf-x"), "invalid_value"
    )
    _assert_err(
        lambda: default_stage_catalog("unknown_agent"),
        "unknown_workflow_family",
    )

    data_cat = default_stage_catalog("data")
    base_data = thaw_row(
        model_only_cell_spec(
            "cell-data-wc-1",
            "data",
            {
                "workflow_profile": "data-rewrite-v1",
                "workflow_version": "wf-data-rewrite-v1",
            },
        )
    )
    by_stage = {
        str(r["stage_key"]): r
        for r in bind_intervention(freeze_row(base_data), data_cat)
    }
    assert by_stage["rewrite"]["expected_action"] == "swap_model"
    assert by_stage["nl2sql"]["expected_action"] == "isolated_external"
    assert by_stage["external_rerank"]["expected_action"] == "isolated_rerank"

    ext_cell = {
        **base_data,
        "intervention_scope": "external_nl2sql",
        "design_role": "baseline",
        "model_profile": "model-profile-a",
        "bound_model": "phyto-model-a",
        "external_nl2sql_version": "nl2sql-v2",
    }
    ext_bound = {
        str(r["stage_key"]): r
        for r in bind_intervention(freeze_row(ext_cell), data_cat)
    }
    assert ext_bound["nl2sql"]["targeted"] is True
    assert ext_bound["nl2sql"]["expected_action"] == "external_service_only"
    assert ext_bound["rewrite"]["targeted"] is False

    bad_overrides: tuple[tuple[dict[str, Any], str], ...] = (
        ({"catalog_version": "cat-v999"}, "catalog_version_mismatch"),
        (
            {"intervention_scope": "single_stage", "stage_key": "nl2sql"},
            "implicit_coupling_forbidden",
        ),
        (
            {"intervention_scope": "single_stage", "stage_key": "prepare"},
            "stage_not_swappable",
        ),
        (
            {"intervention_scope": "single_stage", "stage_key": "missing_st"},
            "unknown_stage",
        ),
        ({"couple_external_services": True}, "implicit_coupling_forbidden"),
        ({"couple_routing": True}, "implicit_coupling_forbidden"),
        ({"couple_rerank": True}, "implicit_coupling_forbidden"),
        ({"coupled_changes": ["rerank"]}, "implicit_coupling_forbidden"),
        (
            {"external_nl2sql_version": "nl2sql-v2"},
            "implicit_coupling_forbidden",
        ),
    )
    for ov, code in bad_overrides:
        _assert_err(
            lambda o=ov: bind_intervention(
                freeze_row({**base_data, **o}), data_cat
            ),
            code,
        )


def test_catalog_entry_malformed_and_partition_rejections() -> None:
    """Reject bool-as-int, duplicate/mixed catalog, score keys, bad 2x2."""
    data_cat = default_stage_catalog("data")
    cell = freeze_row(
        {
            "cell_id": "cell-mal-1",
            "workflow_family": "data",
            "workflow_version": "wf-data-rewrite-v1",
            "catalog_version": "cat-v1",
            "intervention_scope": "none",
            "model_profile": "model-profile-a",
            "bound_model": "phyto-model-a",
        }
    )
    _assert_err(lambda: bind_intervention(cell, ()), "empty_catalog")
    bad_order = {**thaw_row(data_cat[0]), "stage_order": True}
    _assert_err(
        lambda: bind_intervention(cell, (freeze_row(bad_order),)),
        "invalid_type",
    )
    _assert_err(
        lambda: bind_intervention(cell, (data_cat[0], data_cat[0])),
        "duplicate_catalog_entry",
    )
    mixed = {**thaw_row(data_cat[1]), "catalog_version": "cat-v2"}
    _assert_err(
        lambda: bind_intervention(cell, (data_cat[0], freeze_row(mixed))),
        "catalog_version_mismatch",
    )
    coupled_entry = freeze_row(
        {
            "catalog_version": "cat-v1",
            "workflow_family": "data",
            "workflow_version": "wf-data-rewrite-v1",
            "stage_key": "nl2sql",
            "stage_order": 4,
            "node_name": "nl2sql_service_node",
            "role": "nl2sql_service",
            "component_kind": "external_service",
            "swappable_dimensions": ["model"],
            "coupled_external_services": ["nl2sql_service"],
        }
    )
    _assert_err(
        lambda: bind_intervention(cell, (coupled_entry,)),
        "implicit_coupling_forbidden",
    )
    for extra, code in (
        ({"final_score": 1.0}, "score_based_selection_forbidden"),
        ({"api_key": "secret"}, "forbidden_override"),
        ({"intervention_scope": "single_stage"}, "stage_key_required"),
        (
            {"intervention_scope": "whole_chain", "stage_key": "rewrite"},
            "stage_key_forbidden",
        ),
    ):
        _assert_err(
            lambda ex=extra: bind_intervention(
                freeze_row({**thaw_row(cell), **ex}), data_cat
            ),
            code,
        )
    _assert_err(
        lambda: bind_intervention(
            freeze_row(
                {
                    "cell_id": "cell-nobase",
                    "workflow_family": "data",
                    "workflow_version": "wf-data-rewrite-v1",
                    "catalog_version": "cat-v1",
                    "intervention_scope": "single_stage",
                    "stage_key": "rewrite",
                    "design_role": "model_only",
                    "model_profile": "model-profile-b",
                    "bound_model": "phyto-model-b",
                }
            ),
            data_cat,
        ),
        "missing_field",
    )
    b_one = bind_intervention(cell, data_cat)
    _assert_err(lambda: partition_2x2_bindings(()), "invalid_type")
    _assert_err(
        lambda: partition_2x2_bindings((b_one, b_one)), "duplicate_cell_id"
    )


def test_provenance_coupling_and_scope_edge_cases() -> None:
    """Catch Chat retrieval, rerank coupling, bad flags, and scope checks."""
    chat_b = bind_intervention(
        model_only_cell_spec(
            "cell-chat-c",
            "chat",
            {"workflow_version": "wf-chat-direct-v1"},
        ),
        default_stage_catalog("chat"),
    )
    chat_ret_obs = build_provenance_hop_record(
        {
            "workflow_family": "chat",
            "stage_key": "generate",
            "node_name": "generate_node",
            "role": "generator",
            "bound_model": "phyto-model-b",
            "workflow_version": "wf-chat-direct-v1",
            "retrieval_calls": 1,
            "routing_changed": True,
            "external_service_changed": True,
            "rerank_changed": True,
            "coupled_overrides": ["external_rerank"],
        }
    )
    v_chat = verify_provenance_chain(chat_ret_obs, chat_b)
    assert not v_chat["verified"]
    for code in (
        "unexpected_retrieval_coupling",
        "routing_coupling_violation",
        "external_service_coupling_violation",
        "rerank_coupling_violation",
        "wrapper_coupled_override",
    ):
        assert code in v_chat["breaks"]

    bad_skip = build_provenance_hop_record(
        {
            "workflow_family": "chat",
            "stage_key": "generate",
            "node_name": "generate_node",
            "role": "generator",
            "bound_model": "phyto-model-b",
            "workflow_version": "wf-chat-direct-v1",
            "unit_status": "skipped",
            "execution_occurred": True,
        }
    )
    assert (
        "non_executed_status_conflict"
        in verify_provenance_chain(bad_skip, chat_b)["breaks"]
    )
    unreg = freeze_row({"stage_key": "mystery_stage", "unit_status": "failed"})
    assert (
        "unregistered_stage_observation"
        in verify_provenance_chain(unreg, chat_b)["breaks"]
    )
    ok_chat = build_provenance_hop_record(
        {
            "workflow_family": "chat",
            "stage_key": "generate",
            "node_name": "generate_node",
            "role": "generator",
            "bound_model": "phyto-model-b",
            "workflow_version": "wf-chat-direct-v1",
        }
    )
    sc = evaluate_effective_change_scope(
        chat_b, freeze_row({"observations": [ok_chat]})
    )
    assert sc.whole_chain_complete and sc.attributable
    assert sc.provenance_verified and sc["single_factor_attributable"] is True
    assert len(sc) > 5 and "stage_complete" in list(sc)
    assert sc.to_row()["stage_complete"] is True


async def test_section_integrity_authorization_and_score_blind() -> None:
    """Reject tampered digest, bad order, unauthorized, and score-selected."""
    bindings = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    executor = InterventionReplayExecutor()
    ctx, _, _ = build_intervention_context(executor)
    base_sec = thaw_row(
        build_replay_section(
            {
                "section_id": "sec-sec-1",
                "section_kind": "baseline",
                "replay_kind": "local_replay",
                "bindings": bindings,
                "ordered_inputs": inputs,
                "section_digest": digest,
                "expected_unit_indices": (1, 2),
                "target_unit_indices": (1, 2),
            }
        )
    )
    mutations: tuple[tuple[str, Any], ...] = (
        (
            "section_digest_mismatch",
            lambda d: d.update(section_digest="0" * 64),
        ),
        (
            "section_order_mismatch",
            lambda d: d.update(
                ordered_inputs=list(reversed(d["ordered_inputs"]))
            ),
        ),
        (
            "section_not_authorized",
            lambda d: d["usage_authorization"].update(authorized=False),
        ),
        (
            "section_usage_forbidden",
            lambda d: d["usage_authorization"].update(allowed_stages=["plan"]),
        ),
        (
            "section_usage_forbidden",
            lambda d: d["usage_authorization"].update(
                allowed_replay_kinds=["downstream_replay"]
            ),
        ),
        (
            "section_usage_forbidden",
            lambda d: d["usage_authorization"].update(
                allowed_arms=["arm-other"]
            ),
        ),
        (
            "invalid_validity_window",
            lambda d: d["usage_authorization"].update(
                valid_from_ts="2026-12-20T00:00:00.000Z",
                expires_at="2026-12-19T00:00:00.000Z",
            ),
        ),
        (
            "section_source_mismatch",
            lambda d: d["source_chain"].update(source_stratum="candidate"),
        ),
        (
            "missing_field",
            lambda d: d["source_chain"].update(source_cell_id=None),
        ),
        (
            "score_based_section_selection",
            lambda d: d.update(final_score=0.99),
        ),
        (
            "score_based_section_selection",
            lambda d: d["usage_authorization"].update(
                selected_before_scoring=False
            ),
        ),
        (
            "score_based_section_selection",
            lambda d: d["usage_authorization"].update(
                selection_rule="pick_best_score"
            ),
        ),
        (
            "score_based_section_selection",
            lambda d: d.update(verdicts=["win"]),
        ),
        (
            "replay_cannot_add_sample",
            lambda d: d.update(adds_independent_sample=True),
        ),
    )
    for expected_code, mutate in mutations:
        bad = thaw_row(base_sec)
        mutate(bad)
        with pytest.raises(ExperimentError) as exc_info:
            await replay_stage(freeze_row(bad), ctx)
        assert exc_info.value.code == expected_code
    assert executor.call_count() == 0


async def test_replay_section_parser_boundary_rejections() -> None:
    """Exercise parser boundary checks for inputs, budgets, and executors."""
    bindings = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    executor = InterventionReplayExecutor()
    ctx, _, _ = build_intervention_context(executor)
    base_sec = thaw_row(
        build_replay_section(
            {
                "section_id": "sec-parse-1",
                "bindings": bindings,
                "ordered_inputs": inputs,
                "section_digest": digest,
                "expected_unit_indices": (1, 2),
                "target_unit_indices": (1,),
            }
        )
    )
    bad_cases: tuple[tuple[str, Any], ...] = (
        ("empty_section_inputs", lambda d: d.update(ordered_inputs=[])),
        (
            "unverified_section_input",
            lambda d: d["ordered_inputs"][0].update(verified=False),
        ),
        (
            "duplicate_key",
            lambda d: d["ordered_inputs"][1].update(unit_index=1),
        ),
        ("invalid_value", lambda d: d.update(section_kind="other")),
        ("invalid_value", lambda d: d.update(replay_kind="other")),
        ("empty_bindings", lambda d: d.update(bindings=[])),
        ("unknown_stage", lambda d: d.update(target_stage_key="no_stage")),
        (
            "shared_budget_forbidden",
            lambda d: d["replay_budget"].update(independent_of_source=False),
        ),
        (
            "invalid_value",
            lambda d: d["replay_budget"].update(max_cost_usd=-1.0),
        ),
        (
            "unexpected_field",
            lambda d: d.update(downstream_spec={"k": "v"}),
        ),
        (
            "missing_field",
            lambda d: (
                d.update(replay_kind="downstream_replay"),
                d["usage_authorization"].update(
                    allowed_replay_kinds=["downstream_replay"]
                ),
            ),
        ),
        (
            "unknown_unit_index",
            lambda d: d.update(target_unit_indices=[99]),
        ),
        (
            "duplicate_key",
            lambda d: d.update(expected_unit_indices=[1, 1]),
        ),
        ("invalid_type", lambda d: d.update(source_chain="bad")),
        ("invalid_type", lambda d: d.update(usage_authorization="bad")),
        ("invalid_type", lambda d: d.update(replay_budget="bad")),
        ("invalid_type", lambda d: d.update(continued_units="bad")),
    )
    for expected_code, mutate in bad_cases:
        bad = thaw_row(base_sec)
        mutate(bad)
        with pytest.raises(ExperimentError) as exc_info:
            await replay_stage(freeze_row(bad), ctx)
        assert exc_info.value.code == expected_code

    # Executor attempting to forge observation_mode or add independent sample
    for ov, code in (
        ({"observation_mode": "observed"}, "forbidden_override"),
        ({"adds_independent_sample": True}, "replay_cannot_add_sample"),
    ):
        bad_ex = InterventionReplayExecutor(ReplayExecConfig(overrides=ov))
        bad_ctx, _, _ = build_intervention_context(bad_ex)
        with pytest.raises(ExperimentError) as exc_info:
            await replay_stage(freeze_row(base_sec), bad_ctx)
        assert exc_info.value.code == code


async def test_continuation_rejects_cross_run_unverified_and_splice() -> None:
    """Continue ONLY verified same-source units matching target config."""
    bindings = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    executor = InterventionReplayExecutor()
    ctx, _, _ = build_intervention_context(executor)

    def _sec(
        cont_rows: tuple[Row, ...], targets: tuple[int, ...] = (2,)
    ) -> Row:
        return build_replay_section(
            {
                "section_id": "sec-cont-neg",
                "bindings": bindings,
                "ordered_inputs": inputs,
                "section_digest": digest,
                "source_run_id": "run-src-A",
                "expected_unit_indices": (1, 2),
                "target_unit_indices": targets,
                "continued_units": cont_rows,
            }
        )

    cases: tuple[tuple[Row, str], ...] = (
        (
            _sec((build_continued_unit(1, {"source_run_id": "run-src-B"}),)),
            "cross_run_continuation_forbidden",
        ),
        (
            _sec(
                (
                    build_continued_unit(
                        1,
                        {
                            "source_run_id": "run-src-A",
                            "source_cell_id": "cell-other",
                        },
                    ),
                )
            ),
            "cross_cell_continuation_forbidden",
        ),
        (
            _sec(
                (
                    build_continued_unit(
                        1, {"source_run_id": "run-src-A", "verified": False}
                    ),
                )
            ),
            "unverified_continuation_unit",
        ),
        (
            _sec(
                (
                    build_continued_unit(
                        1,
                        {
                            "source_run_id": "run-src-A",
                            "bound_model": "phyto-model-a",
                        },
                    ),
                )
            ),
            "continuation_config_mismatch",
        ),
        (
            _sec(
                (
                    build_continued_unit(
                        1,
                        {
                            "source_run_id": "run-src-A",
                            "unit_status": "substituted",
                        },
                    ),
                )
            ),
            "invalid_continuation_status",
        ),
        (
            _sec(
                (build_continued_unit(1, {"source_run_id": "run-src-A"}),),
                targets=(1, 2),
            ),
            "continuation_overlap_forbidden",
        ),
        (
            _sec(
                (
                    freeze_row(
                        {
                            **thaw_row(
                                build_continued_unit(
                                    1, {"source_run_id": "run-src-A"}
                                )
                            ),
                            "expected_output_digest": "0" * 64,
                        }
                    ),
                )
            ),
            "continuation_digest_mismatch",
        ),
        (
            _sec(
                (
                    build_continued_unit(
                        1, {"source_run_id": "run-src-A", "stage_key": "draft"}
                    ),
                )
            ),
            "parent_mismatch",
        ),
    )
    for bad_sec, code in cases:
        with pytest.raises(ExperimentError) as exc_info:
            await replay_stage(bad_sec, ctx)
        assert exc_info.value.code == code
    assert executor.call_count() == 0


async def test_budget_and_derived_id_separation() -> None:
    """Enforce independent replay budgets, derived IDs, and local bucket."""
    bindings = review_single_stage_bindings(stage_key="revise")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    executor = InterventionReplayExecutor(
        ReplayExecConfig(tool_calls_per_unit=1)
    )
    ctx, cell, recorder = build_intervention_context(executor)

    with pytest.raises(ExperimentError) as sh_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-shared",
                    "bindings": bindings,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (1,),
                    "budget_id": "src-budget-main",
                }
            ),
            ctx,
        )
    assert sh_err.value.code == "shared_budget_forbidden"
    assert executor.call_count() == 0

    with pytest.raises(ExperimentError) as low_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-low",
                    "bindings": bindings,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (1, 2),
                    "budget_id": "rbudget-cap1",
                    "max_unit_executions": 1,
                    "max_tool_calls": 5,
                }
            ),
            ctx,
        )
    assert low_err.value.code == "replay_budget_exhausted"
    assert executor.call_count() == 1

    with pytest.raises(ExperimentError) as tool_err:
        await replay_stage(
            build_replay_section(
                {
                    "section_id": "sec-tool0",
                    "bindings": bindings,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (1,),
                    "budget_id": "rbudget-tool0",
                    "max_unit_executions": 2,
                    "max_tool_calls": 0,
                }
            ),
            ctx,
        )
    assert tool_err.value.code == "replay_budget_exceeded"

    loc_res = await replay_stage(
        build_replay_section(
            {
                "section_id": "sec-sep-local",
                "bindings": bindings,
                "ordered_inputs": inputs,
                "section_digest": digest,
                "source_run_id": "run-src-sep",
                "expected_unit_indices": (1, 2),
                "target_unit_indices": (1, 2),
                "budget_id": "rbudget-sep-loc",
            }
        ),
        ctx,
    )
    assert loc_res.derived_run_id != "run-src-sep"
    assert loc_res.derived_cell_id != "cell-rev-cand-1"
    assert loc_res.run_role == "stage_replay"
    assert loc_res["artifact_bucket"] == "local_replay"
    assert len(loc_res["local_artifacts"]) == 2
    assert loc_res["downstream_artifacts"] == ()
    assert len(loc_res) > 10 and "replay_id" in list(loc_res)
    assert loc_res.to_row()["replay_kind"] == "local_replay"
    assert loc_res.effective_scope.stage_complete is True

    bad_cell_b = tuple(
        freeze_row({**thaw_row(r), "cell_id": "cell-other"}) for r in bindings
    )
    with (
        pytest.raises(ExperimentError) as sc_err,
        cell_scope(ctx, cell=cell, intervention_bindings=bad_cell_b),
    ):
        pass
    assert sc_err.value.code == "parent_mismatch"
    assert len(recorder.stage_replays(replay_kind="local_replay")) == 1
    assert len(recorder.records("scenarios")) == 0


async def test_downstream_propagation_failure_modes_and_store_guards() -> None:
    """Verify every downstream non-propagation reason and store guards."""
    crit_bindings = review_single_stage_bindings(stage_key="critique")
    inputs, digest = build_ordered_section_inputs((1, 2), stage_key="revise")
    _, _, recorder = build_intervention_context(InterventionReplayExecutor())
    old_c = sha256_text("c-old")
    new_c = sha256_text("c-new")
    rules = sha256_text("rules-v1")
    ds_modes: tuple[tuple[str, dict[str, Any], dict[str, Any], str], ...] = (
        (
            "rules",
            {"downstream_rules_override": sha256_text("rules-v2")},
            {},
            "rules_drift",
        ),
        ("noreex", {"downstream_reexecuted": False}, {}, "not_reexecuted"),
        ("dropwit", {"drop_witness": True}, {}, "provenance_unverified"),
        (
            "unchanged",
            {"downstream_input_override": old_c},
            {"new_upstream_output_digest": old_c},
            "upstream_output_unchanged",
        ),
        ("unobs", {}, {"local_output_observed": False}, "local_not_observed"),
        (
            "mismatch",
            {"downstream_input_override": sha256_text("unrelated")},
            {},
            "upstream_input_mismatch",
        ),
        (
            "failed",
            {"unit_status_override": {1: "failed"}},
            {},
            "downstream_failed",
        ),
    )
    for tag, ex_ov, ds_ov, expected_status in ds_modes:
        ds_ctx, _, _ = build_intervention_context(
            InterventionReplayExecutor(
                ReplayExecConfig(bound_model="phyto-model-a", overrides=ex_ov)
            ),
            {"stage_key": "critique"},
            recorder=recorder,
        )
        res = await replay_stage(
            build_replay_section(
                {
                    "section_id": f"sec-ds-{tag}",
                    "section_kind": "candidate",
                    "replay_kind": "downstream_replay",
                    "bindings": crit_bindings,
                    "ordered_inputs": inputs,
                    "section_digest": digest,
                    "source_run_id": "run-src-sep",
                    "expected_unit_indices": (1, 2),
                    "target_unit_indices": (1,),
                    "budget_id": f"rbudget-ds-{tag}",
                    "downstream_spec": downstream_spec_payload(
                        old_c, new_c, rules, ds_ov
                    ),
                }
            ),
            ds_ctx,
        )
        assert not res.propagated and res.propagation_status == expected_status
        assert res["local_artifacts"] == ()
        assert len(res["downstream_artifacts"]) == 1

    assert len(recorder.stage_replays(replay_kind="downstream_replay")) == 7
    assert len(recorder.stage_replays(cell_id="cell-rev-cand-1")) == 7
    assert (
        recorder.record_intervention_bindings(crit_bindings) == crit_bindings
    )
    assert (
        recorder.record_intervention_bindings(crit_bindings) == crit_bindings
    )
    conflict_b = tuple(
        freeze_row({**thaw_row(r), "design_role": "baseline"})
        for r in crit_bindings
    )
    _assert_err(
        lambda: recorder.record_intervention_bindings(conflict_b),
        "key_conflict",
    )
    assert len(recorder.intervention_bindings()) == len(crit_bindings)
    _assert_err(
        lambda: recorder.stage_replays(replay_kind="bogus"), "invalid_value"
    )
    _assert_err(
        lambda: recorder.replay_store.record_replay(
            freeze_row(
                {
                    "replay_id": "r-bad",
                    "replay_kind": "local_replay",
                    "adds_independent_sample": True,
                    "independent_sample_delta": 1,
                }
            )
        ),
        "replay_cannot_add_sample",
    )
