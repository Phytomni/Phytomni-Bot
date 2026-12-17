# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for controlled 2x2 model x workflow matrix runner and attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest
from scripts.run_model_workflow_matrix import (
    CellObservation,
    CellObservationOverrides,
    MatrixCellContext,
    MatrixQuestion,
    MatrixRunOptions,
    group_matrix_records,
    main,
    run_matrix,
)

from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.agents.shared.options import (
    build_chat_kwargs,
    reject_chat_provider_overrides,
)
from mcp_server_phytomni.agents.shared.profiles import (
    DEFAULT_PROFILE_REGISTRY,
    ModelGenerationConfig,
    ModelProfile,
    ProfileRegistry,
    WorkflowGraphOptions,
    WorkflowProfile,
    WorkflowRetrievalPolicy,
    current_evaluation_profile,
    evaluation_profile_scope,
)
from mcp_server_phytomni.config.defaults import ChatConfig, KnowledgeConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.mcp.handler_support import (
    chat_kwargs,
    retrieve_kwargs,
)

pytestmark = pytest.mark.unit


def _write_matrix_manifest(tmp_path: Path) -> Path:
    manifest = tmp_path / "matrix_manifest.json"
    services = {
        "phyto-llm-primary": {
            "build_version": "2026.12.10",
            "deployment_digest": "deploy-digest-a-2026.12",
        },
        "phyto-llm-secondary": {
            "build_version": "2026.12.11",
            "deployment_digest": "deploy-digest-b-2026.12",
        },
    }
    manifest.write_text(
        json.dumps({"services": services}),
        encoding="utf-8",
    )
    return manifest


def test_two_models_by_two_workflows(tmp_path: Path) -> None:
    """2x2 matrix emits 4 distinct cell identities and preserves invariants."""
    manifest = _write_matrix_manifest(tmp_path)
    questions = [
        MatrixQuestion(
            question_id="q-rice-001",
            item_id="eval-item-001",
            prompt="Summarize Os01g0100100 evidence in rice.",
        )
    ]

    result = run_matrix(
        model_profiles=("model-profile-a", "model-profile-b"),
        workflow_profiles=("knowledge-hybrid-v1", "chat-direct-v1"),
        questions=questions,
        options=MatrixRunOptions(
            seed=42,
            budget=10,
            replicate_id="rep-1",
            manifest_path=str(manifest),
        ),
    )

    records = result["records"]
    assert len(records) == 4
    assert result["summary"]["total_cells"] == 4
    assert result["summary"]["attributable_cells"] == 4
    assert result["summary"]["non_attributable_cells"] == 0
    assert result["summary"]["distinct_effective_groups"] == 4

    assert len({rec["cache_identity"] for rec in records}) == 4
    assert len({rec["dedup_identity"] for rec in records}) == 4
    assert len({rec["effective_config_id"] for rec in records}) == 4

    by_cell = {
        (rec["model_profile"], rec["workflow_profile"]): rec for rec in records
    }
    a_know = by_cell[("model-profile-a", "knowledge-hybrid-v1")]
    b_know = by_cell[("model-profile-b", "knowledge-hybrid-v1")]
    a_chat = by_cell[("model-profile-a", "chat-direct-v1")]
    b_chat = by_cell[("model-profile-b", "chat-direct-v1")]

    # Changing only model_profile preserves workflow_signature.
    assert a_know["workflow_signature"] == b_know["workflow_signature"]
    assert a_chat["workflow_signature"] == b_chat["workflow_signature"]
    assert a_know["workflow_signature"] != a_chat["workflow_signature"]

    # Changing only workflow_profile preserves model deployment identity.
    assert a_know["service_alias"] == a_chat["service_alias"]
    assert (
        a_know["deployment_verified_version"]
        == a_chat["deployment_verified_version"]
    )
    assert a_know["configured_model"] == a_chat["configured_model"]
    assert (
        a_know["upstream_reported_model"] == a_chat["upstream_reported_model"]
    )

    for rec in records:
        assert rec["attributable"] is True
        assert rec["non_attributable_reason"] is None
        assert rec["question_id"] == "q-rice-001"
        assert rec["item_id"] == "eval-item-001"
        assert rec["budget"] == {"max_calls": 10, "used_calls": 1}
        for required_key in (
            "requested_config",
            "effective_config",
            "evidence_mode",
            "model_version",
            "workflow_version",
            "internal_rerank_effective",
            "external_rerank_effective",
            "cache_identity",
            "dedup_identity",
        ):
            assert required_key in rec


def test_matrix_flags_unverified_deployment_and_unknown_upstream(
    tmp_path: Path,
) -> None:
    """Missing manifest, unknown model, or model substitution is flagged."""
    no_manifest = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=MatrixRunOptions(manifest_path=None),
    )
    rec_unverified = no_manifest["records"][0]
    assert rec_unverified["deployment_verified_version"] == "unverified"
    assert rec_unverified["attributable"] is False
    assert (
        rec_unverified["non_attributable_reason"]
        == "deployment_manifest_unavailable"
    )

    manifest = _write_matrix_manifest(tmp_path)
    opts = MatrixRunOptions(manifest_path=str(manifest))

    def unknown_upstream(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="phyto-model-a",
            upstream_reported_model="unknown",
            internal_rerank_effective="enabled",
            external_rerank_effective="enabled",
        )

    res_unknown = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=opts,
        executor=unknown_upstream,
    )
    assert res_unknown["records"][0]["attributable"] is False
    assert (
        res_unknown["records"][0]["non_attributable_reason"]
        == "unknown_upstream_model"
    )

    def mismatched_model(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="unexpected-relay-model",
            upstream_reported_model="phyto-model-a",
            internal_rerank_effective="enabled",
            external_rerank_effective="enabled",
        )

    res_mismatch = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=opts,
        executor=mismatched_model,
    )
    assert res_mismatch["records"][0]["attributable"] is False
    assert (
        res_mismatch["records"][0]["non_attributable_reason"]
        == "effective_model_mismatch"
    )


def test_matrix_flags_unknown_or_degraded_rerank(tmp_path: Path) -> None:
    """Unknown internal rerank or unmet/degraded external rerank is flagged."""
    manifest = _write_matrix_manifest(tmp_path)
    opts = MatrixRunOptions(manifest_path=str(manifest))

    def unknown_internal(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="phyto-model-a",
            upstream_reported_model="phyto-model-a",
            internal_rerank_effective="unknown",
            external_rerank_effective="enabled",
        )

    res_internal = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=opts,
        executor=unknown_internal,
    )
    assert res_internal["records"][0]["attributable"] is False
    assert (
        res_internal["records"][0]["non_attributable_reason"]
        == "unknown_internal_rerank_state"
    )

    def unmet_external(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="phyto-model-a",
            upstream_reported_model="phyto-model-a",
            internal_rerank_effective="enabled",
            external_rerank_effective="unmet_unavailable",
            overrides=CellObservationOverrides(
                rerank_degraded_reason="external_rerank_service_unavailable",
            ),
        )

    res_unmet = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=opts,
        executor=unmet_external,
    )
    assert res_unmet["records"][0]["attributable"] is False
    assert (
        res_unmet["records"][0]["non_attributable_reason"]
        == "external_rerank_unmet"
    )

    registry = ProfileRegistry(
        models=dict(DEFAULT_PROFILE_REGISTRY.models),
        workflows=dict(DEFAULT_PROFILE_REGISTRY.workflows),
    )
    registry.register_workflow(
        WorkflowProfile(
            name="knowledge-auto-v1",
            workflow_version="wf-knowledge-auto-v1",
            graph=WorkflowGraphOptions(
                agent_name="KnowledgeAgent",
                evidence_mode="retrieval_hybrid",
            ),
            retrieval=WorkflowRetrievalPolicy(
                use_retrieval=True,
                internal_rerank_policy=True,
                external_rerank_policy="auto",
            ),
        )
    )

    def degraded_auto(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="phyto-model-a",
            upstream_reported_model="phyto-model-a",
            internal_rerank_effective="enabled",
            external_rerank_effective="degraded_off",
            overrides=CellObservationOverrides(
                rerank_degraded_reason="external_rerank_service_unavailable",
            ),
        )

    res_degraded = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-auto-v1",),
        options=MatrixRunOptions(
            manifest_path=str(manifest), registry=registry
        ),
        executor=degraded_auto,
    )
    assert res_degraded["records"][0]["attributable"] is False
    assert (
        res_degraded["records"][0]["non_attributable_reason"]
        == "external_rerank_degraded"
    )


def test_matrix_flags_cross_group_cache_and_dedup_reuse(
    tmp_path: Path,
) -> None:
    """Cross-group cache or dedup reuse invalidates attribution."""
    manifest = _write_matrix_manifest(tmp_path)
    opts = MatrixRunOptions(manifest_path=str(manifest))

    def shared_cache_executor(ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model=ctx.model_profile.model_id,
            upstream_reported_model=ctx.model_profile.model_id,
            internal_rerank_effective=(
                "enabled"
                if ctx.workflow_profile.internal_rerank_policy
                else "disabled"
            ),
            external_rerank_effective=(
                "enabled" if ctx.workflow_profile.use_retrieval else "disabled"
            ),
            overrides=CellObservationOverrides(
                cache_identity="chat-cache-v2:shared-collision"
            ),
        )

    res_cache = run_matrix(options=opts, executor=shared_cache_executor)
    assert all(not rec["attributable"] for rec in res_cache["records"])
    assert all(
        rec["non_attributable_reason"] == "cross_group_cache_reuse"
        for rec in res_cache["records"]
    )

    def shared_dedup_executor(ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model=ctx.model_profile.model_id,
            upstream_reported_model=ctx.model_profile.model_id,
            internal_rerank_effective=(
                "enabled"
                if ctx.workflow_profile.internal_rerank_policy
                else "disabled"
            ),
            external_rerank_effective=(
                "enabled" if ctx.workflow_profile.use_retrieval else "disabled"
            ),
            overrides=CellObservationOverrides(
                dedup_identity="production-default"
            ),
        )

    res_dedup = run_matrix(options=opts, executor=shared_dedup_executor)
    assert all(not rec["attributable"] for rec in res_dedup["records"])
    assert all(
        rec["non_attributable_reason"] == "non_isolated_dedup_identity"
        for rec in res_dedup["records"]
    )


def test_same_named_requested_configs_different_effective_never_merge() -> (
    None
):
    """Same requested config names with distinct effective configs split."""
    records = [
        {
            "model_profile": "model-profile-a",
            "workflow_profile": "knowledge-hybrid-v1",
            "effective_config_id": "eff-001",
            "effective_config": {"external_rerank_effective": "enabled"},
            "attributable": True,
            "non_attributable_reason": None,
        },
        {
            "model_profile": "model-profile-a",
            "workflow_profile": "knowledge-hybrid-v1",
            "effective_config_id": "eff-002",
            "effective_config": {"external_rerank_effective": "degraded_off"},
            "attributable": False,
            "non_attributable_reason": "external_rerank_degraded",
        },
    ]
    groups = group_matrix_records(records)
    assert len(groups) == 2
    assert {group["effective_config_id"] for group in groups} == {
        "eff-001",
        "eff-002",
    }
    assert all(group["effective_config_drifted"] is True for group in groups)
    assert all(group["group_attributable"] is False for group in groups)


def test_matrix_flags_budget_exceeded_and_execution_failure(
    tmp_path: Path,
) -> None:
    """Budget overrun or failed execution marks cell non-attributable."""
    manifest = _write_matrix_manifest(tmp_path)

    def over_budget(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="phyto-model-a",
            upstream_reported_model="phyto-model-a",
            internal_rerank_effective="enabled",
            external_rerank_effective="enabled",
            used_calls=3,
        )

    res_budget = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=MatrixRunOptions(budget=2, manifest_path=str(manifest)),
        executor=over_budget,
    )
    assert res_budget["records"][0]["attributable"] is False
    assert (
        res_budget["records"][0]["non_attributable_reason"]
        == "budget_exceeded"
    )

    def failed_exec(_ctx: MatrixCellContext) -> CellObservation:
        return CellObservation(
            relay_bound_model="phyto-model-a",
            upstream_reported_model="phyto-model-a",
            internal_rerank_effective="enabled",
            external_rerank_effective="enabled",
            status="failed",
        )

    res_failed = run_matrix(
        model_profiles=("model-profile-a",),
        workflow_profiles=("knowledge-hybrid-v1",),
        options=MatrixRunOptions(manifest_path=str(manifest)),
        executor=failed_exec,
    )
    assert res_failed["records"][0]["attributable"] is False
    assert (
        res_failed["records"][0]["non_attributable_reason"]
        == "execution_failed"
    )


def test_custom_profile_generation_and_retrieve_kwargs_overlays() -> None:
    """Custom profile overrides apply to chat/retrieve kwargs and bypass."""
    registry = ProfileRegistry()
    custom_model = ModelProfile(
        name="custom-m",
        model_id="phyto-custom",
        model_version="v1",
        service_alias="phyto-llm-primary",
        deployment_version="dep-custom",
        generation=ModelGenerationConfig(
            temperature=0.1,
            top_p=0.8,
            max_tokens=512,
            bypass_cache=True,
        ),
    )
    registry.register_model(custom_model)
    cfg = KnowledgeConfig()
    sensitive = SensitiveConfig.load()
    with evaluation_profile_scope(
        model_profile="custom-m",
        workflow_profile="knowledge-hybrid-v1",
        registry=registry,
    ):
        c_kwargs = chat_kwargs(cfg, sensitive)
        r_kwargs = retrieve_kwargs(cfg)
        assert c_kwargs["model"] == "phyto-custom"
        assert c_kwargs["temperature"] == 0.1
        assert c_kwargs["max_tokens"] == 512
        assert c_kwargs["bypass_cache"] is True
        assert r_kwargs["external_rerank_policy"] == "on"
        assert r_kwargs["css_rerank_enable"] is True


async def test_external_caller_cannot_bypass_provider_or_profile_guards() -> (
    None
):
    """HTTP/MCP caller overrides stay blocked and ContextVar always resets."""
    cfg = ChatConfig()
    sensitive = SensitiveConfig.load()

    for field in ("api_key", "base_url", "model_profile", "workflow_profile"):
        with pytest.raises(TypeError):
            reject_chat_provider_overrides({field: "bad"})
        with pytest.raises(TypeError):
            build_chat_kwargs({field: "bad"}, cfg, sensitive)
        with pytest.raises(TypeError):
            getattr(chat_service, "_chat_options")({field: "bad"})
        bad_call: dict[str, Any] = {
            "user": "matrix-caller",
            "stream": False,
            "timeout": 2.5,
            "model": "matrix-test-model",
            "messages": [{"role": "user", "content": "matrix guard"}],
            "temperature": 0.35,
            "top_p": 0.85,
            "frequency_penalty": 0.05,
            "presence_penalty": 0.15,
            "n": 1,
            "max_tokens": 256,
            "response_format": {"type": "json_object"},
            "reasoning_effort": "low",
            field: "bad",
        }
        with pytest.raises(TypeError):
            await chat_service.run_phyto_chat_cached(
                **cast(chat_service.ChatCacheCall, bad_call)
            )

    assert current_evaluation_profile() is None
    with (
        pytest.raises(RuntimeError, match="boom"),
        evaluation_profile_scope(
            model_profile="model-profile-a",
            workflow_profile="knowledge-hybrid-v1",
        ),
    ):
        assert current_evaluation_profile() is not None
        raise RuntimeError("boom")
    assert current_evaluation_profile() is None


def test_matrix_cli_outputs_json_and_jsonl(tmp_path: Path) -> None:
    """CLI emits JSON/JSONL provenance files and fails cleanly on bad args."""
    manifest = _write_matrix_manifest(tmp_path)
    questions_path = tmp_path / "questions.json"
    questions_path.write_text(
        json.dumps(
            {
                "questions": [
                    {
                        "question_id": "q-cli-1",
                        "item_id": "item-cli-1",
                        "prompt": "Explain Os01g0100100 regulation.",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    json_out = tmp_path / "matrix.json"
    rc_json = main(
        [
            "--model-profiles",
            "model-profile-a,model-profile-b",
            "--workflow-profiles",
            "knowledge-hybrid-v1,chat-direct-v1",
            "--questions",
            str(questions_path),
            "--seed",
            "7",
            "--budget",
            "5",
            "--manifest-path",
            str(manifest),
            "--output",
            str(json_out),
        ]
    )
    assert rc_json == 0
    parsed_json = json.loads(json_out.read_text(encoding="utf-8"))
    assert parsed_json["summary"]["total_cells"] == 4
    assert parsed_json["summary"]["attributable_cells"] == 4

    jsonl_out = tmp_path / "matrix.jsonl"
    rc_jsonl = main(
        [
            "--questions",
            str(questions_path),
            "--manifest-path",
            str(manifest),
            "--output",
            str(jsonl_out),
        ]
    )
    assert rc_jsonl == 0
    lines = [
        json.loads(line)
        for line in jsonl_out.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(lines) == 4
    assert all(line["question_id"] == "q-cli-1" for line in lines)

    assert (
        main(["--model-profiles", "nonexistent-profile", "--budget", "5"]) == 2
    )
    assert main(["--budget", "0"]) == 2
