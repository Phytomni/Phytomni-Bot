# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Tests for controlled 2x2 C5 matrix runner and eight-file pack invariants."""

# Migrated 8-group coverage map (legacy JSON/JSONL -> 8-file C5 exchange pack):
# 1. 2x2 model x workflow distinct cell/cache/dedup/config digests & invariants
# 2. Unverified deployment, unknown upstream model, and model mismatch flagging
# 3. Unknown internal rerank and unmet/degraded external rerank + events
# 4. Cross-group cache/dedup reuse and non-isolated production-default dedup
# 5. Same-named requested configs with distinct effective digests never merge
# 6. Budget overrun (budget_violation) and execution failure retention
# 7. Server-owned ProfileRegistry chat/retrieve kwargs overlays
# 8. Caller override guards + official 8-file CLI & negative exit codes

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import pytest
from scripts.run_model_workflow_matrix import (
    build_matrix_profiles,
    default_synthetic_matrix_executor,
    execute_matrix_pack,
    main,
)
from tests.support.c5_cases import (
    SYNTH_CONTRACT_MANIFEST_SHA256,
    SYNTH_PRODUCER_SHA,
    build_projection_bundle,
    load_sealed_pack,
)
from tests.support.c5_matrix_fakes import (
    build_matrix_cli_argv,
    know_hybrid_arm,
    make_matrix_arm,
    make_matrix_projection_body,
    stage_matrix_cli_job,
    two_by_two_arms,
    two_replicate_cells,
    verified_deployment_manifest,
)

from mcp_server_phytomni.agents.chat import service as chat_service
from mcp_server_phytomni.agents.shared.options import (
    build_chat_kwargs,
    reject_chat_provider_overrides,
)
from mcp_server_phytomni.agents.shared.profiles import (
    ModelGenerationConfig,
    ModelProfile,
    ProfileRegistry,
    current_evaluation_profile,
    evaluation_profile_scope,
)
from mcp_server_phytomni.config.defaults import ChatConfig, KnowledgeConfig
from mcp_server_phytomni.config.settings import SensitiveConfig
from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    Pack,
    Row,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import load_strict_json_bytes
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.experiments import (
    RunContext,
    load_witness_directory,
    reconcile_pack_with_witness,
)
from mcp_server_phytomni.mcp.handler_support import (
    chat_kwargs,
    retrieve_kwargs,
)
from mcp_server_phytomni.runtime import agent_registry

pytestmark = pytest.mark.unit

_NOW_TS = "2026-12-19T12:00:00.000Z"


def _run_pack(
    tmp_path: Path,
    name: str,
    body: dict[str, Any],
    *,
    verified_manifest: bool = True,
    executor: Any | None = None,
) -> Pack:
    """Execute one matrix projection and return its validated 8-file Pack."""
    proj_bytes, binding, trust = build_projection_bundle(
        body, observation_id="obs-unit-001"
    )
    out_dir = tmp_path / name
    manifest = verified_deployment_manifest() if verified_manifest else None
    profs = build_matrix_profiles(deployment_manifest=manifest)
    execute_matrix_pack(
        proj_bytes,
        binding,
        trust,
        out_dir,
        allowed_profiles=profs,
        executor=executor,
        expected_shas={"producer_sha": SYNTH_PRODUCER_SHA},
        now_ts=_NOW_TS,
        producer_commit=SYNTH_PRODUCER_SHA,
        contract_manifest_sha256=SYNTH_CONTRACT_MANIFEST_SHA256,
    )
    pack, raw_files, _ = load_sealed_pack(out_dir)
    assigned = tuple(
        freeze_row({"cell_id": str(c["cell_id"])})
        for c in body["assigned_cells"]
    )
    validate_batch(pack, assigned, raw_files=raw_files)
    assert {str(r["observation_mode"]) for r in pack.runs} == {"synthetic"}
    return pack


def _override_executor(patch: dict[str, Any]) -> Any:
    """Wrap the default synthetic double with per-field overrides."""

    async def _exec(cell_input: Row, ctx: RunContext) -> Row:
        base = thaw_row(
            await default_synthetic_matrix_executor(cell_input, ctx)
        )
        base.update(patch)
        return freeze_row(base)

    return _exec


def _know_arm() -> dict[str, Any]:
    """Return a single KnowledgeAgent arm definition."""
    return know_hybrid_arm()


def test_two_models_by_two_workflows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group 1: 2x2 matrix emits 4 distinct cell identities in 8-file pack."""
    clear_calls = 0

    def _forbid_clear() -> None:
        nonlocal clear_calls
        clear_calls += 1

    monkeypatch.setattr(agent_registry, "clear_agent_registry", _forbid_clear)
    pack = _run_pack(
        tmp_path,
        "two-by-two",
        make_matrix_projection_body(two_by_two_arms()),
    )
    assert clear_calls == 0

    assert len(pack.scenarios) == 4
    assert len(pack.runs) == 4
    assert len(pack.stages) == 4
    assert len(pack.attempts) == 4
    assert len({str(st["cache_identity"]) for st in pack.stages}) == 4
    assert len({str(st["dedup_identity"]) for st in pack.stages}) == 4
    assert len({str(r["effective_config_digest"]) for r in pack.runs}) == 4

    sc_by_cid = {str(s["cell_id"]): s for s in pack.scenarios}
    run_by_arm = {
        str(sc_by_cid[str(r["cell_id"])]["arm_id"]): r for r in pack.runs
    }
    st_by_arm = {
        str(sc_by_cid[str(st["cell_id"])]["arm_id"]): st for st in pack.stages
    }
    att_by_arm = {
        str(sc_by_cid[str(a["cell_id"])]["arm_id"]): a for a in pack.attempts
    }

    assert (
        run_by_arm["arm-a-know"]["workflow_profile"]
        == run_by_arm["arm-b-know"]["workflow_profile"]
    )
    assert (
        run_by_arm["arm-a-know"]["workflow_version"]
        == run_by_arm["arm-b-know"]["workflow_version"]
    )
    assert (
        st_by_arm["arm-a-know"]["retrieval_policy"]
        == st_by_arm["arm-b-know"]["retrieval_policy"]
    )
    assert (
        run_by_arm["arm-a-chat"]["workflow_profile"]
        != run_by_arm["arm-a-know"]["workflow_profile"]
    )

    for key in (
        "requested_model",
        "bound_model",
        "reported_model",
        "deployment_verified_version",
    ):
        assert att_by_arm["arm-a-know"][key] == att_by_arm["arm-a-chat"][key]
        assert att_by_arm["arm-b-know"][key] == att_by_arm["arm-b-chat"][key]
        assert att_by_arm["arm-a-know"][key] != att_by_arm["arm-b-know"][key]

    for run in pack.runs:
        assert run["run_status"] == "succeeded"
        assert not run["non_attributable_reasons"]
        assert not run["missing_evidence_reasons"]
        assert run["observation_mode"] == "synthetic"


def test_matrix_flags_unverified_deployment_and_unknown_upstream(
    tmp_path: Path,
) -> None:
    """Group 2: Missing manifest, unknown model, or substitution is flagged."""
    body = make_matrix_projection_body([_know_arm()])

    pack_no_man = _run_pack(
        tmp_path, "no-manifest", body, verified_manifest=False
    )
    assert pack_no_man.attempts[0]["deployment_verified_version"] is None
    assert (
        "deployment_manifest_unavailable"
        in pack_no_man.runs[0]["missing_evidence_reasons"]
    )
    assert (
        "deployment_manifest_unavailable"
        in pack_no_man.runs[0]["non_attributable_reasons"]
    )

    pack_unknown = _run_pack(
        tmp_path,
        "unknown-upstream",
        body,
        executor=_override_executor({"reported_model": "unknown"}),
    )
    assert (
        "unknown_upstream_model"
        in pack_unknown.runs[0]["non_attributable_reasons"]
    )

    pack_mismatch = _run_pack(
        tmp_path,
        "mismatch-model",
        body,
        executor=_override_executor(
            {
                "bound_model": "unexpected-relay-model",
                "reported_model": "phyto-model-a",
            }
        ),
    )
    assert (
        "effective_model_mismatch"
        in pack_mismatch.runs[0]["non_attributable_reasons"]
    )


def test_matrix_flags_unknown_or_degraded_rerank(tmp_path: Path) -> None:
    """Group 3: Unknown internal or unmet/degraded external rerank flagged."""
    body = make_matrix_projection_body([_know_arm()])

    pack_int = _run_pack(
        tmp_path,
        "unknown-internal-rerank",
        body,
        executor=_override_executor(
            {
                "internal_rerank": {
                    "applicable": True,
                    "policy": "on",
                    "raw_status": "unknown",
                    "effective": "unknown",
                    "degraded_reason": None,
                }
            }
        ),
    )
    assert (
        "unknown_internal_rerank_state"
        in pack_int.runs[0]["non_attributable_reasons"]
    )

    pack_unmet = _run_pack(
        tmp_path,
        "unmet-external-rerank",
        body,
        executor=_override_executor(
            {
                "external_rerank": {
                    "applicable": True,
                    "policy": "on",
                    "raw_status": "unmet_unavailable",
                    "effective": "disabled",
                    "degraded_reason": "external_rerank_service_unavailable",
                }
            }
        ),
    )
    assert (
        "external_rerank_unmet"
        in pack_unmet.runs[0]["non_attributable_reasons"]
    )
    assert any(
        ev["event_type"] == "rerank_degraded" for ev in pack_unmet.events
    )

    auto_arm = make_matrix_arm(
        "arm-a-auto",
        "cfg-know-auto-a-v1",
        "knowledge-auto-v1",
        "model-profile-a",
        "matched_retrieval_autonomous",
    )
    pack_deg = _run_pack(
        tmp_path,
        "degraded-auto-rerank",
        make_matrix_projection_body([auto_arm]),
        executor=_override_executor(
            {
                "external_rerank": {
                    "applicable": True,
                    "policy": "auto",
                    "raw_status": "degraded_off",
                    "effective": "disabled",
                    "degraded_reason": "external_rerank_service_unavailable",
                }
            }
        ),
    )
    assert (
        "external_rerank_degraded"
        in pack_deg.runs[0]["non_attributable_reasons"]
    )
    assert any(ev["event_type"] == "rerank_degraded" for ev in pack_deg.events)


def test_matrix_flags_cross_group_cache_and_dedup_reuse(
    tmp_path: Path,
) -> None:
    """Group 4: Cross-group cache/dedup collisions invalidate attribution."""
    body = make_matrix_projection_body(two_by_two_arms())

    pack_cache = _run_pack(
        tmp_path,
        "shared-cache",
        body,
        executor=_override_executor(
            {
                "cache_identity": "chat-cache-v2:shared-collision",
                "cache_hit_scope": "cross_arm",
            }
        ),
    )
    assert all(
        "cross_group_cache_reuse" in run["non_attributable_reasons"]
        for run in pack_cache.runs
    )
    assert any(ev["event_type"] == "cache_hit" for ev in pack_cache.events)

    pack_dedup = _run_pack(
        tmp_path,
        "shared-dedup",
        body,
        executor=_override_executor(
            {
                "dedup_identity": "production-default",
                "dedup_hit_scope": "cross_arm",
            }
        ),
    )
    assert all(
        "non_isolated_dedup_identity" in run["non_attributable_reasons"]
        and "cross_group_dedup_reuse" in run["non_attributable_reasons"]
        for run in pack_dedup.runs
    )
    assert any(ev["event_type"] == "dedup_hit" for ev in pack_dedup.events)


def test_same_named_requested_configs_different_effective_never_merge(
    tmp_path: Path,
) -> None:
    """Group 5: Same requested_config with differing realized terms split."""
    arm = make_matrix_arm(
        "arm-a-auto",
        "cfg-know-auto-a-v1",
        "knowledge-auto-v1",
        "model-profile-a",
        "matched_retrieval_autonomous",
    )
    cells = two_replicate_cells("arm-a-auto", "cell-eff-0")
    body = make_matrix_projection_body([arm], cells=cells)

    async def _drift_exec(cell_input: Row, ctx: RunContext) -> Row:
        base = thaw_row(
            await default_synthetic_matrix_executor(cell_input, ctx)
        )
        if cell_input["cell_id"] == "cell-eff-02":
            base["external_rerank"] = {
                "applicable": True,
                "policy": "auto",
                "raw_status": "degraded_off",
                "effective": "disabled",
                "degraded_reason": "external_rerank_service_unavailable",
            }
        return freeze_row(base)

    pack = _run_pack(tmp_path, "eff-split", body, executor=_drift_exec)
    r1, r2 = pack.runs
    assert r1["requested_config"] == r2["requested_config"]
    assert r1["effective_config_digest"] != r2["effective_config_digest"]
    assert not r1["non_attributable_reasons"]
    assert "external_rerank_degraded" in r2["non_attributable_reasons"]


def test_matrix_flags_budget_exceeded_and_execution_failure(
    tmp_path: Path,
) -> None:
    """Group 6: Budget overrun or failed execution is retained and flagged."""
    body = make_matrix_projection_body([_know_arm()], budget_caps=(2, 2))

    pack_budget = _run_pack(
        tmp_path,
        "over-budget",
        body,
        executor=_override_executor(
            {
                "call_category": "retrieval",
                "counts_against_tool_budget": True,
                "usage": {
                    "tool_attempts_charged": 3,
                    "tool_attempts_pending": 0,
                    "model_calls": 0,
                    "prompt_tokens": None,
                    "completion_tokens": None,
                    "cost_usd": 0.01,
                    "duration_ms": 90,
                    "has_unknown_usage": False,
                },
            }
        ),
    )
    assert pack_budget.scenarios[0]["budget_violation"] is True
    assert "budget_exceeded" in pack_budget.runs[0]["non_attributable_reasons"]

    pack_failed = _run_pack(
        tmp_path,
        "failed-exec",
        body,
        executor=_override_executor(
            {
                "outcome": "failed",
                "error_code": "synthetic_backend_503",
                "output_digest": None,
                "response_digest": None,
            }
        ),
    )
    assert pack_failed.scenarios[0]["terminal_status"] == "failed"
    assert pack_failed.runs[0]["run_status"] == "failed"
    assert (
        "execution_failed" in pack_failed.runs[0]["non_attributable_reasons"]
    )


def test_custom_profile_generation_and_retrieve_kwargs_overlays() -> None:
    """Group 7: Custom profile overrides apply to chat/retrieve kwargs."""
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
    """Group 8a: HTTP/MCP caller overrides stay blocked and scope resets."""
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


def test_matrix_cli_publishes_eight_file_pack_and_rejects_bad_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Group 8b: Official CLI writes 8-file pack + witness and fails safe."""
    job = stage_matrix_cli_job(tmp_path, observation_id="obs-cli-001")
    monkeypatch.setenv("PHYTOMNI_TESTING", "1")
    monkeypatch.setenv("C5_TEST_TRUST", str(job.trust))
    assert main(build_matrix_cli_argv(job, with_witness=True)) == 0
    assert sorted(p.name for p in job.delivery_dir.iterdir()) == sorted(
        ["manifest.json", *JSONL_FILENAMES]
    )
    pack, raw_files, mbytes = load_sealed_pack(job.delivery_dir)
    assigned = tuple(
        freeze_row({"cell_id": f"cell-{idx:02d}"}) for idx in range(1, 5)
    )
    validate_batch(pack, assigned, raw_files=raw_files)
    reg_doc = load_strict_json_bytes(
        (job.delivery_dir.parent / "registration.json").read_bytes()
    )
    assert reg_doc["manifest_sha256"] == hashlib.sha256(mbytes).hexdigest()

    wit = load_witness_directory(
        job.witness_dir,
        expected_witness_sha256=str(pack.manifest["witness_manifest_sha256"]),
    )
    assert reconcile_pack_with_witness(pack, wit).verified is True

    # Existing output dir, missing --synthetic, and legacy flags fail closed.
    assert main(build_matrix_cli_argv(job)) == 2
    assert (
        main(
            build_matrix_cli_argv(
                job, synthetic=False, output_dir=tmp_path / "no-syn"
            )
        )
        == 2
    )
    assert main(["--budget", "0"]) == 2
