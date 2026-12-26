# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for three_repo_enforced execution profile, runtime, and gates."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
import yaml
from mcp.shared.exceptions import McpError
from pydantic import SecretStr, ValidationError
from tests.unit.genome_execution._admission_helpers import (
    BASE_NOW,
    DIGEST_A,
    DIGEST_B,
    IMAGE_A,
    make_binding,
    make_mapping,
    make_start,
)
from tests.unit.genome_execution._paths_helpers import (
    build_bundle,
    open_ledger,
)
from tests.unit.genome_execution.conftest import FakeClock

from mcp_server_phytomni.agents.analyst import _isolated_submit as iso_submit
from mcp_server_phytomni.agents.analyst import graph as analyst_graph
from mcp_server_phytomni.agents.analyst import task_ops
from mcp_server_phytomni.agents.analyst.model_yaml import (
    build_isolated_model_yaml,
    build_model_yaml,
    build_three_repo_brokered_model_yaml,
)
from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.api.auth import ApiKeyStore
from mcp_server_phytomni.config.defaults import (
    AnalystConfig,
    ApiConfig,
    DeepGenomeConfig,
)
from mcp_server_phytomni.contracts.genome_execution import (
    THREE_REPO_CONTINUATION_STRATEGY,
)
from mcp_server_phytomni.runtime.genome_execution import (
    _platform_config as plat_cfg,
)
from mcp_server_phytomni.runtime.genome_execution._policy import (
    WorkspacePolicyError,
)
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    PrebindRequiredError,
)
from mcp_server_phytomni.runtime.genome_execution.exit_obligations import (
    ensure_exit_obligations_schema,
    get_exit_obligation,
    register_exit_obligation,
)
from mcp_server_phytomni.runtime.genome_execution.incidents import (
    is_dispatch_blocked_by_hold,
)
from mcp_server_phytomni.runtime.genome_execution.platform import (
    PlatformPrebindError,
    PrebindOptions,
    get_default_authority,
    prebind,
    resolve_operator_app_mapping,
    validate_isolated_platform_config,
)
from mcp_server_phytomni.runtime.genome_execution.supervision import (
    start_key_digest,
)
from mcp_server_phytomni.runtime.genome_execution.three_repo_runtime import (
    THREE_REPO_APP_OBS_MOUNT,
    FreezeArtifactRequest,
    FreshStartContinuationRequest,
    ObjectReadSample,
    SentinelContainmentContext,
    TaskInstanceRecord,
    ThreeRepoRuntimeError,
    VerifiedPriorArtifact,
    build_delivery_object_key,
    build_fresh_start_artifact_seeded_continuation,
    build_three_repo_workspace_layout,
    capture_shared_tree_snapshot,
    freeze_artifact_post_exit,
    inspect_task_instances_for_backfill,
    parse_task_instances_payload,
    precreate_three_repo_workspace_markers,
    revoke_run_relay_token_on_exit,
    validate_three_repo_metadata_destination,
    validate_three_repo_paths,
    verify_shared_tree_integrity,
    watch_task_instances_backfill,
)
from mcp_server_phytomni.storage.path_policy import RunIdentity

pytestmark = pytest.mark.unit

_DIRECT_HMAC = "persistent-direct-hmac-secret-012345"


def make_three_repo_cfg(**overrides: Any) -> AnalystConfig:
    """Build a complete valid ``three_repo_enforced`` AnalystConfig."""
    base: dict[str, Any] = {
        "EXECUTION_ISOLATION_PROFILE": "three_repo_enforced",
        "ANALYSIS_TIME_UNIT": "minutes",
        "ANALYSIS_TIMEOUT_CAP_MINUTES": 720,
        "APP_ID": {"small": "e976cebe-small", "medium": "fd80ec1a-med"},
        "APP_SPECS": {"small": "analyst-small-v2", "medium": "analyst-med-v2"},
        "APP_VERSIONS": {"small": "2.0.1", "medium": "2.0.1"},
        "APP_SPEC_DIGESTS": {"small": DIGEST_A, "medium": DIGEST_A},
        "IMAGE_DIGESTS": {"small": IMAGE_A, "medium": IMAGE_A},
        "RUNTIME_MANIFEST_DIGEST": DIGEST_B,
        "USER_ID": "user-a",
        "BUCKET_NAME": "phytomni",
        "PROMPT_FILE": "unused.yaml",
        "RELAY_BASE_URL": "https://phytomni.cn",
    }
    base.update(overrides)
    return AnalystConfig(**base)


def _sens_cfg() -> SimpleNamespace:
    return SimpleNamespace(
        CODER_MODEL="coder-m",
        CODER_URL="https://coder.op/v1",
        CODER_API_KEY=SecretStr("sk-master-coder-secret"),
        EMBED_MODEL="embed-m",
        EMBED_URL="https://embed.op/v1",
        EMBED_API_KEY=SecretStr("sk-master-embed-secret"),
        RELAY_API_KEY=SecretStr("sk-master-relay-secret"),
        PREBIND_SIGNING_KEY=SecretStr(_DIRECT_HMAC),
    )


def test_dual_profile_config_and_time_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate EXECUTION_ISOLATION_PROFILE defaults, aliases, and guards."""
    assert AnalystConfig().EXECUTION_ISOLATION_PROFILE == "legacy"
    assert ApiConfig().EXECUTION_ISOLATION_PROFILE == "legacy"
    assert plat_cfg.resolve_isolation_profile(None) == "legacy"
    assert plat_cfg.resolve_isolation_profile(AnalystConfig()) == "legacy"
    assert (
        plat_cfg.resolve_isolation_profile(
            AnalystConfig(ISOLATED_EXECUTION=True)
        )
        == "full_hard_isolated"
    )
    assert (
        plat_cfg.is_three_repo_enforced_config(make_three_repo_cfg()) is True
    )

    monkeypatch.setenv(
        "PHYTOMNI_EXECUTION_ISOLATION_PROFILE", "three_repo_enforced"
    )
    assert DeepGenomeConfig().EXECUTION_ISOLATION_PROFILE == (
        "three_repo_enforced"
    )
    assert ApiConfig().EXECUTION_ISOLATION_PROFILE == "three_repo_enforced"
    monkeypatch.delenv("PHYTOMNI_EXECUTION_ISOLATION_PROFILE")

    with pytest.raises(
        PlatformPrebindError, match="invalid_isolation_profile"
    ):
        plat_cfg.resolve_isolation_profile(
            SimpleNamespace(EXECUTION_ISOLATION_PROFILE="bogus")
        )

    good_wd = (
        "/obs/phytomni/agent_data/user_data/user-a/ge_runs/"
        "run-1/child-1/s1-g1-abcdef1234567890/work"
    )
    cfg_wd = make_three_repo_cfg(ISOLATED_WORKING_DIR=good_wd)
    assert good_wd == cfg_wd.ISOLATED_WORKING_DIR
    for bad_wd in (
        "/obs",
        "/obs/phytomni/agent_data",
        "/obs/phytomni/agent_data/scripts/work",
        "/obs/phytomni/agent_data/GenomeAgent2_config/work",
        "/obs/phytomni/agent_data/user_data/user-a/runs/work",
    ):
        with pytest.raises(ValidationError):
            make_three_repo_cfg(ISOLATED_WORKING_DIR=bad_wd)

    monkeypatch.delenv("PREBIND_SIGNING_KEY", raising=False)
    monkeypatch.delenv("PHYTOMNI_PREBIND_SIGNING_KEY", raising=False)
    with pytest.raises(PlatformPrebindError, match="missing_prebind_signing"):
        validate_isolated_platform_config(make_three_repo_cfg())

    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    validate_isolated_platform_config(make_three_repo_cfg())
    with pytest.raises(
        PlatformPrebindError, match="three_repo_requires_minutes_unit"
    ):
        validate_isolated_platform_config(
            make_three_repo_cfg(
                ANALYSIS_TIME_UNIT="seconds",
                ANALYSIS_TIMEOUT_CAP_SECONDS=600,
            )
        )
    with pytest.raises(
        PlatformPrebindError, match="synthetic_metadata_forbidden"
    ):
        resolve_operator_app_mapping(
            "small",
            {"small": "e976cebe-small"},
            config=make_three_repo_cfg(APP_SPECS={}),
        )


def test_three_repo_brokered_model_yaml_and_embed_url_fix() -> None:
    """Verify native GA YAML with ephemeral token and zero master secrets."""
    sens = _sens_cfg()
    cfg = make_three_repo_cfg()
    ephemeral = "ptm_ephemeral_run_token_0123456789"
    rendered = build_three_repo_brokered_model_yaml(
        sens, cfg, ephemeral_token=ephemeral
    )
    parsed = yaml.safe_load(rendered)
    assert parsed["llm"]["api_base"] == "https://phytomni.cn/v1/relay/coder"
    assert parsed["llm"]["api_key"] == ephemeral
    assert parsed["embed"]["inference_url"] == (
        "https://phytomni.cn/v1/relay/embed/embeddings"
    )
    assert parsed["embed"]["api_token"] == ephemeral
    assert "mcp" not in parsed
    for forbidden in (
        "sk-master-coder-secret",
        "sk-master-embed-secret",
        "sk-master-relay-secret",
    ):
        assert forbidden not in rendered

    with_mcp = yaml.safe_load(
        build_three_repo_brokered_model_yaml(
            sens, cfg, ephemeral_token=ephemeral, include_biomcp=True
        )
    )
    assert "biomcp" in with_mcp["mcp"]

    via_main = yaml.safe_load(
        build_model_yaml(sens, cfg, ephemeral_token=ephemeral)
    )
    assert via_main["llm"]["api_key"] == ephemeral

    with pytest.raises(PrebindRequiredError, match="missing_ephemeral"):
        build_three_repo_brokered_model_yaml(sens, cfg, ephemeral_token="")
    with pytest.raises(PrebindRequiredError, match="invalid_ephemeral"):
        build_three_repo_brokered_model_yaml(
            sens, cfg, ephemeral_token="bad token\n"
        )
    with pytest.raises(WorkspacePolicyError, match="forbidden_secret_value"):
        build_three_repo_brokered_model_yaml(
            sens, cfg, ephemeral_token="sk-master-coder-secret"
        )
    with pytest.raises(PrebindRequiredError, match="missing_relay_base_url"):
        build_three_repo_brokered_model_yaml(
            sens, cfg, ephemeral_token=ephemeral, relay_base_url="ftp://bad"
        )
    with pytest.raises(PrebindRequiredError, match="missing_model_capability"):
        build_isolated_model_yaml(sens, cfg, capability_refs=())


def test_workspace_layout_nested_work_out_and_markers() -> None:
    """Validate logical per-start layout, nested work/out, and rejections."""
    start = make_start("user-a", "11223344")
    layout = build_three_repo_workspace_layout(start, "phytomni")
    assert layout.working_dir_obs_path.endswith("/work")
    assert layout.input_dir_obs_path == f"{layout.working_dir_obs_path}/in"
    assert layout.output_dir_obs_path == f"{layout.working_dir_obs_path}/out"
    assert layout.work_key.startswith("agent_data/user_data/user-a/ge_runs/")
    assert layout.in_key == f"{layout.work_key}in/"
    assert layout.out_key == f"{layout.work_key}out/"

    created: list[str] = []
    markers = precreate_three_repo_workspace_markers(layout, created.append)
    expected_markers = (
        f"{layout.work_key}.keep",
        f"{layout.in_key}.keep",
        f"{layout.out_key}.keep",
    )
    assert markers == expected_markers
    assert created == list(expected_markers)

    w_dir, o_dir = validate_three_repo_paths(
        working_dir=layout.working_dir_obs_path,
        output_dir=layout.output_dir_obs_path,
        start=start,
    )
    assert w_dir == layout.working_dir_obs_path
    assert o_dir == layout.output_dir_obs_path

    # Sibling .../out (rejected by live GA config_contract.py) must fail.
    sibling_out = layout.working_dir_obs_path.removesuffix("/work") + "/out"
    with pytest.raises(
        ThreeRepoRuntimeError, match="output_dir_outside_working_dir"
    ):
        validate_three_repo_paths(
            working_dir=layout.working_dir_obs_path,
            output_dir=sibling_out,
            start=start,
        )
    with pytest.raises(ThreeRepoRuntimeError, match="invalid_three_repo"):
        validate_three_repo_paths(
            working_dir="/obs/phytomni/agent_data",
            output_dir="/obs/phytomni/agent_data/out",
        )
    with pytest.raises(ThreeRepoRuntimeError, match="forbidden_working_dir"):
        bad_cfg_dir = "/obs/phytomni/agent_data/GenomeAgent2_config/work"
        validate_three_repo_paths(
            working_dir=bad_cfg_dir,
            output_dir=f"{bad_cfg_dir}/out",
        )
    assert not validate_three_repo_metadata_destination(
        layout.task_yaml_key, start=start
    )
    assert validate_three_repo_metadata_destination(
        "agent_data/scripts/evil.yaml", start=start
    )
    assert validate_three_repo_metadata_destination(
        "agent_data/user_data/user-a/runs/legacy/task.yaml", start=start
    )


def test_shared_tree_sentinel_and_a05_breach_hold(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Detect shared-tree SHA-256 drift and trip a durable A05 hold."""
    launcher = "agent_data/GenomeAgent2_config/link_AnalystAgent.sh"
    files = {
        launcher: b"#!/bin/bash\n",
        "agent_data/scripts/helper.py": b"print('ok')\n",
    }

    def _list(prefix: str) -> list[str]:
        return [k for k in files if k.startswith(prefix)]

    before = capture_shared_tree_snapshot(_list, files.__getitem__, now=100)
    after_ok = capture_shared_tree_snapshot(_list, files.__getitem__, now=101)
    clean = verify_shared_tree_integrity(before, after_ok)
    assert clean.intact is True and not clean.a05_breach_triggered

    with pytest.raises(ThreeRepoRuntimeError, match="empty_shared_config"):
        capture_shared_tree_snapshot(lambda _p: [], lambda _k: b"", now=100)

    files["agent_data/GenomeAgent2_config/link_AnalystAgent.sh"] = b"tampered"
    files["agent_data/scripts/injected.sh"] = b"evil"
    after_bad = capture_shared_tree_snapshot(_list, files.__getitem__, now=105)
    ledger = open_ledger(tmp_path, "sentinel.sqlite", fake_clock)
    intent, coord_proof = build_bundle(1, now=BASE_NOW)
    assert coord_proof.platform_proof is not None
    assert coord_proof.platform_proof.prebind is not None
    exec_id = start_key_digest(coord_proof.platform_proof.prebind.start)
    with ledger.transaction(now=BASE_NOW + 10) as tx:
        drift = verify_shared_tree_integrity(
            before,
            after_bad,
            containment=SentinelContainmentContext(
                tx=tx,
                proof=coord_proof.platform_proof,
                owner_id=intent.owner_id,
                parent_id=intent.parent_id,
                child_id=intent.child_id,
                execution_id=exec_id,
                now=BASE_NOW + 10,
            ),
        )
        assert drift.intact is False
        assert drift.a05_breach_triggered is True
        assert drift.reuse_blocked is True
        assert drift.hold_id is not None
        assert "agent_data/scripts/injected.sh" in drift.added_keys
        assert (
            "agent_data/GenomeAgent2_config/link_AnalystAgent.sh"
            in drift.modified_keys
        )
        assert is_dispatch_blocked_by_hold(
            tx,
            owner_id=intent.owner_id,
            parent_id=intent.parent_id,
            child_id=intent.child_id,
        )


@pytest.mark.asyncio
async def test_backfill_watcher_and_exit_obligation_lock(
    tmp_path: Path, fake_clock: FakeClock
) -> None:
    """Detect CCE backfill, force-terminate, and hold ExitObligation."""
    raw: dict[str, Any] = {
        "instances": [
            {
                "metadata": {"name": "pod-1", "uid": "uid-1"},
                "status": {"phase": "Failed"},
            },
            {
                "metadata": {"name": "pod-2", "uid": "uid-2"},
                "status": {"phase": "Running"},
            },
        ]
    }
    parsed = parse_task_instances_payload(raw)
    assert len(parsed) == 2 and parsed[1].pod_uid == "uid-2"
    assert not parse_task_instances_payload("bad")
    assert not inspect_task_instances_for_backfill(
        (TaskInstanceRecord("pod-1", "uid-1", "Running"),),
        expected_pod_uid="uid-1",
        attempts_used=1,
    ).backfill_detected

    ledger = open_ledger(tmp_path, "backfill.sqlite", fake_clock)
    start = make_start("user-a", "11223344")
    terminated_calls: list[bool] = []
    with ledger.transaction(now=BASE_NOW) as tx:
        ensure_exit_obligations_schema(tx.conn)
        register_exit_obligation(tx, start, parent_id="p-1")
        outcome = inspect_task_instances_for_backfill(
            parsed,
            terminate_fn=lambda: terminated_calls.append(True),
            expected_pod_uid="uid-1",
            attempts_used=1,
            max_attempts=4,
            tx=tx,
            dispatch_key=start.dispatch_key,
            platform_job_id="ei-job-9",
            owner_id="user-a",
            parent_id="p-1",
            child_id=start.child_id,
        )
        assert outcome.backfill_detected is True and outcome.terminated is True
        assert len(terminated_calls) == 1 and outcome.attempts_consumed == 2
        assert outcome.attempts_remaining == 2
        assert outcome.workspace_quarantined and outcome.exit_obligation_held
        ob = get_exit_obligation(tx, start.dispatch_key)
        assert ob is not None and ob.cancelled and ob.exit_due
        assert "uid-2" in ob.instance_ids

    polls: Iterator[dict[str, Any]] = iter([raw, {"instances": []}])
    term_async: list[bool] = []

    async def _list_fn() -> dict[str, Any]:
        return next(polls)

    async def _term_fn() -> None:
        term_async.append(True)

    watched = await watch_task_instances_backfill(
        _list_fn, _term_fn, expected_pod_uid="uid-1", attempts_used=1
    )
    assert watched.backfill_detected and watched.terminated
    assert watched.running_count == 0 and not watched.exit_obligation_held
    assert len(term_async) == 1


def test_never_reused_delivery_keys_and_dual_read_freeze() -> None:
    """Verify never-reused delivery keys, dual-read freeze, and cutoff."""
    body = b"gene,pvalue\nOs01g0100100,0.001\n"
    sha = hashlib.sha256(body).hexdigest()
    key = build_delivery_object_key(
        owner_id="user-a",
        run_id="run-1",
        group_id="formal-1",
        revision=1,
        sha256_hex=sha,
        filename="results.csv",
    )
    assert key == (
        f"agent_data/user_data/user-a/ge_delivery/run-1/formal-1/rev-1/"
        f"{sha}/results.csv"
    )
    with pytest.raises(ThreeRepoRuntimeError, match="invalid_revision"):
        build_delivery_object_key(
            owner_id="user-a",
            run_id="run-1",
            group_id="g1",
            revision=0,
            sha256_hex=sha,
            filename="results.csv",
        )

    written: dict[str, bytes] = {}
    used: set[str] = set()
    req = FreezeArtifactRequest(
        source_key="agent_data/user_data/user-a/ge_runs/r/c/s/work/out/r.csv",
        owner_id="user-a",
        run_id="run-1",
        group_id="formal-1",
        revision=1,
        filename="results.csv",
        parent_deadline_epoch=2000,
        pod_exited=True,
    )
    sample = ObjectReadSample(
        content=body, last_modified_epoch=1990, size_bytes=len(body)
    )
    frozen = freeze_artifact_post_exit(
        req,
        read_sample=lambda _k: sample,
        write_delivery=written.__setitem__,
        existing_keys=used,
    )
    assert frozen.written is True and frozen.verified_dual_read is True
    assert frozen.within_parent_deadline is True
    assert written[key] == body

    with pytest.raises(ThreeRepoRuntimeError, match="delivery_key_reused"):
        freeze_artifact_post_exit(
            req,
            read_sample=lambda _k: sample,
            write_delivery=written.__setitem__,
            existing_keys=used,
        )
    with pytest.raises(ThreeRepoRuntimeError, match="pod_still_running"):
        freeze_artifact_post_exit(
            req._replace(pod_exited=False),
            read_sample=lambda _k: sample,
            write_delivery=written.__setitem__,
        )
    with pytest.raises(ThreeRepoRuntimeError, match="workspace_quarantined"):
        freeze_artifact_post_exit(
            req._replace(workspace_quarantined=True),
            read_sample=lambda _k: sample,
            write_delivery=written.__setitem__,
        )
    reads = iter([sample, ObjectReadSample(b"mutated", 1991, 7)])
    with pytest.raises(
        ThreeRepoRuntimeError, match="artifact_unstable_dual_read"
    ):
        freeze_artifact_post_exit(
            req,
            read_sample=lambda _k: next(reads),
            write_delivery=written.__setitem__,
        )

    late_sample = ObjectReadSample(body, 2005, len(body))
    blocked_late = freeze_artifact_post_exit(
        req._replace(revision=2),
        read_sample=lambda _k: late_sample,
        write_delivery=written.__setitem__,
    )
    assert blocked_late.written is False
    assert blocked_late.within_parent_deadline is False
    supp = freeze_artifact_post_exit(
        req._replace(
            group_id="supp-1", revision=1, allow_late_supplement=True
        ),
        read_sample=lambda _k: late_sample,
        write_delivery=written.__setitem__,
    )
    assert supp.written is True and supp.within_parent_deadline is False


def test_fresh_start_artifact_seeded_continuation() -> None:
    """Build fresh-StartKey continuation without mutating prior workspace."""
    sha = hashlib.sha256(b"table").hexdigest()
    key = build_delivery_object_key(
        owner_id="user-a",
        run_id="run-1",
        group_id="formal-1",
        revision=1,
        sha256_hex=sha,
        filename="results.csv",
    )
    prior_start = replace(make_start("user-a", "11223344"), attempt_seq=1)
    next_start = replace(make_start("user-a", "55667788"), attempt_seq=2)
    prior_art = VerifiedPriorArtifact(
        delivery_key=key,
        obs_path=f"/obs/phytomni/{key}",
        sha256=sha,
        description="Verified DESeq2 result table",
        source_start_digest=start_key_digest(prior_start),
    )
    plan = build_fresh_start_artifact_seeded_continuation(
        FreshStartContinuationRequest(
            prior_start=prior_start,
            next_start=next_start,
            bucket_name="phytomni",
            goal_description="Run GO enrichment from verified table",
            handoff_summary="Prior attempt finished; continue GO enrichment",
            prior_artifacts=(prior_art,),
        ),
        verify_sha256=lambda _k: sha,
    )
    assert plan.strategy == THREE_REPO_CONTINUATION_STRATEGY
    task_doc = yaml.safe_load(plan.task_yaml)
    assert task_doc["working_dir"] == plan.next_layout.working_dir_obs_path
    assert task_doc["output_dir"] == plan.next_layout.output_dir_obs_path
    assert task_doc["output_dir"].startswith(f"{task_doc['working_dir']}/")
    expected_staged = (
        f"{plan.next_layout.input_dir_obs_path}/{sha[:12]}-results.csv"
    )
    assert any(
        item.startswith(f"{expected_staged}: ")
        for item in task_doc["data_list"]
    )
    assert all(
        item.startswith(f"{task_doc['working_dir']}/")
        for item in task_doc["data_list"]
    )
    assert len(plan.staged_inputs) == 1
    assert plan.staged_inputs[0].staged_obs_path == expected_staged
    assert prior_art.obs_path in plan.handoff_context

    mutable_key = (
        "agent_data/user_data/user-a/ge_runs/r/c/s/work/out/results.csv"
    )
    with pytest.raises(
        ThreeRepoRuntimeError, match="unverified_prior_artifact_key"
    ):
        build_fresh_start_artifact_seeded_continuation(
            FreshStartContinuationRequest(
                prior_start=prior_start,
                next_start=next_start,
                bucket_name="phytomni",
                goal_description="g",
                handoff_summary="h",
                prior_artifacts=(
                    prior_art._replace(delivery_key=mutable_key),
                ),
            )
        )
    with pytest.raises(
        ThreeRepoRuntimeError, match="continuation_attempt_not_monotonic"
    ):
        build_fresh_start_artifact_seeded_continuation(
            FreshStartContinuationRequest(
                prior_start=next_start,
                next_start=prior_start,
                bucket_name="phytomni",
                goal_description="g",
                handoff_summary="h",
                prior_artifacts=(prior_art,),
            )
        )


def mint_three_repo_proof(cfg: AnalystConfig, sens: SimpleNamespace) -> Any:
    """Mint a signed PrebindProof for three-repo unit tests."""
    start, (_, binding) = make_start("user-a", "aabbccdd"), make_binding()
    auth = get_default_authority(isolated=True, sensitive_config=sens)
    proof_wrap = prebind(
        start,
        binding,
        options=PrebindOptions(
            authority=auth,
            mapping=make_mapping(compute_resource="small"),
            now=BASE_NOW,
            config=cfg,
            sensitive_config=sens,
        ),
    )
    assert proof_wrap.ok and proof_wrap.prebind is not None
    return start, proof_wrap.prebind


@pytest.mark.asyncio
async def test_analyst_three_repo_storage_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify nested work/out marker pre-creation in obsfs and relay modes."""
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    monkeypatch.setattr(analysis_storage, "relay_mode_enabled", lambda: False)
    cfg, sens = make_three_repo_cfg(), _sens_cfg()
    start, proof = mint_three_repo_proof(cfg, sens)

    obs_root = tmp_path / "obs"
    (obs_root / "phytomni").mkdir(parents=True)
    run_id = RunIdentity.create(user_id="user-a", scope="analysis_agents_task")
    out_dir = await analysis_storage.ensure_run_output_dir(
        cfg,
        "analysis_agents_task",
        run_id,
        obsfs_mount_root=str(obs_root),
        prebind_proof=proof,
        now_epoch=BASE_NOW,
        sensitive_config=sens,
    )
    layout = build_three_repo_workspace_layout(start, "phytomni")
    assert out_dir == layout.output_dir_obs_path
    for key in (layout.work_key, layout.in_key, layout.out_key):
        dir_path = obs_root / "phytomni" / key.rstrip("/")
        assert dir_path.is_dir()
        assert (dir_path / ".keep").is_file()

    # Reusing valid nested out_dir succeeds; sibling out fails closed.
    assert (
        await analysis_storage.ensure_run_output_dir(
            cfg,
            "analysis_agents_task",
            run_id,
            output_dir=out_dir,
            prebind_proof=proof,
            now_epoch=BASE_NOW,
            sensitive_config=sens,
        )
        == out_dir
    )
    with pytest.raises(
        PrebindRequiredError, match="output_dir_outside_working_dir"
    ):
        await analysis_storage.ensure_run_output_dir(
            cfg,
            "analysis_agents_task",
            run_id,
            output_dir=layout.working_dir_obs_path.removesuffix("/work")
            + "/out",
            prebind_proof=proof,
            now_epoch=BASE_NOW,
            sensitive_config=sens,
        )


def test_analyst_three_repo_submit_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify obs-mount retention, meta keys, working_dir, and YAML build."""
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    monkeypatch.setattr(analyst_graph, "relay_mode_enabled", lambda: False)
    cfg, sens = make_three_repo_cfg(), _sens_cfg()
    start, proof = mint_three_repo_proof(cfg, sens)
    layout = build_three_repo_workspace_layout(start, "phytomni")
    run_id = RunIdentity.create(user_id="user-a", scope="analysis_agents_task")

    three_inputs = iso_submit.build_profiled_task_inputs(
        isolated=True,
        profile="three_repo_enforced",
        obs_model_path="phytomni:/m.yaml",
        obs_task_path="phytomni:/t.yaml",
    )
    assert three_inputs[0]["name"] == "obs-mount"
    assert three_inputs[0]["values"] == [THREE_REPO_APP_OBS_MOUNT]

    hard_inputs = iso_submit.build_profiled_task_inputs(
        isolated=True,
        profile="full_hard_isolated",
        obs_model_path="phytomni:/m.yaml",
        obs_task_path="phytomni:/t.yaml",
    )
    assert all(inp["name"] != "obs-mount" for inp in hard_inputs)

    state: dict[str, Any] = {
        "genome_prebind_proof": proof,
        "ephemeral_relay_token": "ptm_short_lived_run_tok_1234",
        "expected_auth_generation": 1,
        "auth_generation": 1,
        "now_epoch": BASE_NOW,
    }
    tk, mk = iso_submit.resolve_isolated_meta_keys(
        run_id, state, isolated=True, config=cfg
    )
    assert tk == layout.task_yaml_key and mk == layout.model_yaml_key
    wd = iso_submit.resolve_isolated_working_dir(
        cfg, state, isolated=True, output_dir=layout.output_dir_obs_path
    )
    assert wd == layout.working_dir_obs_path
    model_text = iso_submit.build_profiled_model_payload(
        sens, cfg, state, profile="three_repo_enforced"
    )
    assert "ptm_short_lived_run_tok_1234" in model_text
    assert "/v1/relay/embed/embeddings" in model_text


@pytest.mark.asyncio
async def test_task_ops_instances_and_teardown_token_revocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify ShowTaskInstances wrapper and run-token revocation on exit."""
    monkeypatch.setattr(task_ops, "relay_mode_enabled", lambda: False)
    store = ApiKeyStore(str(tmp_path / "tok.sqlite"))
    s_digest = start_key_digest(make_start("user-a", "aabbccdd"))
    tok = store.mint_run_relay_token(
        user_id="user-a", start_key_digest=s_digest, ttl_seconds=300
    )

    async def _fake_token(**_kw: Any) -> str:
        return "iam-tok"

    async def _fake_req(_c: Any, req: Any, _r: Any) -> httpx.Response:
        if req.url.endswith("/instances"):
            return httpx.Response(200, json={"instances": []})
        return httpx.Response(200, json={"status": "SUCCEEDED"})

    monkeypatch.setattr(task_ops, "get_token", _fake_token)
    monkeypatch.setattr(task_ops, "request_response_with_retries", _fake_req)
    monkeypatch.setattr(
        task_ops, "current_outbound_http_client", lambda _p: object()
    )
    inst = await task_ops.task_instances(
        "job-1", analysis_url="https://ei.test/jobs", compute_resource="small"
    )
    assert inst == {"instances": []}

    await task_ops.task_delete(
        "job-1",
        analysis_url="https://ei.test/jobs",
        run_token_store=store,
        run_token_prefix=tok.prefix,
    )
    assert revoke_run_relay_token_on_exit(store, prefix=tok.prefix) == 0

    tok2 = store.mint_run_relay_token(
        user_id="user-a", start_key_digest=s_digest, ttl_seconds=300
    )
    done = await task_ops.wait_for_completion(
        "job-1",
        analysis_url="https://ei.test/jobs",
        poll_interval=0.0,
        max_poll=5.0,
        run_token_store=store,
        start_key_digest=s_digest,
    )
    assert done["status"] == "SUCCEEDED"
    assert store.revoke_run_relay_token(prefix=tok2.prefix) == 0

    tok3 = store.mint_run_relay_token(
        user_id="user-a", start_key_digest=s_digest, ttl_seconds=300
    )

    async def _fail_status(_tid: str, **_kw: Any) -> dict[str, str]:
        return {"status": "FAILED"}

    monkeypatch.setattr(task_ops, "task_status", _fail_status)
    with pytest.raises(McpError, match="Task failed"):
        await task_ops.wait_for_completion(
            "job-1",
            poll_interval=0.0,
            max_poll=5.0,
            run_token_store=store,
            run_token_prefix=tok3.prefix,
        )
    assert store.revoke_run_relay_token(prefix=tok3.prefix) == 0
