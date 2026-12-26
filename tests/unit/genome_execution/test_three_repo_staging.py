# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for three-repo ``work/in/`` input staging and checks."""

from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import SecretStr
from tests.unit.genome_execution._admission_helpers import BASE_NOW, make_start
from tests.unit.genome_execution.test_three_repo_execution import (
    make_three_repo_cfg,
    mint_three_repo_proof,
)

from mcp_server_phytomni.agents.analyst import (
    _isolated_submit as iso_submit,
)
from mcp_server_phytomni.agents.analyst import graph as analyst_graph
from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.runtime.genome_execution.coordinator import (
    PrebindRequiredError,
)
from mcp_server_phytomni.runtime.genome_execution.supervision import (
    start_key_digest,
)
from mcp_server_phytomni.runtime.genome_execution.three_repo_runtime import (
    FreshStartContinuationRequest,
    ThreeRepoRuntimeError,
    VerifiedPriorArtifact,
    build_delivery_object_key,
    build_fresh_start_artifact_seeded_continuation,
    build_staged_input_key,
    build_three_repo_workspace_layout,
    sanitize_staged_input_filename,
    stage_three_repo_data_list,
    stage_three_repo_input_bytes,
    validate_three_repo_data_list_paths,
)
from mcp_server_phytomni.storage.path_policy import RunIdentity

pytestmark = pytest.mark.unit

_DIRECT_HMAC = "persistent-direct-hmac-secret-012345"


def test_sanitize_filename_and_build_staged_input_key() -> None:
    """Verify staged input filename sanitization and deterministic keys."""
    start = make_start("user-a", "a1b2c3d4")
    layout = build_three_repo_workspace_layout(start, "phytomni")
    digest = hashlib.sha256(b">seq1\nATGC\n").hexdigest()

    assert sanitize_staged_input_filename("rice test (v1).fa") == (
        "rice_test_v1_.fa"
    )
    assert sanitize_staged_input_filename("...hidden.tsv") == "hidden.tsv"
    long_name = "a" * 200 + ".fa"
    assert len(sanitize_staged_input_filename(long_name)) <= 128

    for bad_name in ("", "   ", "..", "a/../b.fa", "bad\x00name.fa", "..."):
        with pytest.raises(
            ThreeRepoRuntimeError, match="invalid_staged_input_filename"
        ):
            sanitize_staged_input_filename(bad_name)

    staged_key, staged_obs = build_staged_input_key(
        layout, sha256_hex=digest, filename="rice_test.fa"
    )
    assert staged_key == f"{layout.in_key}{digest[:12]}-rice_test.fa"
    assert (
        staged_obs == f"{layout.input_dir_obs_path}/{digest[:12]}-rice_test.fa"
    )

    with pytest.raises(
        ThreeRepoRuntimeError, match="invalid_staged_input_sha256"
    ):
        build_staged_input_key(layout, sha256_hex="not-hex", filename="x.fa")


def test_stage_three_repo_input_bytes_and_data_list_preserves_sources() -> (
    None
):
    """Stage external inputs into work/in/ without mutating original files."""
    start = make_start("user-a", "11223344")
    layout = build_three_repo_workspace_layout(start, "phytomni")
    src_key = "agent_data/user_data/user-a/inputs/rice_test.fa"
    raw_bytes = b">Os01g0100100\nATGCGTACGTAG\n"
    expected_sha = hashlib.sha256(raw_bytes).hexdigest()
    store: dict[str, bytes] = {src_key: raw_bytes}
    existing_in_key = f"{layout.in_key}already.tsv"
    store[existing_in_key] = b"id\tval\n1\t2\n"

    rewritten, staged = stage_three_repo_data_list(
        layout,
        {
            f"obs://phytomni/{src_key}": "Synthetic rice FASTA",
            f"/obs/phytomni/{existing_in_key}": "Already inside work/in",
        },
        read_bytes=store.__getitem__,
        write_bytes=store.__setitem__,
        expected_digests={f"obs://phytomni/{src_key}": expected_sha},
        read_staged_bytes=store.__getitem__,
    )
    assert len(staged) == 1
    rec = staged[0]
    assert rec.source_key == src_key
    assert rec.staged_key == f"{layout.in_key}{expected_sha[:12]}-rice_test.fa"
    assert rec.sha256 == expected_sha
    assert rec.size_bytes == len(raw_bytes)
    assert store[src_key] == raw_bytes
    assert store[rec.staged_key] == raw_bytes
    assert rewritten == {
        rec.staged_obs_path: "Synthetic rice FASTA",
        f"/obs/phytomni/{existing_in_key}": "Already inside work/in",
    }
    assert validate_three_repo_data_list_paths(
        rewritten, working_dir=layout.working_dir_obs_path
    ) == (rec.staged_obs_path, f"/obs/phytomni/{existing_in_key}")

    # Negative guards on stage_three_repo_input_bytes.
    with pytest.raises(
        ThreeRepoRuntimeError, match="staged_input_digest_mismatch"
    ):
        stage_three_repo_input_bytes(
            layout,
            source_key=src_key,
            read_bytes=store.__getitem__,
            write_bytes=store.__setitem__,
            expected_sha256="0" * 64,
        )
    with pytest.raises(
        ThreeRepoRuntimeError, match="invalid_staged_input_sha256"
    ):
        stage_three_repo_input_bytes(
            layout,
            source_key=src_key,
            read_bytes=store.__getitem__,
            write_bytes=store.__setitem__,
            expected_sha256="bad",
        )
    with pytest.raises(
        ThreeRepoRuntimeError, match="staged_input_readback_mismatch"
    ):
        stage_three_repo_input_bytes(
            layout,
            source_key=src_key,
            read_bytes=store.__getitem__,
            write_bytes=store.__setitem__,
            read_staged_bytes=lambda _k: b"corrupted",
        )
    for bad_src, err_code in (
        ("", "invalid_staged_input_source"),
        ("bad\x00key", "invalid_staged_input_source"),
        ("agent_data/user_data/user-a/inputs/", "invalid_staged_input_source"),
        ("/obs/other-bucket/a.fa", "staged_input_bucket_mismatch"),
        ("agent_data/../secret.fa", "staged_input_source_traversal"),
        (
            "agent_data/GenomeAgent2_config/cfg.yml",
            "forbidden_staged_input_source",
        ),
        ("agent_data/scripts/run.sh", "forbidden_staged_input_source"),
        (rec.staged_key, "staged_input_collides_with_source"),
    ):
        with pytest.raises(ThreeRepoRuntimeError, match=err_code):
            stage_three_repo_input_bytes(
                layout,
                source_key=bad_src,
                read_bytes=lambda _k: raw_bytes,
                write_bytes=store.__setitem__,
                filename="rice_test.fa",
            )


def _setup_three_repo_env(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Any, Any, Any, Any]:
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    cfg = make_three_repo_cfg()
    sens = SimpleNamespace(PREBIND_SIGNING_KEY=SecretStr(_DIRECT_HMAC))
    start, proof = mint_three_repo_proof(cfg, sens)
    return (
        cfg,
        sens,
        proof,
        build_three_repo_workspace_layout(start, "phytomni"),
    )


def _build_continuation_req(
    prior_start: Any,
    next_start: Any,
    prior_art: VerifiedPriorArtifact,
    *,
    extra_data_list: dict[str, str] | None = None,
) -> FreshStartContinuationRequest:
    return FreshStartContinuationRequest(
        prior_start=prior_start,
        next_start=next_start,
        bucket_name="phytomni",
        goal_description="Summarize Run 1 GC metrics",
        handoff_summary="Run 1 succeeded; build follow-up summary",
        prior_artifacts=(prior_art,),
        extra_data_list=extra_data_list or {},
    )


def test_continuation_stages_run1_artifacts_and_keeps_run1_immutable() -> None:
    """Continuation copies ge_delivery into Run 2 work/in without mutating."""
    run1_bytes = b"gene\tgc\nOs01g0100100\t0.54\n"
    run1_sha = hashlib.sha256(run1_bytes).hexdigest()
    extra_bytes = b"note\nfollow-up\n"
    delivery_key = build_delivery_object_key(
        owner_id="user-a",
        run_id="run-1",
        group_id="formal",
        revision=1,
        sha256_hex=run1_sha,
        filename="gc_orf_summary.tsv",
    )
    prior_start = replace(make_start("user-a", "11223344"), attempt_seq=1)
    next_start = replace(make_start("user-a", "55667788"), attempt_seq=2)
    run1_work = (
        build_three_repo_workspace_layout(prior_start, "phytomni").out_key
        + "gc_orf_summary.tsv"
    )
    extra_src = "agent_data/user_data/user-a/inputs/notes.txt"
    store: dict[str, bytes] = {
        delivery_key: run1_bytes,
        run1_work: run1_bytes,
        extra_src: extra_bytes,
    }
    writes: list[str] = []

    def _write(key: str, data: bytes) -> None:
        writes.append(key)
        store[key] = data

    prior_art = VerifiedPriorArtifact(
        delivery_key=delivery_key,
        obs_path=f"/obs/phytomni/{delivery_key}",
        sha256=run1_sha,
        description="Run 1 GC & ORF summary table",
        source_start_digest=start_key_digest(prior_start),
    )
    plan = build_fresh_start_artifact_seeded_continuation(
        _build_continuation_req(
            prior_start,
            next_start,
            prior_art,
            extra_data_list={f"phytomni:/{extra_src}": "Extra user note"},
        ),
        read_bytes=store.__getitem__,
        write_bytes=_write,
        read_staged_bytes=store.__getitem__,
    )
    assert len(plan.staged_inputs) == 2
    assert plan.staged_inputs[0].staged_key == (
        f"{plan.next_layout.in_key}{run1_sha[:12]}-gc_orf_summary.tsv"
    )
    assert plan.staged_inputs[1].staged_key == (
        f"{plan.next_layout.in_key}"
        f"{hashlib.sha256(extra_bytes).hexdigest()[:12]}-notes.txt"
    )
    assert store[plan.staged_inputs[0].staged_key] == run1_bytes
    assert store[plan.staged_inputs[1].staged_key] == extra_bytes
    assert writes == [
        plan.staged_inputs[0].staged_key,
        plan.staged_inputs[1].staged_key,
    ]
    assert store[delivery_key] == run1_bytes and store[run1_work] == run1_bytes

    task_doc = yaml.safe_load(plan.task_yaml)
    assert validate_three_repo_data_list_paths(
        task_doc["data_list"], working_dir=task_doc["working_dir"]
    ) == (
        plan.staged_inputs[0].staged_obs_path,
        plan.staged_inputs[1].staged_obs_path,
    )


def test_continuation_rejects_drift_and_incomplete_callbacks() -> None:
    """Continuation fails closed on delivery drift or unpaired callbacks."""
    run1_bytes = b"gene\tgc\nOs01g0100100\t0.54\n"
    run1_sha = hashlib.sha256(run1_bytes).hexdigest()
    delivery_key = build_delivery_object_key(
        owner_id="user-a",
        run_id="run-1",
        group_id="formal",
        revision=1,
        sha256_hex=run1_sha,
        filename="gc_orf_summary.tsv",
    )
    prior_start = replace(make_start("user-a", "11223344"), attempt_seq=1)
    next_start = replace(make_start("user-a", "55667788"), attempt_seq=2)
    prior_art = VerifiedPriorArtifact(
        delivery_key=delivery_key,
        obs_path=f"/obs/phytomni/{delivery_key}",
        sha256=run1_sha,
        description="Run 1 summary",
        source_start_digest=start_key_digest(prior_start),
    )
    bare_req = _build_continuation_req(prior_start, next_start, prior_art)
    store = {delivery_key: b"tampered"}
    with pytest.raises(
        ThreeRepoRuntimeError, match="prior_artifact_digest_drift"
    ):
        build_fresh_start_artifact_seeded_continuation(
            bare_req,
            read_bytes=store.__getitem__,
            write_bytes=store.__setitem__,
        )
    with pytest.raises(
        ThreeRepoRuntimeError, match="incomplete_staging_callbacks"
    ):
        build_fresh_start_artifact_seeded_continuation(
            bare_req, read_bytes=store.__getitem__
        )


def test_validate_data_list_and_submit_payload_fail_fast(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fail fast on external data_list; allow staged work/in paths."""
    cfg, sens, proof, layout = _setup_three_repo_env(monkeypatch)
    wd = layout.working_dir_obs_path

    assert not validate_three_repo_data_list_paths([], working_dir=wd)
    staged_path = f"{layout.input_dir_obs_path}/0123456789ab-rice_test.fa"
    assert validate_three_repo_data_list_paths(
        [f"{staged_path}: FA"], working_dir=wd
    ) == (staged_path,)
    for bad_list in (
        ["/obs/phytomni/agent_data/user_data/user-a/inputs/rice_test.fa: FA"],
        [f"{wd}2/in/rice_test.fa: Sibling prefix"],
        [f"{wd}/../inputs/rice_test.fa: Traversal"],
        ["obs://phytomni/agent_data/x.fa: Unnormalized"],
        ["relative/path.fa: Relative"],
        [f"{wd}/in/bad\x00.fa: Control"],
    ):
        with pytest.raises(
            ThreeRepoRuntimeError, match="data_list_outside_working_dir"
        ):
            validate_three_repo_data_list_paths(bad_list, working_dir=wd)

    with pytest.raises(ThreeRepoRuntimeError, match="invalid_data_list"):
        validate_three_repo_data_list_paths("not-a-list", working_dir=wd)
    bad_entries: Any = [123]
    with pytest.raises(ThreeRepoRuntimeError, match="invalid_data_list"):
        validate_three_repo_data_list_paths(bad_entries, working_dir=wd)
    with pytest.raises(ThreeRepoRuntimeError, match="invalid_working_dir"):
        validate_three_repo_data_list_paths([], working_dir="relative/work")
    with pytest.raises(ThreeRepoRuntimeError, match="working_dir_traversal"):
        validate_three_repo_data_list_paths([], working_dir="/obs/../work")

    # AnalystGraphMixin._submit_payload rejects external data_list early.
    monkeypatch.setattr(
        analyst_graph, "get_prompt", lambda *_a, **_kw: '{"ok": true}'
    )
    mixin_cls = analyst_graph.AnalystGraphMixin
    submit_payload = getattr(mixin_cls, "_submit_payload")
    harness = SimpleNamespace(
        analyst_config=cfg,
        sensitive_config=sens,
        _processed_data_list=getattr(mixin_cls, "_processed_data_list"),
        _submit_meta=getattr(mixin_cls, "_submit_meta"),
    )
    base_state: dict[str, Any] = {
        "goal_description": "Compute GC content",
        "plan": "Run python script",
        "tool_usages": "",
        "genome_prebind_proof": proof,
        "data_list": {
            "/obs/phytomni/agent_data/user_data/user-a/inputs/rice_test.fa": (
                "External input"
            )
        },
    }
    with pytest.raises(
        PrebindRequiredError, match="data_list_outside_working_dir"
    ):
        submit_payload(harness, base_state, layout.output_dir_obs_path)

    rendered = yaml.safe_load(
        submit_payload(
            harness,
            {**base_state, "data_list": {staged_path: "Staged input"}},
            layout.output_dir_obs_path,
        )
    )
    assert rendered["working_dir"] == wd
    assert rendered["output_dir"] == layout.output_dir_obs_path
    assert rendered["data_list"] == [f"{staged_path}: Staged input"]
    assert not iso_submit.validate_profiled_data_list(
        ["/obs/phytomni/agent_data/inputs/rice.fa: Legacy"],
        working_dir="/obs",
        profile="legacy",
    )


@pytest.mark.asyncio
async def test_three_repo_sdk_fallback_precreates_three_keep_markers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify direct OBS SDK fallback writes work, work/in, work/out .keep."""
    cfg, sens, proof, layout = _setup_three_repo_env(monkeypatch)
    sdk_keys: list[str] = []

    def _put_content(**kwargs: Any) -> Any:
        sdk_keys.append(str(kwargs["objectKey"]))
        return SimpleNamespace(status=200)

    sdk_client = SimpleNamespace(putContent=_put_content)

    async def _run_obs(_profile: Any, fn: Any) -> Any:
        return fn(sdk_client)

    monkeypatch.setattr(analysis_storage, "relay_mode_enabled", lambda: False)
    monkeypatch.setattr(
        analysis_storage,
        "current_outbound_runtime",
        lambda: SimpleNamespace(obs=SimpleNamespace(run=_run_obs)),
    )
    out_dir = await analysis_storage.ensure_run_output_dir(
        cfg,
        "sdk_markers",
        RunIdentity.create(user_id="user-a", scope="sdk_markers"),
        obsfs_mount_root="/nonexistent-obs-mount-root",
        prebind_proof=proof,
        now_epoch=BASE_NOW,
        sensitive_config=sens,
    )
    assert out_dir == layout.output_dir_obs_path
    assert sdk_keys == [
        f"{layout.work_key}.keep",
        f"{layout.in_key}.keep",
        f"{layout.out_key}.keep",
    ]
