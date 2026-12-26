# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for dual-profile cutover freeze, delivery view, and relay ops."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from mcp.shared.exceptions import McpError
from pydantic import SecretStr
from tests.unit.genome_execution._admission_helpers import BASE_NOW
from tests.unit.genome_execution.test_three_repo_execution import (
    make_three_repo_cfg,
    mint_three_repo_proof,
)

from mcp_server_phytomni.agents.analyst import task_ops
from mcp_server_phytomni.agents.shared import analysis_storage
from mcp_server_phytomni.contracts.genome_delivery import (
    Actor,
    ConsumerNegotiation,
    RunView,
    project,
)
from mcp_server_phytomni.contracts.genome_execution import (
    THREE_REPO_PLATFORM_ENFORCEMENT,
    THREE_REPO_REQUIRED_RESIDUAL_RISKS,
)
from mcp_server_phytomni.runtime.genome_execution.cutover import (
    CandidateInputs,
    SignOffStatus,
    ThreeRepoInputs,
    evaluate_candidate_freeze,
    evaluate_three_repo_freeze,
)
from mcp_server_phytomni.runtime.genome_execution.three_repo_runtime import (
    build_three_repo_workspace_layout,
)
from mcp_server_phytomni.storage import obs_relay_ops
from mcp_server_phytomni.storage.obs_relay_ops import ObsAccessOptions
from mcp_server_phytomni.storage.path_policy import RunIdentity

pytestmark = pytest.mark.unit

_DIRECT_HMAC = "persistent-direct-hmac-secret-012345"
_PROBE_SHA = "06930f267f56d5afd1717dae5a22ea0eae246f71ad56414cd00a9a60036c5c06"


def test_dual_profile_cutover_freeze_and_delivery_projection() -> None:
    """Verify evaluate_three_repo_freeze never falsifies hard A20."""
    base = CandidateInputs(
        candidate_commit="1" * 40,
        bot_wheel_sha256="2" * 64,
        runtime_bundle_sha256="3" * 64,
        contract_version="1.0.0",
        policy_version="policy-three-repo-v1",
        consumer_versions=(("web", "0.1.5"), ("manuscript", "1.0.0")),
        missing_offline_cases=frozenset(),
        bot_wheel_checked=True,
        runtime_bundle_checked=True,
        platform_backfill_blocked=False,
        retirement_rehearsed=True,
        live_a20_verified=False,
        sign_offs=SignOffStatus(
            web_consumer=True,
            manuscript_consumer=True,
            ops_owner=False,
            platform_owner=False,
        ),
    )
    hard = evaluate_candidate_freeze(base)
    assert hard.release_allowed is False
    assert hard.a20_status == "unverified"
    assert "platform_backfill_unblocked" in hard.blocking_reasons

    ok_three = evaluate_three_repo_freeze(
        ThreeRepoInputs(
            base=base,
            empirical_probe_digest=_PROBE_SHA,
            live_three_repo_delivery_verified=True,
            residual_risks_acknowledged=True,
            acknowledged_residual_risks=THREE_REPO_REQUIRED_RESIDUAL_RISKS,
            release_owner_signed=True,
        )
    )
    assert ok_three.three_repo_release_allowed is True
    assert ok_three.full_hard_isolated_release_allowed is False
    assert ok_three.a20_hard_isolation_status == "unverified"
    assert ok_three.a20_three_repo_delivery_status == "verified"
    assert ok_three.platform_enforcement == THREE_REPO_PLATFORM_ENFORCEMENT
    assert not ok_three.blocking_reasons

    falsified = evaluate_three_repo_freeze(
        ThreeRepoInputs(
            base=base._replace(live_a20_verified=True),
            empirical_probe_digest=_PROBE_SHA,
            live_three_repo_delivery_verified=True,
            residual_risks_acknowledged=True,
            acknowledged_residual_risks=THREE_REPO_REQUIRED_RESIDUAL_RISKS,
            release_owner_signed=True,
        )
    )
    assert falsified.three_repo_release_allowed is False
    assert falsified.full_hard_isolated_release_allowed is False
    assert falsified.a20_hard_isolation_status == "unverified"
    assert "hard_isolation_falsification_forbidden" in (
        falsified.blocking_reasons
    )

    bad_three = evaluate_three_repo_freeze(
        ThreeRepoInputs(
            base=base._replace(sign_offs=SignOffStatus()),
            empirical_probe_digest="bad-hex",
            live_three_repo_delivery_verified=False,
            residual_risks_acknowledged=False,
            acknowledged_residual_risks=("logical_subdir_shared_pvc",),
            release_owner_signed=False,
        )
    )
    assert bad_three.three_repo_release_allowed is False
    assert {
        "invalid_empirical_probe_digest",
        "live_three_repo_delivery_unverified",
        "residual_risks_unacknowledged",
        "required_residual_risks_incomplete",
        "three_repo_signoff_incomplete",
    } <= set(bad_three.blocking_reasons)

    v2_consumer = ConsumerNegotiation(
        consumer_id="web",
        supports_correction_invalidation=True,
        contract_version="1.0.0",
        supports_late_delivery_link=True,
        confirmed_compatible=True,
        supports_independent_axes=True,
        supports_separated_groups=True,
    )
    run_view = RunView(
        run_id="r1",
        owner_id="owner-1",
        original_run_status="completed",
        deployment_profile="three_repo_enforced",
        residual_risks=THREE_REPO_REQUIRED_RESIDUAL_RISKS,
    )
    owner_wire = project(
        run_view,
        Actor(actor_id="owner-1", role="owner", consumer=v2_consumer),
    ).to_wire_dict()
    assert owner_wire["deployment_profile"] == "three_repo_enforced"
    assert set(owner_wire["residual_risks"]) == set(
        THREE_REPO_REQUIRED_RESIDUAL_RISKS
    )
    outsider_wire = project(
        run_view,
        Actor(actor_id="eve", role="outsider", consumer=v2_consumer),
    ).to_wire_dict()
    assert "deployment_profile" not in outsider_wire
    assert "residual_risks" not in outsider_wire


@pytest.mark.asyncio
async def test_three_repo_relay_storage_precreates_obsfs_dirs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Cover relay .keep pre-creation leaving real obsfs directories."""
    monkeypatch.setenv("PREBIND_SIGNING_KEY", _DIRECT_HMAC)
    cfg = make_three_repo_cfg()
    sens = SimpleNamespace(PREBIND_SIGNING_KEY=SecretStr(_DIRECT_HMAC))
    start, proof = mint_three_repo_proof(cfg, sens)
    layout = build_three_repo_workspace_layout(start, "phytomni")
    mount_root = tmp_path / "obs"
    (mount_root / "phytomni").mkdir(parents=True)
    put_paths: list[str] = []

    async def _put_obs_object(path: str, data: bytes, **_kw: Any) -> None:
        assert not data
        put_paths.append(path)
        obs_relay_ops.put_object_bytes(
            "phytomni",
            path,
            data,
            access=ObsAccessOptions(mount_root=str(mount_root)),
        )

    fake_relay = SimpleNamespace(put_obs_object=_put_obs_object)
    monkeypatch.setattr(analysis_storage, "relay_mode_enabled", lambda: True)
    monkeypatch.setattr(
        analysis_storage, "current_relay_client", lambda: fake_relay
    )
    identity = RunIdentity.create(user_id="user-a", scope="relay_markers")
    out_dir = await analysis_storage.ensure_run_output_dir(
        cfg,
        "relay_markers",
        identity,
        prebind_proof=proof,
        now_epoch=BASE_NOW,
        sensitive_config=sens,
    )
    assert out_dir == layout.output_dir_obs_path
    assert put_paths == [
        f"/obs/phytomni/{layout.work_key}.keep",
        f"/obs/phytomni/{layout.out_key}.keep",
    ]
    work_fs = mount_root / "phytomni" / layout.work_key.rstrip("/")
    out_fs = mount_root / "phytomni" / layout.out_key.rstrip("/")
    assert work_fs.is_dir() is True
    assert work_fs.is_file() is False
    assert (work_fs / ".keep").is_file() is True
    assert out_fs.is_dir() is True
    assert out_fs.is_file() is False
    assert (out_fs / ".keep").is_file() is True


@pytest.mark.asyncio
async def test_three_repo_task_instances_relay_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cover relay task_instances call path and direct HTTP error handling."""

    async def _get_json(path: str, **_kw: Any) -> dict[str, Any]:
        return {"path": path, "instances": []}

    relay_stub = SimpleNamespace(get_json=_get_json)
    monkeypatch.setattr(task_ops, "relay_mode_enabled", lambda: True)
    monkeypatch.setattr(task_ops, "current_relay_client", lambda: relay_stub)
    res = await task_ops.task_instances("job-7", compute_resource="small")
    assert res["path"] == "analysis/job-7/tasks/analyst-agents-small/instances"

    monkeypatch.setattr(task_ops, "relay_mode_enabled", lambda: False)

    async def _bad_req(_c: Any, _r: Any, _rt: Any) -> httpx.Response:
        return httpx.Response(500)

    async def _tok(**_kw: Any) -> str:
        return "iam-tok"

    monkeypatch.setattr(task_ops, "get_token", _tok)
    monkeypatch.setattr(task_ops, "request_response_with_retries", _bad_req)
    monkeypatch.setattr(
        task_ops, "current_outbound_http_client", lambda _p: object()
    )
    with pytest.raises(McpError, match="Failed to check task instances"):
        await task_ops.task_instances(
            "job-7", analysis_url="https://ei.test/jobs"
        )
