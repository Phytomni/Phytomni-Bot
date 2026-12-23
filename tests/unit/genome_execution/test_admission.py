# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Boundary tests for prebind proofs, startup barriers, and supervision."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
from mcp.shared.exceptions import McpError
from pydantic import SecretStr
from tests.support.http_fakes import open_asgi_client
from tests.support.relay_fakes import (
    build_relay_app,
    patch_mock_transport,
    relay_key_factory,
)

import mcp_server_phytomni.runtime.genome_execution as ge
from mcp_server_phytomni.api.relay import forward as relay_forward
from mcp_server_phytomni.api.relay import routes as relay_routes
from mcp_server_phytomni.common import relay_client as rc
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    Binding,
    Capability,
    CapabilityName,
    Policy,
    Requirement,
    RetentionPolicy,
    negotiate,
)
from mcp_server_phytomni.storage.path_policy import (
    IdFactory,
    RunIdentity,
    StartKey,
    create_start_key,
)

pytestmark = pytest.mark.unit
DIGEST_A, DIGEST_B, DIGEST_C, DIGEST_D = (
    "a" * 64,
    "b" * 64,
    "c" * 64,
    "d" * 64,
)
IMAGE_A, BASE_NOW = f"sha256:{DIGEST_C}", 1_766_534_400
_CAPS = tuple(
    sorted(
        cap.value
        for cap in CapabilityName
        if cap
        not in {
            CapabilityName.QUOTA_ENFORCEMENT,
            CapabilityName.SUPERVISION_SIGNALING,
        }
    )
)


def _start(owner_id: str = "user-a", token: str = "11223344") -> StartKey:
    fac = IdFactory(
        now=lambda: datetime(2026, 12, 24, 1, 2, 3, tzinfo=UTC),
        token_factory=lambda _: token,
    )
    return create_start_key(
        RunIdentity.create(owner_id, "run", id_factory=fac),
        child_label="analyst",
        id_factory=fac,
    )


def _binding(
    *, sup_req: bool = False, retry: str = "platform_controlled"
) -> tuple[Requirement, Binding]:
    caps = (*_CAPS, "supervision_signaling") if sup_req else _CAPS
    ret = RetentionPolicy(
        success_workspace_hours=48,
        failed_workspace_days=14,
        supervision_features_days=10,
        supervision_aggregates_days=45,
        continuation_material_days=14,
    )
    pol = Policy(
        policy_version="policy-admission-v1",
        authorized_tiers=("small", "medium"),
        stop_reserve_seconds=120,
        delivery_reserve_seconds=180,
        parent_deadline_seconds=3600,
        min_remote_dispatch_seconds=60,
        max_remote_execution_seconds=1800,
        late_delivery_window_seconds=600,
        latest_source_selection_offset_seconds=240,
        late_delivery_max_attempts=2,
        storage_quota_enabled=False,
        quota_policy_version=None,
        retention=ret,
        policy_digest=DIGEST_A,
    ).with_digest()
    common: dict[str, Any] = {
        "contract_name": CONTRACT_NAME,
        "contract_generation": CONTRACT_GENERATION,
        "bot_version": "1.0.0",
        "runtime_version": "rt-1.0.0",
        "app_version": "app-1.0.0",
        "app_spec": "field_spec_a",
        "app_id": "op-medium-app-v1",
        "app_spec_digest": DIGEST_A,
        "runtime_manifest_digest": DIGEST_B,
        "image_digest": IMAGE_A,
        "mount_isolation_mode": "exclusive_volume_enforced",
        "identity_isolation_mode": "platform_mediated_no_direct_cred",
        "snapshot_mode": "private_parent_same_instance",
        "retry_controller": retry,
        "publication_protocol": "separated_verified_v1",
        "time_unit": "minutes",
    }
    req = Requirement(
        **common,
        requested_tier="medium",
        required_capabilities=caps,
        supervision_required=sup_req,
        policy=pol,
    )
    cap = Capability(
        **common,
        proven_capabilities=caps,
        supervision_state="ready" if sup_req else "disabled",
        supported_tiers=("small", "medium"),
        quota_policy_version=None,
        compatibility_voucher=None,
    )
    binding = negotiate(req, cap)
    assert binding.allowed
    return req, binding


def _mapping(
    *,
    retry: str = "platform_controlled",
    caps: tuple[str, ...] = _CAPS,
    **kw: Any,
) -> ge.AppMapping:
    base = ge.AppMapping(
        "medium",
        "op-medium-app-v1",
        "field_spec_a",
        "app-1.0.0",
        DIGEST_A,
        DIGEST_B,
        IMAGE_A,
        retry,
        caps,
    )
    return base._replace(**kw) if kw else base


def _barrier(
    view: ge.View,
    mapping: ge.AppMapping,
    *,
    mode: str = ge.STORAGE_PLATFORM_VOLUME,
    **kw: Any,
) -> ge.StartupBarrierEvidence:
    base = ge.StartupBarrierEvidence(
        True,
        False,
        view.mounts,
        mode,
        False,
        False,
        True,
        mapping.app_id,
        mapping.app_spec,
        mapping.app_version,
        mapping.app_spec_digest,
        mapping.runtime_manifest_digest,
        mapping.image_digest,
        mapping.compute_resource,
        "platform_mediated_no_direct_cred",
        "exclusive_volume_enforced",
        mapping.retry_controller,
        view.start.generation,
        False,
        True,
    )
    return base._replace(**kw) if kw else base


def _view(binding: Binding, start: StartKey) -> ge.View:
    return ge.layout(
        binding, start, options=ge.LayoutOptions(runtime_version="rt-1.0.0")
    )


def _resign(view: ge.View) -> ge.View:
    return view._replace(
        digest=f"sha256:{canonical_sha256(view.to_canonical_body())}"
    )


def _ready_pair(
    *,
    mode: str = ge.STORAGE_PLATFORM_VOLUME,
    auth: ge.TrustedAuthority | None = None,
    sup_req: bool = False,
) -> tuple[StartKey, Requirement, Binding, ge.View, ge.AppMapping, ge.Proof]:
    start, (req, binding) = _start(), _binding(sup_req=sup_req)
    view, mapping = _view(binding, start), _mapping(
        caps=req.required_capabilities
    )
    barrier = _barrier(view, mapping, mode=mode)
    opts = ge.PrebindOptions(
        auth, None, mapping, barrier, BASE_NOW, 300, req.required_capabilities
    )
    return (
        start,
        req,
        binding,
        view,
        mapping,
        ge.prebind(start, binding, options=opts),
    )


def _hooks(
    mapping: ge.AppMapping,
    log: list[str],
    sealed: list[tuple[str, ...]],
    *,
    with_launch: bool = True,
) -> ge.StageHooks:
    def _stage(_v: ge.View, _p: ge.PrebindProof) -> ge.StageCounts:
        log.append("stage")
        return ge.StageCounts(1, 2, 1, ("staged/meta.yaml", "staged/dir/"))

    def _seal(
        _s: StartKey, refs: tuple[str, ...], _r: tuple[str, ...]
    ) -> None:
        sealed.append(refs)

    return ge.StageHooks(
        lambda: mapping,
        _stage,
        lambda _v, _p: log.append("forward"),
        _seal,
        (lambda _v, _p: log.append("launch")) if with_launch else None,
    )


def _prebind_body(
    start: StartKey, digest: str, tier: str = "medium", ttl: int = 300
) -> dict[str, Any]:
    return {
        "start": start.to_dict(),
        "compute_resource": tier,
        "contract_name": CONTRACT_NAME,
        "contract_generation": CONTRACT_GENERATION,
        "binding_digest": digest,
        "ttl_seconds": ttl,
    }


def _check_admit(
    view: ge.View, proof: ge.Proof, binding: Binding, **kw: Any
) -> Any:
    return ge.admit(view, proof, binding, options=ge.AdmissionOptions(**kw))


def _assert_rejected(
    view: ge.View, proof: ge.Proof, binding: Binding, reason: str, **kw: Any
) -> None:
    res = _check_admit(view, proof, binding, now=BASE_NOW, **kw)
    assert not res.allowed and reason in res.rejection_reasons


def test_admission_boundary() -> None:
    """Enforce zero side effects on prebind failure and seal on late drift."""
    start, req, binding, view, mapping, valid = _ready_pair()
    bad = ge.prebind(
        start,
        binding,
        options=ge.PrebindOptions(
            mapping=mapping, now=BASE_NOW, required_capabilities=("miss",)
        ),
    )
    prebind_failed = _check_admit(
        view, bad, binding, now=BASE_NOW, requirement=req
    )
    obs = _barrier(
        view, mapping, pre_execution_enforced=False, observe_only=True
    )
    observe_only = _check_admit(
        view,
        valid._replace(barrier=obs),
        binding,
        now=BASE_NOW,
        requirement=req,
    )
    assert not prebind_failed.allowed and not observe_only.allowed

    log: list[str] = []
    sealed: list[tuple[str, ...]] = []
    early = ge.run_prebound_stage(
        view,
        bad,
        binding,
        _hooks(mapping, log, sealed),
        options=ge.StageOptions(now=BASE_NOW, requirement=req),
    )
    assert (early.directories, early.meta_writes, early.grants) == (0, 0, 0)
    assert not early.staged and not early.forwarded and not early.ran_user_code
    assert not log and not sealed

    drifted = mapping._replace(app_id="op-medium-app-v2-drifted")
    late = ge.run_prebound_stage(
        view,
        valid,
        binding,
        _hooks(drifted, log, sealed),
        options=ge.StageOptions(now=BASE_NOW, requirement=req),
    )
    assert late.staged and not late.forwarded and not late.ran_user_code
    assert late.quarantined and late.reconciliation_required
    assert (late.directories, late.meta_writes, late.grants) == (1, 2, 1)
    assert log == ["stage"] and sealed == [late.sealed_artifacts]


@pytest.mark.parametrize(
    "mode", sorted(ge.ACCEPTABLE_STORAGE_ENFORCEMENT_MODES)
)
def test_admit_happy_path_both_storage_modes(mode: str) -> None:
    """Both scoped grants and platform-held restricted volumes are admitted."""
    _s, req, binding, view, mapping, proof = _ready_pair(mode=mode)
    res = _check_admit(
        view,
        proof,
        binding,
        now=BASE_NOW + 10,
        requirement=req,
        live_mapping=mapping,
    )
    assert (
        res.allowed and res.permit_id and res.permit_id.startswith("permit-")
    )
    assert res.storage_enforcement_mode == mode
    assert res.supervision_mode == "native_only" and res.to_dict()["allowed"]
    log: list[str] = []
    out = ge.run_prebound_stage(
        view,
        proof,
        binding,
        _hooks(mapping, log, [], with_launch=False),
        options=ge.StageOptions(now=BASE_NOW, requirement=req),
    )
    assert out.staged and out.forwarded and not out.ran_user_code
    assert log == ["stage", "forward"]


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("storage_enforcement_mode", "shared_key", "storage_mode_invalid"),
        ("has_wider_direct_access", True, "storage_wider_direct_access"),
        ("has_proxy_write_bypass", True, "storage_proxy_write_bypass"),
        (
            "covers_create_replace_overwrite_delete_read_list",
            False,
            "storage_permissions_incomplete",
        ),
        ("pre_execution_enforced", False, "barrier_not_pre_execution"),
        ("observe_only", True, "barrier_observe_only"),
        (
            "actual_identity_mode",
            "shared_long_lived_cred",
            "barrier_identity_mode_invalid",
        ),
        (
            "actual_mount_mode",
            "shared_writable_unenforced",
            "barrier_mount_mode_invalid",
        ),
        (
            "actual_retry_controller",
            "uncontrolled_native",
            "barrier_retry_controller_invalid",
        ),
        ("actual_app_id", "op-other", "barrier_app_id_mismatch"),
        ("actual_app_spec", "field_spec_b", "barrier_app_spec_mismatch"),
        ("actual_app_version", "app-2.0.0", "barrier_app_version_mismatch"),
        (
            "actual_app_spec_digest",
            DIGEST_D,
            "barrier_app_spec_digest_mismatch",
        ),
        (
            "actual_runtime_manifest_digest",
            DIGEST_D,
            "barrier_runtime_manifest_digest_mismatch",
        ),
        (
            "actual_image_digest",
            f"sha256:{DIGEST_D}",
            "barrier_image_digest_mismatch",
        ),
        ("actual_tier", "large", "barrier_tier_mismatch"),
        ("actual_generation", 99, "barrier_generation_mismatch"),
        (
            "underlying_storage_enforced",
            False,
            "underlying_storage_not_enforced",
        ),
    ],
)
def test_admit_rejects_barrier_violations(
    field: str, value: Any, reason: str
) -> None:
    """Reject every startup-barrier drift, bypass, and observe-only mode."""
    _s, req, binding, view, mapping, proof = _ready_pair()
    bad = proof._replace(barrier=_barrier(view, mapping, **{field: value}))
    _assert_rejected(view, bad, binding, reason, requirement=req)


def test_admit_rejects_view_binding_mount_and_retry_edges() -> None:
    """Reject invalid inputs, tampered views, F mounts, and native retry."""
    _s, req, binding, view, mapping, proof = _ready_pair()
    assert not ge.admit(cast(Any, "x"), proof, binding).allowed
    assert not ge.admit(view, cast(Any, "x"), binding).allowed
    assert not ge.admit(view, proof._replace(barrier=None), binding).allowed
    for bad_v in (
        _resign(view._replace(binding_digest=DIGEST_D)),
        _resign(view._replace(contract_name="other")),
        _resign(view._replace(domains=view.domains[:2])),
        _resign(
            view._replace(
                domains=(
                    view.domains[0]._replace(readonly=False),
                    *view.domains[1:],
                )
            )
        ),
        view._replace(root="/isolated_workspaces/hijacked"),
    ):
        assert not _check_admit(bad_v, proof, binding, now=BASE_NOW).allowed
    rt_v = _resign(view._replace(runtime_manifest_digest=DIGEST_D))
    _assert_rejected(rt_v, proof, binding, "runtime_manifest_digest_mismatch")
    bad_req = req.model_copy(update={"app_id": "other-app"})
    _assert_rejected(
        view,
        proof,
        binding,
        "requirement_app_id_mismatch",
        requirement=bad_req,
    )
    extra_f = (
        *view.mounts,
        ge.MountRequest("d", "F", "/f", view.work_root, False),
    )
    bad_m = proof._replace(
        barrier=_barrier(view, mapping, actual_mounts=extra_f)
    )
    _assert_rejected(view, bad_m, binding, "barrier_mounts_mismatch")

    _assert_bot_exclusive_retry()


def _assert_bot_exclusive_retry() -> None:
    start2 = _start(token="55667788")
    req2, b2 = _binding(retry="bot_exclusive_native_off")
    v2, m2 = _view(b2, start2), _mapping(retry="bot_exclusive_native_off")
    p2 = ge.prebind(
        start2,
        b2,
        options=ge.PrebindOptions(
            mapping=m2, barrier=_barrier(v2, m2), now=BASE_NOW
        ),
    )
    assert not _check_admit(v2, p2, b2, now=BASE_NOW).allowed
    b_off = _barrier(v2, m2, native_auto_retry_disabled=True)
    assert _check_admit(
        v2, p2._replace(barrier=b_off), b2, now=BASE_NOW, requirement=req2
    ).allowed


def test_proof_tampering_expiry_and_prebind_edges() -> None:
    """Cover proof verification, expiry, and prebind rejections."""
    start, _r, binding, view, mapping, proof = _ready_pair()
    assert proof.prebind is not None and proof.start == start
    assert not _check_admit(
        view, proof, binding, now=proof.prebind.expires_at
    ).allowed
    assert not _check_admit(view, proof, binding, now=BASE_NOW - 1).allowed
    assert (
        "proof_expired"
        in ge.run_prebound_stage(
            view,
            proof,
            binding,
            _hooks(mapping, [], []),
            options=ge.StageOptions(now=proof.prebind.expires_at),
        ).rejection_reasons
    )
    forged = ge.prebind(
        start,
        binding,
        options=ge.PrebindOptions(
            authority=ge.TrustedAuthority(
                "direct-local", "direct_trusted_mapping", b"x" * 32
            ),
            mapping=mapping,
            barrier=proof.barrier,
            now=BASE_NOW,
        ),
    )
    assert not _check_admit(view, forged, binding, now=BASE_NOW).allowed
    caller_auth = ge.TrustedAuthority("self", "caller", b"y" * 32)
    assert not ge.prebind(
        start,
        binding,
        options=ge.PrebindOptions(
            authority=caller_auth, mapping=mapping, now=BASE_NOW
        ),
    ).ok
    short_auth = ge.TrustedAuthority("s", "direct_trusted_mapping", b"short")
    assert "proof_untrusted_authority" in ge.verify_prebind_proof(
        proof.prebind, authority=short_auth, now=BASE_NOW
    )
    tampered = proof.prebind._replace(
        schema_version=2,
        contract_name="other",
        start_key_digest=DIGEST_D,
        generation=99,
        app_version="latest",
        expires_at=BASE_NOW,
    )
    t_reasons = ge.verify_prebind_proof(
        tampered,
        authority=ge.TrustedAuthority(
            "direct-local", "direct_trusted_mapping", b"z" * 32
        ),
        now=BASE_NOW,
        expected_owner_scope="other",
    )
    assert {
        "proof_schema_mismatch",
        "proof_contract_mismatch",
        "proof_start_digest_mismatch",
        "proof_generation_mismatch",
        "proof_owner_scope_mismatch",
        "latest_fallback_forbidden",
        "proof_invalid_window",
    } <= set(t_reasons)
    other_v = _view(binding, _start("user-b", "99887766"))
    assert (
        "proof_start_mismatch"
        in _check_admit(
            other_v, proof, binding, now=BASE_NOW
        ).rejection_reasons
    )
    assert (
        "caller_app_id_untrusted"
        in ge.prebind(
            start,
            binding,
            options=ge.PrebindOptions(
                mapping=mapping, caller_app_id="x", now=BASE_NOW
            ),
        ).rejection_reasons
    )
    assert (
        "missing_trusted_mapping"
        in ge.prebind(
            start, binding, options=ge.PrebindOptions(now=BASE_NOW)
        ).rejection_reasons
    )
    assert (
        "invalid_prebind_ttl"
        in ge.prebind(
            start,
            binding,
            options=ge.PrebindOptions(
                mapping=mapping, ttl_seconds=0, now=BASE_NOW
            ),
        ).rejection_reasons
    )
    bad_map = _mapping(
        app_version="latest",
        app_spec_digest="bad",
        runtime_manifest_digest="bad",
        image_digest="bad",
    )
    assert {
        "latest_fallback_forbidden",
        "invalid_app_spec_digest",
        "invalid_runtime_manifest_digest",
        "invalid_image_digest",
    } <= set(
        ge.prebind(
            start,
            binding,
            options=ge.PrebindOptions(mapping=bad_map, now=BASE_NOW),
        ).rejection_reasons
    )
    disallowed = binding.model_copy(
        update={
            "allowed": False,
            "digest": None,
            "rejection_reasons": ("x",),
            "compatibility_mode": "rejected",
        }
    )
    assert not ge.prebind(
        start,
        disallowed,
        options=ge.PrebindOptions(mapping=mapping, now=BASE_NOW),
    ).ok
    assert not ge.prebind(
        cast(Any, "x"),
        cast(Any, "x"),
        options=ge.PrebindOptions(now=cast(Any, True)),
    ).ok


def test_prebind_roundtrip_and_platform_edges() -> None:
    """Verify strict DTO roundtrip hides keys and rejects malformed inputs."""
    secret = b"ultra-secret-operator-key-012345"
    op_auth = ge.TrustedAuthority("op-1", "relay_operator", secret)
    assert secret.decode() not in repr(op_auth)
    start, _r, binding, _v, _m, proof = _ready_pair(auth=op_auth)
    assert proof.prebind is not None and binding.digest is not None
    encoded = proof.prebind.to_dict()
    assert secret.decode() not in json.dumps(encoded)
    assert ge.PrebindProof.from_dict(encoded) == proof.prebind
    for raw in (
        "x",
        {**encoded, "extra": 1},
        {**encoded, "schema_version": True},
        {**encoded, "app_id": ""},
        {**encoded, "start": {"bad": 1}},
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.PrebindProof.from_dict(raw)
    for bad_tier, app_ids in (
        ("gpu", {"medium": "op-m"}),
        ("medium", {"medium": "latest"}),
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.resolve_operator_app_mapping(bad_tier, app_ids)
    for raw_b in (
        b"{bad",
        b"[]",
        json.dumps(_prebind_body(start, binding.digest, ttl=0)).encode(),
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.mint_relay_prebind_proof(
                raw_b,
                ge.RelayMintContext(
                    "user-a",
                    "k",
                    SimpleNamespace(APP_ID={"medium": "op-m"}),
                    BASE_NOW,
                ),
            )
    for bad_pair in (
        (b"{bad", "{}"),
        (b'{"prebind_proof": 1}', None),
        (b'{"compute_resource": "medium"}', ""),
    ):
        with pytest.raises(ge.PlatformPrebindError):
            ge.extract_relay_prebind_token(
                bad_pair[0], header_value=bad_pair[1], isolated_header=None
            )
    assert (
        ge.extract_relay_prebind_token(
            b'{"compute_resource": "medium"}',
            header_value=None,
            isolated_header=None,
        )[1]
        is None
    )


def test_supervision_all_branches_and_no_storage_bypass() -> None:
    """D11: optional off, required fail-closed, never replaces storage."""
    start, req, binding, view, mapping, proof = _ready_pair(sup_req=True)
    ch = ge.DisabledSupervisionChannel()
    assert not ch.enabled and not ch.request_stop(start, reason="t")
    assert ch.status(start, now=BASE_NOW).state == "disabled"
    sup_cfg = ge.SupervisionConfig(True, "sup-1")
    healthy = ge.SupervisionStatus(
        True,
        "ready",
        True,
        ge.start_key_digest(start),
        start.generation,
        BASE_NOW - 5,
        True,
        "sup-1",
    )
    sup_kw: dict[str, Any] = {
        "requirement": req,
        "supervision_required": True,
        "supervision_status": healthy,
        "supervision_config": sup_cfg,
    }
    assert _check_admit(view, proof, binding, now=BASE_NOW, **sup_kw).allowed
    _assert_rejected(
        view,
        proof._replace(
            barrier=_barrier(view, mapping, underlying_storage_enforced=False)
        ),
        binding,
        "underlying_storage_not_enforced",
        **sup_kw,
    )
    for bad_st, bad_cfg in (
        (healthy._replace(last_heartbeat_at=cast(Any, True)), sup_cfg),
        (healthy, ge.SupervisionConfig(True, "sup-1", cast(Any, True))),
    ):
        assert (
            "supervision_heartbeat_stale"
            in ge.evaluate_supervision(
                start,
                ge.SupervisionCheck(True, True, bad_st, bad_cfg, BASE_NOW),
            ).rejection_reasons
        )
    assert (
        "supervision_missing"
        in ge.evaluate_supervision(
            start,
            ge.SupervisionCheck(
                True, True, None, ge.SupervisionConfig(False), BASE_NOW
            ),
        ).rejection_reasons
    )
    bad_st = healthy._replace(
        enabled=False,
        state="unready",
        connected=False,
        start_digest=DIGEST_D,
        generation=99,
        channel_id="other",
        last_heartbeat_at=BASE_NOW - 99,
        underlying_storage_enforced=False,
    )
    assert {
        "underlying_storage_not_enforced",
        "supervision_disabled",
        "supervision_disconnected",
        "supervision_not_ready",
        "supervision_start_mismatch",
        "supervision_generation_mismatch",
        "supervision_channel_mismatch",
        "supervision_heartbeat_stale",
    } <= set(
        ge.evaluate_supervision(
            start, ge.SupervisionCheck(True, True, bad_st, sup_cfg, BASE_NOW)
        ).rejection_reasons
    )
    for bad_s, code in (
        (healthy._replace(state="bogus"), "unknown_supervision_state"),
        (healthy._replace(state="unknown"), "supervision_not_ready"),
        (healthy._replace(connected=False), "supervision_disconnected"),
    ):
        chk = ge.SupervisionCheck(False, True, bad_s, None, BASE_NOW)
        assert code in ge.evaluate_supervision(start, chk).rejection_reasons


def _patch_relay(
    monkeypatch: pytest.MonkeyPatch,
    app_ids: dict[str, str],
    seen: list[httpx.Request],
) -> None:
    def _handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(201, json={"id": "job-relay-1"})

    patch_mock_transport(monkeypatch, relay_forward, _handler)
    monkeypatch.setattr(
        relay_routes,
        "DeepGenomeConfig",
        lambda: SimpleNamespace(
            ANALYSIS_URL="https://analysis.test/tasks",
            ANALYSIS_REGION="cn-analysis",
            APP_ID=app_ids,
        ),
    )
    monkeypatch.setattr(relay_routes, "_prebind_now_epoch", lambda: BASE_NOW)

    async def _tok(region: object = None) -> str:
        return f"iam:{region}"

    monkeypatch.setattr(relay_routes, "get_token", _tok)


async def _assert_relay_happy(
    client: httpx.AsyncClient,
    auth: dict[str, str],
    seen: list[httpx.Request],
    start: StartKey,
    digest: str,
) -> tuple[str, dict[str, Any], ge.PrebindProof]:
    assert (
        await client.post(
            "/v1/relay/analysis/tasks",
            headers=auth,
            json={"name": "l", "compute_resource": "medium", "tool_id": "x"},
        )
    ).status_code == 201
    assert json.loads(seen[0].content) == {
        "name": "l",
        "tool_id": "op-medium-v1",
    }
    pb_base = _prebind_body(start, digest)
    for body, code in (
        ({**pb_base, "app_id": "evil"}, 400),
        (_prebind_body(_start("user-b", "22334455"), digest), 403),
    ):
        assert (
            await client.post(
                "/v1/relay/analysis/prebind", headers=auth, json=body
            )
        ).status_code == code
    pb = await client.post(
        "/v1/relay/analysis/prebind", headers=auth, json=pb_base
    )
    assert pb.status_code == 200
    proof_d = pb.json()["prebind_proof"]
    hdr = ge.encode_relay_prebind_header(ge.PrebindProof.from_dict(proof_d))
    for hdrs, body, idx, gone in (
        (
            {**auth, ge.RELAY_PREBIND_HEADER: hdr},
            {
                "name": "h",
                "compute_resource": "medium",
                "start_key": start.to_dict(),
            },
            1,
            "start_key",
        ),
        (
            auth,
            {
                "name": "b",
                "compute_resource": "medium",
                "prebind_proof": proof_d,
            },
            2,
            "prebind_proof",
        ),
    ):
        assert (
            await client.post(
                "/v1/relay/analysis/tasks", headers=hdrs, json=body
            )
        ).status_code == 201
        assert gone not in json.loads(seen[idx].content)
    return hdr, proof_d, ge.PrebindProof.from_dict(proof_d)


async def test_relay_prebind_lifecycle_drift_and_legacy_compat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise real Relay ASGI routes for prebind, drift 409, and legacy."""
    mk = relay_key_factory(tmp_path, monkeypatch, user_id="user-a")
    monkeypatch.setenv("PHYTOMNI_RELAY_AUDIT_DB_PATH", str(tmp_path / "a.db"))
    app_ids = {"small": "op-small-v1", "medium": "op-medium-v1"}
    seen: list[httpx.Request] = []
    _patch_relay(monkeypatch, app_ids, seen)
    auth = {"Authorization": f"Bearer {mk('analysis')}"}
    start, (_, binding) = _start(), _binding()
    assert binding.digest is not None
    async with open_asgi_client(
        monkeypatch, build_relay_app(), base_url="http://relay.test"
    ) as client:
        bundle = await _assert_relay_happy(
            client, auth, seen, start, binding.digest
        )
        await _assert_relay_rejections(
            client, auth, monkeypatch, app_ids, bundle
        )
        assert len(seen) == 3


async def _assert_relay_rejections(
    client: httpx.AsyncClient,
    auth: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
    app_ids: dict[str, str],
    proof_bundle: tuple[str, dict[str, Any], ge.PrebindProof],
) -> None:
    hdr, proof_d, proof_o = proof_bundle
    dr = {"name": "d", "compute_resource": "medium"}
    app_ids["medium"] = "op-medium-v2-drifted"
    assert (
        await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, ge.RELAY_PREBIND_HEADER: hdr},
            json=dr,
        )
    ).status_code == 409
    app_ids["medium"] = "op-medium-v1"
    monkeypatch.setattr(
        relay_routes, "_prebind_now_epoch", lambda: proof_o.expires_at + 1
    )
    assert (
        await client.post(
            "/v1/relay/analysis/tasks",
            headers={**auth, ge.RELAY_PREBIND_HEADER: hdr},
            json=dr,
        )
    ).status_code == 409
    monkeypatch.setattr(relay_routes, "_prebind_now_epoch", lambda: BASE_NOW)
    tampered = {**proof_d, "app_id": "op-evil"}
    cases = [
        (
            {**auth, ge.RELAY_PREBIND_HEADER: hdr},
            {**dr, "start_key": _start("user-a", "88776655").to_dict()},
            409,
        ),
        ({**auth, ge.RELAY_PREBIND_HEADER: json.dumps(tampered)}, dr, 403),
        (
            {**auth, ge.RELAY_PREBIND_HEADER: hdr},
            {**dr, "prebind_proof": tampered},
            400,
        ),
        ({**auth, ge.RELAY_ISOLATED_HEADER: "1"}, dr, 400),
        ({**auth, ge.RELAY_PREBIND_HEADER: "{bad"}, dr, 400),
    ]
    for headers, body, expected in cases:
        assert (
            await client.post(
                "/v1/relay/analysis/tasks", headers=headers, json=body
            )
        ).status_code == expected


def test_direct_and_relay_parity() -> None:
    """Direct and relay authorities enforce identical admission invariants."""
    d1 = _ready_pair(
        auth=ge.TrustedAuthority("d1", "direct_trusted_mapping", b"d" * 32)
    )
    r1 = _ready_pair(
        auth=ge.TrustedAuthority("r1", "relay_operator", b"r" * 32)
    )
    assert d1[2].digest == r1[2].digest and d1[4] == r1[4]
    assert (
        f"sha256:{canonical_sha256(d1[3].to_canonical_body())}" == d1[3].digest
    )
    da = ge.TrustedAuthority("d1", "direct_trusted_mapping", b"d" * 32)
    ra = ge.TrustedAuthority("r1", "relay_operator", b"r" * 32)
    assert _check_admit(
        d1[3], d1[5], d1[2], authority=da, now=BASE_NOW, requirement=d1[1]
    ).allowed
    assert _check_admit(
        r1[3], r1[5], r1[2], authority=ra, now=BASE_NOW, requirement=r1[1]
    ).allowed
    _assert_rejected(
        d1[3],
        r1[5],
        d1[2],
        "proof_untrusted_authority",
        authority=da,
        requirement=d1[1],
    )


async def test_relay_client_prebind_analysis(outbound_runtime: Any) -> None:
    """RelayClient.prebind_analysis calls /analysis/prebind strictly."""
    r_auth = ge.TrustedAuthority("relay-1", "relay_operator", b"r" * 32)
    start, _, binding, _, _, proof = _ready_pair(auth=r_auth)
    assert proof.prebind is not None and binding.digest is not None
    client = rc.RelayClient(
        "https://relay.test", SecretStr("k-secret"), 5.0, 0, ()
    )
    outbound_runtime.transport.enqueue(
        content=json.dumps({"prebind_proof": proof.prebind.to_dict()}).encode()
    )
    decoded = await client.prebind_analysis(
        _prebind_body(start, binding.digest)
    )
    assert decoded == proof.prebind
    req_sent = outbound_runtime.transport.requests[0]
    assert req_sent.method == "POST"
    assert str(req_sent.url) == "https://relay.test/v1/relay/analysis/prebind"
    assert req_sent.headers["Authorization"] == "Bearer k-secret"
    outbound_runtime.transport.enqueue(content=b'{"bad": true}')
    with pytest.raises(McpError) as excinfo:
        await client.prebind_analysis(_prebind_body(start, binding.digest))
    assert "k-secret" not in str(excinfo.value)
