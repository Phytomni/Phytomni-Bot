# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared synthetic builders for execution admission boundary tests."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import mcp_server_phytomni.runtime.genome_execution as ge
from mcp_server_phytomni.contracts.canonical_json import canonical_sha256
from mcp_server_phytomni.contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    Binding,
    Capability,
    CapabilityName,
    IdentityIsolationMode,
    MountIsolationMode,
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

__all__ = [
    "BASE_NOW",
    "DIGEST_A",
    "DIGEST_B",
    "DIGEST_C",
    "DIGEST_D",
    "IMAGE_A",
    "MODE_PAIRINGS",
    "make_barrier",
    "make_binding",
    "make_mapping",
    "make_start",
    "make_view",
    "prebind_body",
    "ready_pair",
    "resign_view",
    "stage_hooks",
]

DIGEST_A, DIGEST_B, DIGEST_C, DIGEST_D = (
    "a" * 64,
    "b" * 64,
    "c" * 64,
    "d" * 64,
)
IMAGE_A, BASE_NOW = f"sha256:{DIGEST_C}", 1_766_534_400
MODE_PAIRINGS: dict[str, tuple[str, str]] = {
    ge.STORAGE_SCOPED_GRANT: (
        IdentityIsolationMode.SCOPED_EXECUTION_IDENTITY.value,
        MountIsolationMode.SCOPED_STORAGE_GRANT.value,
    ),
    ge.STORAGE_PLATFORM_VOLUME: (
        IdentityIsolationMode.PLATFORM_MEDIATED_NO_DIRECT_CRED.value,
        MountIsolationMode.EXCLUSIVE_VOLUME_ENFORCED.value,
    ),
}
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


def make_start(owner_id: str = "user-a", token: str = "11223344") -> StartKey:
    """Create a deterministic StartKey for admission tests."""
    fac = IdFactory(
        now=lambda: datetime(2026, 12, 24, 1, 2, 3, tzinfo=UTC),
        token_factory=lambda _: token,
    )
    return create_start_key(
        RunIdentity.create(owner_id, "run", id_factory=fac),
        child_label="analyst",
        id_factory=fac,
    )


def make_binding(
    *,
    sup_req: bool = False,
    retry: str = "platform_controlled",
    mode: str = ge.STORAGE_PLATFORM_VOLUME,
) -> tuple[Requirement, Binding]:
    """Build a negotiated Requirement/Binding pair for ``mode``."""
    id_mode, mount_mode = MODE_PAIRINGS[mode]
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
        "mount_isolation_mode": mount_mode,
        "identity_isolation_mode": id_mode,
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


def make_mapping(
    *,
    retry: str = "platform_controlled",
    caps: tuple[str, ...] = _CAPS,
    **kw: Any,
) -> ge.AppMapping:
    """Create a synthetic operator AppMapping with optional overrides."""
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


def make_barrier(
    view: ge.View,
    mapping: ge.AppMapping,
    *,
    mode: str = ge.STORAGE_PLATFORM_VOLUME,
    **kw: Any,
) -> ge.StartupBarrierEvidence:
    """Create coherent pre-execution StartupBarrierEvidence for ``mode``."""
    id_mode, mount_mode = MODE_PAIRINGS[mode]
    base = ge.StartupBarrierEvidence(
        pre_execution_enforced=True,
        observe_only=False,
        actual_mounts=view.mounts,
        storage_enforcement_mode=mode,
        has_wider_direct_access=False,
        has_proxy_write_bypass=False,
        covers_create_replace_overwrite_delete_read_list=True,
        actual_app_id=mapping.app_id,
        actual_app_spec=mapping.app_spec,
        actual_app_version=mapping.app_version,
        actual_app_spec_digest=mapping.app_spec_digest,
        actual_runtime_manifest_digest=mapping.runtime_manifest_digest,
        actual_image_digest=mapping.image_digest,
        actual_tier=mapping.compute_resource,
        actual_identity_mode=id_mode,
        actual_mount_mode=mount_mode,
        actual_retry_controller=mapping.retry_controller,
        actual_generation=view.start.generation,
        native_auto_retry_disabled=False,
        underlying_storage_enforced=True,
    )
    return base._replace(**kw) if kw else base


def make_view(binding: Binding, start: StartKey) -> ge.View:
    """Build a valid four-domain execution view bound to ``start``."""
    return ge.layout(
        binding, start, options=ge.LayoutOptions(runtime_version="rt-1.0.0")
    )


def resign_view(view: ge.View) -> ge.View:
    """Recompute ``sha256:`` digest on a mutated View for tamper tests."""
    return view._replace(
        digest=f"sha256:{canonical_sha256(view.to_canonical_body())}"
    )


def ready_pair(
    *,
    mode: str = ge.STORAGE_PLATFORM_VOLUME,
    auth: ge.TrustedAuthority | None = None,
    sup_req: bool = False,
) -> tuple[StartKey, Requirement, Binding, ge.View, ge.AppMapping, ge.Proof]:
    """Build a fully coherent ready tuple of start/req/binding/view/proof."""
    start = make_start()
    req, binding = make_binding(sup_req=sup_req, mode=mode)
    view = make_view(binding, start)
    mapping = make_mapping(caps=req.required_capabilities)
    barrier = make_barrier(view, mapping, mode=mode)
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


def stage_hooks(
    mapping: ge.AppMapping,
    log: list[str],
    sealed: list[tuple[str, ...]],
    *,
    with_launch: bool = True,
) -> ge.StageHooks:
    """Build recording StageHooks for early-failure and late-drift tests."""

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


def prebind_body(
    start: StartKey, digest: str, tier: str = "medium", ttl: int = 300
) -> dict[str, Any]:
    """Build one synthetic Relay prebind request payload."""
    return {
        "start": start.to_dict(),
        "compute_resource": tier,
        "contract_name": CONTRACT_NAME,
        "contract_generation": CONTRACT_GENERATION,
        "binding_digest": digest,
        "ttl_seconds": ttl,
    }
