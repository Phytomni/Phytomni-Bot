# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Fail-closed execution admission gate and staged-drift reconciliation.

Verifies contract binding, view integrity, trusted prebind proof, pre-execution
startup barrier, storage enforcement scope, and optional supervision status
before any task code is permitted to run.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import (
    ACCEPTABLE_IDENTITY_MODES,
    ACCEPTABLE_MOUNT_MODES,
    ACCEPTABLE_RETRY_CONTROLLERS,
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    Binding,
    IdentityIsolationMode,
    MountIsolationMode,
    Requirement,
    RetryController,
)
from ...storage.path_policy import StartKey
from .platform import (
    ACCEPTABLE_STORAGE_ENFORCEMENT_MODES,
    STORAGE_PLATFORM_VOLUME,
    STORAGE_SCOPED_GRANT,
    AppMapping,
    PrebindProof,
    Proof,
    StartupBarrierEvidence,
    TrustedAuthority,
    compare_mapping_to_prebind,
    get_default_authority,
    verify_prebind_proof,
)
from .supervision import (
    SupervisionCheck,
    SupervisionConfig,
    SupervisionStatus,
    evaluate_supervision,
)
from .workspace import View

__all__ = [
    "AdmissionOptions",
    "Permit",
    "StageCounts",
    "StageHooks",
    "StageOptions",
    "StageResult",
    "admit",
    "run_prebound_stage",
]


_COHERENT_ENFORCEMENT_TRIPLES: Final[frozenset[tuple[str, str, str]]] = (
    frozenset(
        {
            (
                STORAGE_SCOPED_GRANT,
                IdentityIsolationMode.SCOPED_EXECUTION_IDENTITY.value,
                MountIsolationMode.SCOPED_STORAGE_GRANT.value,
            ),
            (
                STORAGE_PLATFORM_VOLUME,
                IdentityIsolationMode.PLATFORM_MEDIATED_NO_DIRECT_CRED.value,
                MountIsolationMode.EXCLUSIVE_VOLUME_ENFORCED.value,
            ),
        }
    )
)


class AdmissionOptions(NamedTuple):
    """Optional verification context supplied to :func:`admit`."""

    now: int | None = None
    authority: TrustedAuthority | None = None
    expected_owner_scope: str | None = None
    live_mapping: AppMapping | None = None
    requirement: Requirement | None = None
    supervision_required: bool = False
    supervision_status: SupervisionStatus | None = None
    supervision_config: SupervisionConfig | None = None


class Permit(NamedTuple):
    """Immutable admission decision emitted by :func:`admit`."""

    allowed: bool
    permit_id: str | None
    contract_name: str
    contract_generation: int
    start: StartKey | None
    binding_digest: str | None
    prebind_digest: str | None
    view_digest: str | None
    generation: int | None
    supervision_mode: str
    storage_enforcement_mode: str | None
    expires_at: int | None
    rejection_reasons: tuple[str, ...]
    digest: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this permit to plain JSON-compatible values."""
        return {
            "allowed": self.allowed,
            "binding_digest": self.binding_digest,
            "contract_generation": self.contract_generation,
            "contract_name": self.contract_name,
            "digest": self.digest,
            "expires_at": self.expires_at,
            "generation": self.generation,
            "permit_id": self.permit_id,
            "prebind_digest": self.prebind_digest,
            "rejection_reasons": list(self.rejection_reasons),
            "start": self.start.to_dict() if self.start is not None else None,
            "storage_enforcement_mode": self.storage_enforcement_mode,
            "supervision_mode": self.supervision_mode,
            "view_digest": self.view_digest,
        }


class StageCounts(NamedTuple):
    """Recorded side effects produced during an authorized staging phase."""

    directories: int = 0
    meta_writes: int = 0
    grants: int = 0
    artifact_refs: tuple[str, ...] = ()


class StageHooks(NamedTuple):
    """Side-effect callbacks controlled by :func:`run_prebound_stage`."""

    resolve_live_mapping: Callable[[], AppMapping]
    stage_fn: Callable[[View, PrebindProof], StageCounts]
    forward_fn: Callable[[View, PrebindProof], Any]
    quarantine_fn: Callable[[StartKey, tuple[str, ...], tuple[str, ...]], None]
    launch_fn: Callable[[View, PrebindProof], Any] | None = None


class StageOptions(NamedTuple):
    """Verification options applied before and after staging."""

    now: int | None = None
    authority: TrustedAuthority | None = None
    expected_owner_scope: str | None = None
    requirement: Requirement | None = None
    supervision_required: bool = False
    supervision_status: SupervisionStatus | None = None
    supervision_config: SupervisionConfig | None = None


class StageResult(NamedTuple):
    """Observed staging, forwarding, launch, and quarantine outcome."""

    directories: int
    meta_writes: int
    grants: int
    staged: bool
    forwarded: bool
    ran_user_code: bool
    quarantined: bool
    reconciliation_required: bool
    sealed_artifacts: tuple[str, ...]
    rejection_reasons: tuple[str, ...]


def _deny(
    reasons: set[str],
    *,
    view: View | None = None,
    prebind_proof: PrebindProof | None = None,
    binding: Binding | None = None,
) -> Permit:
    return Permit(
        allowed=False,
        permit_id=None,
        contract_name=CONTRACT_NAME,
        contract_generation=CONTRACT_GENERATION,
        start=view.start if view is not None else None,
        binding_digest=(
            binding.digest
            if binding is not None and binding.digest is not None
            else None
        ),
        prebind_digest=(
            prebind_proof.digest() if prebind_proof is not None else None
        ),
        view_digest=view.digest if view is not None else None,
        generation=view.start.generation if view is not None else None,
        supervision_mode="rejected",
        storage_enforcement_mode=None,
        expires_at=(
            prebind_proof.expires_at if prebind_proof is not None else None
        ),
        rejection_reasons=tuple(sorted(reasons)),
        digest=None,
    )


def _binding_is_admissible(binding: Binding) -> bool:
    return (
        binding.contract_name == CONTRACT_NAME
        and binding.contract_generation == CONTRACT_GENERATION
        and binding.allowed is True
        and not binding.rejection_reasons
        and binding.compatibility_mode != "rejected"
        and bool(binding.digest)
    )


def _check_binding_and_view(
    view: View, binding: Binding, reasons: set[str]
) -> None:
    if not _binding_is_admissible(binding):
        reasons.add("binding_not_allowed")
    if (
        view.contract_name != CONTRACT_NAME
        or view.contract_generation != CONTRACT_GENERATION
    ):
        reasons.add("view_contract_mismatch")
    if view.binding_digest != binding.digest:
        reasons.add("view_binding_digest_mismatch")
    if f"sha256:{canonical_sha256(view.to_canonical_body())}" != view.digest:
        reasons.add("view_digest_mismatch")
    domains = {item.domain: item for item in view.domains}
    if set(domains) != {"P", "I", "W", "F"} or not (
        domains["P"].readonly
        and domains["P"].mounted_in_execution
        and domains["I"].readonly
        and domains["I"].mounted_in_execution
        and not domains["W"].readonly
        and domains["W"].mounted_in_execution
        and domains["W"].initial_empty
        and not domains["F"].mounted_in_execution
        and domains["F"].publisher_only
    ):
        reasons.add("view_domains_invalid")


def _check_requirement_prebind(
    req: Requirement,
    prebind_proof: PrebindProof,
    reasons: set[str],
) -> None:
    pairs = (
        ("app_id", req.app_id, prebind_proof.app_id),
        ("app_spec", req.app_spec, prebind_proof.app_spec),
        ("app_version", req.app_version, prebind_proof.app_version),
        (
            "app_spec_digest",
            req.app_spec_digest,
            prebind_proof.app_spec_digest,
        ),
        (
            "runtime_manifest_digest",
            req.runtime_manifest_digest,
            prebind_proof.runtime_manifest_digest,
        ),
        ("image_digest", req.image_digest, prebind_proof.image_digest),
        ("tier", req.requested_tier, prebind_proof.compute_resource),
    )
    for label, expected, actual in pairs:
        if expected != actual:
            reasons.add(f"requirement_{label}_mismatch")


def _check_requirement_barrier(
    req: Requirement,
    barrier: StartupBarrierEvidence,
    reasons: set[str],
) -> None:
    pairs = (
        (
            "identity_mode",
            req.identity_isolation_mode,
            barrier.actual_identity_mode,
        ),
        ("mount_mode", req.mount_isolation_mode, barrier.actual_mount_mode),
        (
            "retry_controller",
            req.retry_controller,
            barrier.actual_retry_controller,
        ),
    )
    for label, expected, actual in pairs:
        if expected != actual:
            reasons.add(f"requirement_{label}_mismatch")


def _check_barrier(
    view: View,
    prebind_proof: PrebindProof,
    barrier: StartupBarrierEvidence,
    reasons: set[str],
) -> None:
    if barrier.pre_execution_enforced is not True:
        reasons.add("barrier_not_pre_execution")
    if barrier.observe_only is not False:
        reasons.add("barrier_observe_only")
    if barrier.actual_mounts != view.mounts:
        reasons.add("barrier_mounts_mismatch")
    if (
        barrier.storage_enforcement_mode
        not in ACCEPTABLE_STORAGE_ENFORCEMENT_MODES
    ):
        reasons.add("storage_mode_invalid")
    if barrier.has_wider_direct_access is not False:
        reasons.add("storage_wider_direct_access")
    if barrier.has_proxy_write_bypass is not False:
        reasons.add("storage_proxy_write_bypass")
    if barrier.covers_create_replace_overwrite_delete_read_list is not True:
        reasons.add("storage_permissions_incomplete")
    if barrier.actual_identity_mode not in ACCEPTABLE_IDENTITY_MODES:
        reasons.add("barrier_identity_mode_invalid")
    if barrier.actual_mount_mode not in ACCEPTABLE_MOUNT_MODES:
        reasons.add("barrier_mount_mode_invalid")
    if barrier.actual_retry_controller not in ACCEPTABLE_RETRY_CONTROLLERS:
        reasons.add("barrier_retry_controller_invalid")
    elif (
        barrier.actual_retry_controller
        == RetryController.BOT_EXCLUSIVE_NATIVE_OFF.value
        and barrier.native_auto_retry_disabled is not True
    ):
        reasons.add("native_auto_retry_not_disabled")
    if (
        barrier.storage_enforcement_mode
        in ACCEPTABLE_STORAGE_ENFORCEMENT_MODES
        and barrier.actual_identity_mode in ACCEPTABLE_IDENTITY_MODES
        and barrier.actual_mount_mode in ACCEPTABLE_MOUNT_MODES
        and (
            barrier.storage_enforcement_mode,
            barrier.actual_identity_mode,
            barrier.actual_mount_mode,
        )
        not in _COHERENT_ENFORCEMENT_TRIPLES
    ):
        reasons.add("storage_identity_mount_incoherent")
    _check_barrier_actuals(view, prebind_proof, barrier, reasons)


def _check_barrier_actuals(
    view: View,
    prebind_proof: PrebindProof,
    barrier: StartupBarrierEvidence,
    reasons: set[str],
) -> None:
    actual_checks = (
        ("app_id", barrier.actual_app_id, prebind_proof.app_id),
        ("app_spec", barrier.actual_app_spec, prebind_proof.app_spec),
        ("app_version", barrier.actual_app_version, prebind_proof.app_version),
        (
            "app_spec_digest",
            barrier.actual_app_spec_digest,
            prebind_proof.app_spec_digest,
        ),
        (
            "runtime_manifest_digest",
            barrier.actual_runtime_manifest_digest,
            prebind_proof.runtime_manifest_digest,
        ),
        (
            "image_digest",
            barrier.actual_image_digest,
            prebind_proof.image_digest,
        ),
        ("tier", barrier.actual_tier, prebind_proof.compute_resource),
        ("generation", barrier.actual_generation, view.start.generation),
    )
    for label, actual, expected in actual_checks:
        if actual != expected:
            reasons.add(f"barrier_{label}_mismatch")
    if view.runtime_manifest_digest is not None:
        expected_rt = view.runtime_manifest_digest.removeprefix("sha256:")
        if (
            prebind_proof.runtime_manifest_digest != expected_rt
            or barrier.actual_runtime_manifest_digest != expected_rt
        ):
            reasons.add("runtime_manifest_digest_mismatch")


def _build_permit(
    view: View,
    prebind_proof: PrebindProof,
    barrier: StartupBarrierEvidence,
    sup_mode: str,
) -> Permit:
    pb_digest = prebind_proof.digest()
    body = {
        "binding_digest": view.binding_digest,
        "contract_generation": CONTRACT_GENERATION,
        "contract_name": CONTRACT_NAME,
        "expires_at": prebind_proof.expires_at,
        "generation": view.start.generation,
        "prebind_digest": pb_digest,
        "start": view.start.to_dict(),
        "storage_enforcement_mode": barrier.storage_enforcement_mode,
        "supervision_mode": sup_mode,
        "view_digest": view.digest,
    }
    permit_digest = canonical_sha256(body)
    return Permit(
        allowed=True,
        permit_id=f"permit-{permit_digest[:24]}",
        contract_name=CONTRACT_NAME,
        contract_generation=CONTRACT_GENERATION,
        start=view.start,
        binding_digest=view.binding_digest,
        prebind_digest=pb_digest,
        view_digest=view.digest,
        generation=view.start.generation,
        supervision_mode=sup_mode,
        storage_enforcement_mode=barrier.storage_enforcement_mode,
        expires_at=prebind_proof.expires_at,
        rejection_reasons=(),
        digest=permit_digest,
    )


def _check_prebind_common(
    view: View,
    proof: Proof,
    binding: Binding,
    opts: AdmissionOptions | StageOptions,
) -> tuple[PrebindProof | None, int, set[str]]:
    reasons: set[str] = set()
    _check_binding_and_view(view, binding, reasons)
    if not proof.ok or proof.rejection_reasons:
        reasons.update(proof.rejection_reasons or ("prebind_failed",))
    now = int(time.time()) if opts.now is None else opts.now
    if proof.prebind is None:
        reasons.add("missing_prebind_proof")
        return None, now, reasons
    prebind_proof = proof.prebind
    reasons.update(
        verify_prebind_proof(
            prebind_proof,
            authority=opts.authority or get_default_authority(),
            now=now,
            expected_owner_scope=opts.expected_owner_scope,
        )
    )
    if prebind_proof.binding_digest != binding.digest:
        reasons.add("proof_binding_digest_mismatch")
    if prebind_proof.start != view.start:
        reasons.add("proof_start_mismatch")
    if prebind_proof.owner_scope.split(":", maxsplit=1)[0] != (
        view.start.owner_id
    ):
        reasons.add("proof_owner_scope_mismatch")
    if view.runtime_manifest_digest is not None:
        expected_rt = view.runtime_manifest_digest.removeprefix("sha256:")
        if prebind_proof.runtime_manifest_digest != expected_rt:
            reasons.add("runtime_manifest_digest_mismatch")
    if opts.requirement is not None:
        _check_requirement_prebind(opts.requirement, prebind_proof, reasons)
    return prebind_proof, now, reasons


def admit(
    view: View,
    proof: Proof,
    binding: Binding,
    *,
    options: AdmissionOptions | None = None,
) -> Permit:
    """Admit one execution only after every fail-closed invariant passes."""
    opts = options or AdmissionOptions()
    if not isinstance(view, View) or not isinstance(binding, Binding):
        return _deny({"invalid_admission_input"})
    if not isinstance(proof, Proof):
        return _deny({"invalid_proof"}, view=view, binding=binding)
    prebind_proof, now, reasons = _check_prebind_common(
        view, proof, binding, opts
    )
    if prebind_proof is None:
        return _deny(reasons, view=view, binding=binding)
    if opts.live_mapping is not None:
        reasons.update(
            compare_mapping_to_prebind(prebind_proof, opts.live_mapping)
        )

    barrier = proof.barrier
    if barrier is None:
        reasons.add("missing_startup_barrier")
        storage_ok = False
    else:
        _check_barrier(view, prebind_proof, barrier, reasons)
        storage_ok = barrier.underlying_storage_enforced
        if opts.requirement is not None:
            _check_requirement_barrier(opts.requirement, barrier, reasons)

    sup_decision = evaluate_supervision(
        view.start,
        SupervisionCheck(
            supervision_required=opts.supervision_required
            or bool(
                opts.requirement is not None
                and opts.requirement.supervision_required
            ),
            underlying_storage_enforced=storage_ok,
            status=opts.supervision_status,
            config=opts.supervision_config,
            now=now,
        ),
    )
    reasons.update(sup_decision.rejection_reasons)
    if reasons or barrier is None:
        return _deny(
            reasons, view=view, prebind_proof=prebind_proof, binding=binding
        )
    return _build_permit(view, prebind_proof, barrier, sup_decision.mode)


def _check_pre_stage(
    view: View,
    proof: Proof,
    binding: Binding,
    opts: StageOptions,
) -> tuple[PrebindProof | None, tuple[str, ...]]:
    if not isinstance(view, View) or not isinstance(binding, Binding):
        return None, ("invalid_admission_input",)
    if not isinstance(proof, Proof):
        return None, ("invalid_proof",)
    prebind_proof, _now, reasons = _check_prebind_common(
        view, proof, binding, opts
    )
    if prebind_proof is None or reasons:
        return None, tuple(sorted(reasons))
    return prebind_proof, ()


def run_prebound_stage(
    view: View,
    proof: Proof,
    binding: Binding,
    hooks: StageHooks,
    *,
    options: StageOptions | None = None,
) -> StageResult:
    """Gate staging, forwarding, and launch behind immutable prebind checks."""
    opts = options or StageOptions()
    prebind_proof, pre_reasons = _check_pre_stage(view, proof, binding, opts)
    if prebind_proof is None:
        return StageResult(
            0, 0, 0, False, False, False, False, False, (), pre_reasons
        )
    counts = hooks.stage_fn(view, prebind_proof)
    live_mapping = hooks.resolve_live_mapping()
    admit_opts = AdmissionOptions(
        now=opts.now,
        authority=opts.authority,
        expected_owner_scope=opts.expected_owner_scope,
        live_mapping=live_mapping,
        requirement=opts.requirement,
        supervision_required=opts.supervision_required,
        supervision_status=opts.supervision_status,
        supervision_config=opts.supervision_config,
    )
    permit = admit(view, proof, binding, options=admit_opts)
    if not permit.allowed:
        hooks.quarantine_fn(
            view.start, counts.artifact_refs, permit.rejection_reasons
        )
        return StageResult(
            counts.directories,
            counts.meta_writes,
            counts.grants,
            True,
            False,
            False,
            True,
            True,
            counts.artifact_refs,
            permit.rejection_reasons,
        )
    hooks.forward_fn(view, prebind_proof)
    ran_user_code = False
    if hooks.launch_fn is not None:
        hooks.launch_fn(view, prebind_proof)
        ran_user_code = True
    return StageResult(
        counts.directories,
        counts.meta_writes,
        counts.grants,
        True,
        True,
        ran_user_code,
        False,
        False,
        (),
        (),
    )
