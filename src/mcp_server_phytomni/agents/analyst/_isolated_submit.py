# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Isolated execution prebind, workspace, and Relay header helpers."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ...common.relay_client import (
    IsolatedRelaySubmitBinding,
    build_isolated_analysis_headers,
)
from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    CONTRACT_NAME,
    ExecutionIsolationProfile,
)
from ...runtime.genome_execution._coordinator_checks import (
    validate_isolated_metadata_destination,
)
from ...runtime.genome_execution._platform_config import (
    resolve_isolation_profile,
)
from ...runtime.genome_execution.coordinator import (
    FinalBindingContext,
    PrebindRequiredError,
)
from ...runtime.genome_execution.platform import (
    PREBIND_SCHEMA_VERSION,
    PrebindProof,
)
from ...runtime.genome_execution.supervision import start_key_digest
from ...runtime.genome_execution.three_repo_runtime import (
    THREE_REPO_APP_OBS_MOUNT,
    ThreeRepoRuntimeError,
    build_three_repo_workspace_layout,
    normalize_abs_posix_path,
    validate_three_repo_data_list_paths,
    validate_three_repo_metadata_destination,
    validate_three_repo_paths,
)
from ...runtime.genome_execution.time_budget import (
    TIMEOUT_PROJECTION_FIELD,
    TimeoutProjection,
    validate_projection_integrity,
)
from ...runtime.genome_execution.workspace import CONTAINER_WORK_ROOT
from ...storage.path_policy import (
    PathPolicyError,
    RunIdentity,
    StartKey,
    private_workspace_root_key,
    task_tmp_key,
)
from ..shared.analysis_storage import resolve_isolated_start_key
from .model_yaml import (
    build_isolated_model_yaml,
    build_three_repo_brokered_model_yaml,
)

__all__ = [
    "DEFAULT_ISOLATED_WORKING_DIR",
    "acquire_relay_prebind_if_needed",
    "build_profiled_model_payload",
    "build_profiled_task_inputs",
    "build_relay_submit_headers",
    "resolve_isolated_meta_keys",
    "resolve_isolated_working_dir",
    "resolve_state_isolation_profile",
    "validate_profiled_data_list",
    "validate_profiled_meta_paths",
    "verify_relay_prebound_proof",
]

DEFAULT_ISOLATED_WORKING_DIR = f"{CONTAINER_WORK_ROOT}/work"
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_FORBIDDEN_WORK_ROOTS = ("/obs", "/agent_data", "/shared")


def resolve_state_isolation_profile(
    config: Any, state: Mapping[str, Any]
) -> str:
    """Resolve effective profile from explicit state override or config."""
    raw = state.get("execution_isolation_profile")
    if isinstance(raw, str) and raw.strip():
        profile = raw.strip()
        if profile in {
            ExecutionIsolationProfile.LEGACY.value,
            ExecutionIsolationProfile.THREE_REPO_ENFORCED.value,
            ExecutionIsolationProfile.FULL_HARD_ISOLATED.value,
        }:
            return profile
        raise PrebindRequiredError(
            "invalid_isolation_profile",
            f"unknown execution isolation profile: {raw!r}",
        )
    profile = resolve_isolation_profile(config)
    if profile != ExecutionIsolationProfile.LEGACY.value:
        return profile
    if bool(
        state.get("isolated_execution")
        or state.get("genome_prebind_proof") is not None
        or state.get("genome_final_binding") is not None
    ):
        return ExecutionIsolationProfile.FULL_HARD_ISOLATED.value
    return ExecutionIsolationProfile.LEGACY.value


def validate_profiled_meta_paths(
    state: Mapping[str, Any],
    task_key: str,
    model_key: str,
    *,
    profile: str,
) -> None:
    """Validate metadata target paths for the active isolation profile."""
    raw_meta_dest = state.get("metadata_destination")
    meta_dest = str(raw_meta_dest) if raw_meta_dest is not None else None
    if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        start = resolve_isolated_start_key(
            state.get("genome_prebind_proof"),
            state.get("start_key"),
            context="three-repo metadata",
        )
        for dest in (meta_dest, task_key, model_key):
            errs = validate_three_repo_metadata_destination(dest, start=start)
            if errs:
                raise PrebindRequiredError(
                    errs[0], "three-repo metadata destination rejected"
                )
        return
    for dest in (meta_dest, task_key, model_key):
        dest_errs = validate_isolated_metadata_destination(dest)
        if dest_errs:
            raise PrebindRequiredError(
                dest_errs[0],
                "isolated metadata destination rejected",
            )


def build_profiled_task_inputs(
    *,
    isolated: bool,
    profile: str,
    obs_model_path: str,
    obs_task_path: str,
) -> list[dict[str, Any]]:
    """Build task inputs retaining ``obs-mount`` under three_repo_enforced."""
    inputs: list[dict[str, Any]] = []
    if (
        not isolated
        or profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value
    ):
        inputs.append(
            {
                "name": "obs-mount",
                "type": "DIRECTORY",
                "values": [THREE_REPO_APP_OBS_MOUNT],
            }
        )
    inputs.extend(
        [
            {
                "name": "config-file",
                "type": "FILE",
                "values": [obs_model_path],
            },
            {
                "name": "task-yaml",
                "type": "FILE",
                "values": [obs_task_path],
            },
        ]
    )
    return inputs


def build_profiled_model_payload(
    sensitive_config: Any,
    analyst_config: Any,
    state_map: Mapping[str, Any],
    *,
    profile: str,
) -> str:
    """Build model YAML matching either three-repo or hard-isolated mode."""
    if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        raw_base = state_map.get("relay_base_url")
        return build_three_repo_brokered_model_yaml(
            sensitive_config,
            analyst_config,
            ephemeral_token=str(state_map.get("ephemeral_relay_token") or ""),
            relay_base_url=str(raw_base) if raw_base is not None else None,
            include_biomcp=bool(state_map.get("include_biomcp", False)),
        )
    iso_model = state_map.get("isolated_model_config")
    raw_now = state_map.get("now_epoch")
    return build_isolated_model_yaml(
        sensitive_config,
        analyst_config,
        capability_refs=(
            getattr(iso_model, "credential_refs", ())
            if iso_model is not None
            else ()
        ),
        model_params=(
            getattr(iso_model, "parameters", None)
            if iso_model is not None
            else None
        ),
        grants=(
            getattr(iso_model, "grants", ()) if iso_model is not None else ()
        ),
        now=int(raw_now) if raw_now is not None else None,
    )


def _raw_working_dir_candidate(
    config: Any, state: Mapping[str, Any]
) -> object:
    if state.get("isolated_working_dir") is not None:
        return state.get("isolated_working_dir")
    if state.get("working_dir") is not None:
        return state.get("working_dir")
    return getattr(config, "ISOLATED_WORKING_DIR", None)


def _resolve_three_repo_working_dir(
    config: Any, state: Mapping[str, Any], output_dir: str | None
) -> str:
    start = resolve_isolated_start_key(
        state.get("genome_prebind_proof"),
        state.get("start_key"),
        context="three-repo working_dir",
    )
    bucket = str(getattr(config, "BUCKET_NAME", None) or "phytomni")
    layout = build_three_repo_workspace_layout(start, bucket_name=bucket)
    raw_wd = _raw_working_dir_candidate(config, state)
    candidate = layout.working_dir_obs_path if raw_wd is None else str(raw_wd)
    out_target = (
        output_dir if output_dir is not None else layout.output_dir_obs_path
    )
    try:
        norm_work, _ = validate_three_repo_paths(
            working_dir=candidate,
            output_dir=out_target,
            start=start,
            bucket_name=bucket,
        )
    except ThreeRepoRuntimeError as exc:
        raise PrebindRequiredError(exc.code, exc.detail) from None
    return norm_work


def validate_profiled_data_list(
    data_list: Sequence[str] | Mapping[str, Any],
    *,
    working_dir: str,
    profile: str,
) -> tuple[str, ...]:
    """Fail fast when ``three_repo_enforced`` data_list escapes working_dir."""
    if profile != ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        return ()
    try:
        return validate_three_repo_data_list_paths(
            data_list, working_dir=working_dir
        )
    except ThreeRepoRuntimeError as exc:
        raise PrebindRequiredError(exc.code, exc.detail) from None


def resolve_isolated_working_dir(
    config: Any,
    state: Mapping[str, Any],
    *,
    isolated: bool,
    output_dir: str | None = None,
    data_list: Sequence[str] | Mapping[str, Any] | None = None,
) -> str:
    """Return ``/obs`` when default-off, or a validated isolated work dir."""
    if not isolated:
        return "/obs"
    profile = resolve_state_isolation_profile(config, state)
    if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        norm_work = _resolve_three_repo_working_dir(config, state, output_dir)
        if data_list is not None:
            validate_profiled_data_list(
                data_list, working_dir=norm_work, profile=profile
            )
        return norm_work
    raw = _raw_working_dir_candidate(config, state)
    candidate = DEFAULT_ISOLATED_WORKING_DIR if raw is None else raw
    try:
        normalized = normalize_abs_posix_path(
            candidate, "isolated_working_dir"
        )
    except ThreeRepoRuntimeError as exc:
        raise PrebindRequiredError(
            "invalid_isolated_working_dir", exc.detail
        ) from None
    lowered = normalized.lower()
    for forbidden in _FORBIDDEN_WORK_ROOTS:
        if lowered == forbidden or lowered.startswith(f"{forbidden}/"):
            raise PrebindRequiredError(
                "invalid_isolated_working_dir",
                f"isolated working_dir cannot target {forbidden!r}",
            )
    return normalized


def resolve_isolated_meta_keys(
    run_identity: RunIdentity,
    state: Mapping[str, Any],
    *,
    isolated: bool,
    config: Any = None,
) -> tuple[str, str]:
    """Resolve ``(task_key, model_key)`` under the active workspace layout."""
    if not isolated:
        return (
            task_tmp_key(run_identity, "analysis_agents_task", "task.yaml"),
            task_tmp_key(run_identity, "analysis_agents_config", "model.yaml"),
        )
    profile = resolve_state_isolation_profile(config, state)
    start = resolve_isolated_start_key(
        state.get("genome_prebind_proof"),
        state.get("start_key"),
        context="isolated metadata",
    )
    if profile == ExecutionIsolationProfile.THREE_REPO_ENFORCED.value:
        bucket = str(getattr(config, "BUCKET_NAME", None) or "phytomni")
        layout = build_three_repo_workspace_layout(start, bucket_name=bucket)
        keys = (layout.task_yaml_key, layout.model_yaml_key)
    else:
        ws_root = private_workspace_root_key(start)
        keys = (f"{ws_root}/meta/task.yaml", f"{ws_root}/meta/model.yaml")
    validate_profiled_meta_paths(state, keys[0], keys[1], profile=profile)
    return keys


def _extract_prebind_request(
    config: Any, state: Mapping[str, Any]
) -> dict[str, Any] | None:
    raw_req = state.get("genome_prebind_request")
    if isinstance(raw_req, Mapping):
        return dict(raw_req)
    raw_start = state.get("start_key")
    digest = state.get("binding_digest")
    if raw_start is None or not isinstance(digest, str) or not digest:
        return None
    try:
        start = (
            raw_start
            if isinstance(raw_start, StartKey)
            else StartKey.from_dict(raw_start)
        )
    except PathPolicyError as exc:
        raise PrebindRequiredError("invalid_start_key", str(exc)) from None
    compute_res = str(
        state.get("compute_resource")
        or getattr(config, "COMPUTE_RESOURCE", "small")
    )
    payload: dict[str, Any] = {
        "contract_name": CONTRACT_NAME,
        "contract_generation": CONTRACT_GENERATION,
        "binding_digest": digest,
        "compute_resource": compute_res,
        "start": start.to_dict(),
    }
    ttl = state.get("prebind_ttl_seconds")
    if ttl is not None:
        payload["ttl_seconds"] = ttl
    return payload


async def acquire_relay_prebind_if_needed(
    config: Any,
    state: Mapping[str, Any],
    *,
    isolated: bool,
    relay_mode: bool,
    relay_client_fn: Callable[[], Any],
) -> dict[str, Any]:
    """Acquire an operator prebind proof via Relay before any storage write."""
    effective = dict(state)
    if (
        not isolated
        or not relay_mode
        or effective.get("genome_prebind_proof") is not None
    ):
        return effective
    payload = _extract_prebind_request(config, effective)
    if payload is None:
        return effective
    proof = await relay_client_fn().prebind_analysis(payload)
    if (
        not isinstance(proof, PrebindProof)
        or proof.authority_kind != "relay_operator"
    ):
        raise PrebindRequiredError(
            "invalid_prebind_proof",
            "relay prebind returned an untrusted proof object",
        )
    try:
        expected_start = StartKey.from_dict(payload["start"])
    except (KeyError, PathPolicyError) as exc:
        raise PrebindRequiredError("invalid_start_key", str(exc)) from None
    if proof.start != expected_start:
        raise PrebindRequiredError(
            "proof_start_mismatch", "relay prebind proof start mismatch"
        )
    if proof.binding_digest != payload.get("binding_digest"):
        raise PrebindRequiredError(
            "proof_binding_digest_mismatch",
            "relay prebind proof binding digest mismatch",
        )
    if proof.compute_resource != payload.get("compute_resource"):
        raise PrebindRequiredError(
            "proof_compute_resource_mismatch",
            "relay prebind proof compute tier mismatch",
        )
    expected_scope = effective.get("expected_owner_scope")
    if expected_scope is not None and proof.owner_scope != expected_scope:
        raise PrebindRequiredError(
            "proof_owner_scope_mismatch",
            "relay prebind proof owner scope mismatch",
        )
    effective["genome_prebind_proof"] = proof
    effective["_relay_prebound"] = True
    if expected_scope is None:
        effective["expected_owner_scope"] = proof.owner_scope
    return effective


def verify_relay_prebound_proof(
    proof: PrebindProof, state: Mapping[str, Any], now: int
) -> None:
    """Validate structure, binding, scope, and TTL on a relay-issued proof."""
    if proof.authority_kind != "relay_operator":
        raise PrebindRequiredError(
            "proof_untrusted_authority",
            "relay prebound proof requires relay_operator authority",
        )
    if (
        proof.schema_version != PREBIND_SCHEMA_VERSION
        or proof.contract_name != CONTRACT_NAME
        or proof.contract_generation != CONTRACT_GENERATION
    ):
        raise PrebindRequiredError(
            "proof_contract_mismatch",
            "relay prebound proof contract mismatch",
        )
    if not _HEX64_RE.fullmatch(proof.attestation_mac):
        raise PrebindRequiredError(
            "proof_attestation_invalid",
            "relay prebound proof attestation digest is malformed",
        )
    if proof.start_key_digest != start_key_digest(proof.start):
        raise PrebindRequiredError(
            "proof_start_digest_mismatch",
            "relay prebound proof start digest mismatch",
        )
    if proof.generation != proof.start.generation:
        raise PrebindRequiredError(
            "proof_generation_mismatch",
            "relay prebound proof generation mismatch",
        )
    expected_scope = state.get("expected_owner_scope")
    if expected_scope is not None and proof.owner_scope != expected_scope:
        raise PrebindRequiredError(
            "proof_owner_scope_mismatch",
            "relay prebound proof owner scope mismatch",
        )
    if proof.expires_at <= proof.issued_at:
        raise PrebindRequiredError(
            "proof_invalid_window", "relay prebound proof window is invalid"
        )
    if now < proof.issued_at:
        raise PrebindRequiredError(
            "proof_not_yet_valid", "relay prebound proof is not yet valid"
        )
    if now >= proof.expires_at:
        raise PrebindRequiredError(
            "proof_expired", "relay prebound proof has expired"
        )


def _resolve_generation_pair(
    expected: Any,
    current: Any,
    *,
    kind: str,
    default_when_both_missing: int | None = None,
) -> tuple[int, int]:
    if expected is None and current is None:
        if default_when_both_missing is not None:
            return default_when_both_missing, default_when_both_missing
        raise PrebindRequiredError(
            f"missing_{kind}_generation",
            f"isolated relay submit requires {kind} generation",
        )
    if expected is None or current is None:
        raise PrebindRequiredError(
            f"unpaired_{kind}_generation",
            f"isolated relay submit requires paired {kind} generation",
        )
    return int(expected), int(current)


def _extract_timeout_projection(
    options: Mapping[str, Any], job_data: Mapping[str, Any]
) -> TimeoutProjection | None:
    raw = options.get("timeout_projection")
    if raw is None:
        raw = job_data.get(TIMEOUT_PROJECTION_FIELD)
    if raw is None:
        return None
    return validate_projection_integrity(raw)


def _extract_relay_binding_fields(
    options: Mapping[str, Any],
) -> tuple[Any, tuple[Any, Any], tuple[Any, Any], Any]:
    final_binding = options.get("genome_final_binding")
    if isinstance(final_binding, FinalBindingContext):
        return (
            final_binding.prebind,
            (
                final_binding.expected_auth_generation,
                final_binding.current_auth_generation,
            ),
            (
                final_binding.expected_maintenance_generation,
                final_binding.current_maintenance_generation,
            ),
            final_binding.expected_owner_scope,
        )
    return (
        options.get("genome_prebind_proof"),
        (
            options.get("expected_auth_generation"),
            options.get("auth_generation"),
        ),
        (
            options.get("expected_maintenance_generation"),
            options.get("maintenance_generation"),
        ),
        options.get("expected_owner_scope"),
    )


def build_relay_submit_headers(
    config: Any,
    options: Mapping[str, Any],
    job_data: Mapping[str, Any],
) -> dict[str, str]:
    """Assemble ``X-Phytomni-*`` headers for isolated Relay analysis submit."""
    proof, auth_pair, maint_pair, scope_raw = _extract_relay_binding_fields(
        options
    )
    if not isinstance(proof, PrebindProof):
        raise PrebindRequiredError(
            "missing_prebind_proof",
            "isolated relay submit requires verified PrebindProof",
        )
    exp_auth, cur_auth = _resolve_generation_pair(
        auth_pair[0], auth_pair[1], kind="auth"
    )
    default_maint = int(getattr(config, "MAINTENANCE_GENERATION", 0))
    exp_maint, cur_maint = _resolve_generation_pair(
        maint_pair[0],
        maint_pair[1],
        kind="maintenance",
        default_when_both_missing=default_maint,
    )
    scope = str(scope_raw) if scope_raw is not None else proof.owner_scope
    return build_isolated_analysis_headers(
        IsolatedRelaySubmitBinding(
            prebind_proof=proof,
            expected_auth_generation=exp_auth,
            auth_generation=cur_auth,
            expected_maintenance_generation=exp_maint,
            maintenance_generation=cur_maint,
            capability_scope=scope,
            timeout_projection=_extract_timeout_projection(options, job_data),
        )
    )
