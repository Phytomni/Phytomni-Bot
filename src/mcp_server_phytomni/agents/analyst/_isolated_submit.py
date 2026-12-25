# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Isolated execution prebind, workspace, and Relay header helpers."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Mapping
from typing import Any

from ...common.relay_client import (
    IsolatedRelaySubmitBinding,
    build_isolated_analysis_headers,
)
from ...contracts.genome_execution import CONTRACT_GENERATION, CONTRACT_NAME
from ...runtime.genome_execution.coordinator import (
    FinalBindingContext,
    PrebindRequiredError,
)
from ...runtime.genome_execution.platform import (
    PREBIND_SCHEMA_VERSION,
    PrebindProof,
)
from ...runtime.genome_execution.supervision import start_key_digest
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

__all__ = [
    "DEFAULT_ISOLATED_WORKING_DIR",
    "acquire_relay_prebind_if_needed",
    "build_relay_submit_headers",
    "resolve_isolated_meta_keys",
    "resolve_isolated_working_dir",
    "verify_relay_prebound_proof",
]

DEFAULT_ISOLATED_WORKING_DIR = f"{CONTAINER_WORK_ROOT}/work"
_HEX64_RE = re.compile(r"^[a-f0-9]{64}$")
_FORBIDDEN_WORK_ROOTS = ("/obs", "/agent_data", "/shared")


def resolve_isolated_working_dir(
    config: Any, state: Mapping[str, Any], *, isolated: bool
) -> str:
    """Return ``/obs`` when default-off, or a validated isolated work dir."""
    if not isolated:
        return "/obs"
    raw = (
        state.get("isolated_working_dir")
        if state.get("isolated_working_dir") is not None
        else (
            state.get("working_dir")
            if state.get("working_dir") is not None
            else getattr(config, "ISOLATED_WORKING_DIR", None)
        )
    )
    candidate = DEFAULT_ISOLATED_WORKING_DIR if raw is None else raw
    if not isinstance(candidate, str):
        raise PrebindRequiredError(
            "invalid_isolated_working_dir",
            "isolated working_dir must be a POSIX path string",
        )
    cleaned = candidate.strip()
    if (
        not cleaned
        or "\\" in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
        or not cleaned.startswith("/")
    ):
        raise PrebindRequiredError(
            "invalid_isolated_working_dir",
            "isolated working_dir must be an absolute POSIX path",
        )
    if ".." in [part for part in cleaned.split("/") if part]:
        raise PrebindRequiredError(
            "invalid_isolated_working_dir",
            "isolated working_dir cannot contain '..' segments",
        )
    normalized = posixpath.normpath(cleaned)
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
) -> tuple[str, str]:
    """Resolve ``(task_key, model_key)`` under private workspace."""
    if not isolated:
        return (
            task_tmp_key(run_identity, "analysis_agents_task", "task.yaml"),
            task_tmp_key(run_identity, "analysis_agents_config", "model.yaml"),
        )
    start = resolve_isolated_start_key(
        state.get("genome_prebind_proof"),
        state.get("start_key"),
        context="isolated metadata",
    )
    ws_root = private_workspace_root_key(start)
    return (f"{ws_root}/meta/task.yaml", f"{ws_root}/meta/model.yaml")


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
