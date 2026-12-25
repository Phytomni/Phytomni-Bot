# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Isolated Relay analysis submission header builder."""

from __future__ import annotations

from dataclasses import dataclass

from ..runtime.genome_execution.coordinator import (
    AUTH_GENERATION_HEADER,
    CAPABILITY_SCOPE_HEADER,
    EXPECTED_AUTH_GENERATION_HEADER,
    EXPECTED_MAINTENANCE_GENERATION_HEADER,
    MAINTENANCE_GENERATION_HEADER,
    CoordinatorError,
)
from ..runtime.genome_execution.platform import (
    RELAY_ISOLATED_HEADER,
    RELAY_PREBIND_HEADER,
    PrebindProof,
    encode_relay_prebind_header,
)
from ..runtime.genome_execution.time_budget import (
    RELAY_TIMEOUT_PROJECTION_HEADER,
    TimeoutProjection,
    encode_timeout_projection_header,
)

__all__ = [
    "IsolatedRelaySubmitBinding",
    "build_isolated_analysis_headers",
]


@dataclass(frozen=True, slots=True)
class IsolatedRelaySubmitBinding:
    """Validated binding values encoded into ``X-Phytomni-*`` Relay headers."""

    prebind_proof: PrebindProof
    expected_auth_generation: int
    auth_generation: int
    expected_maintenance_generation: int = 0
    maintenance_generation: int = 0
    capability_scope: str | None = None
    timeout_projection: TimeoutProjection | None = None


def _require_int_bound(value: object, name: str, minimum: int) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        raise CoordinatorError(
            f"invalid_{name}",
            f"{name} must be an integer >= {minimum}",
            status_code=400,
        )
    return value


def build_isolated_analysis_headers(
    binding: IsolatedRelaySubmitBinding,
) -> dict[str, str]:
    """Build strict ``X-Phytomni-*`` headers for isolated Relay submission."""
    if not isinstance(binding.prebind_proof, PrebindProof):
        raise CoordinatorError(
            "invalid_prebind_proof",
            "isolated relay submit requires a verified PrebindProof",
            status_code=400,
        )
    exp_auth = _require_int_bound(
        binding.expected_auth_generation, "expected_auth_generation", 1
    )
    cur_auth = _require_int_bound(
        binding.auth_generation, "auth_generation", 1
    )
    exp_maint = _require_int_bound(
        binding.expected_maintenance_generation,
        "expected_maintenance_generation",
        0,
    )
    cur_maint = _require_int_bound(
        binding.maintenance_generation, "maintenance_generation", 0
    )
    raw_scope = (
        binding.capability_scope
        if binding.capability_scope is not None
        else binding.prebind_proof.owner_scope
    )
    scope = raw_scope.strip()
    if not scope or scope != binding.prebind_proof.owner_scope:
        raise CoordinatorError(
            "capability_scope_mismatch",
            "isolated relay capability scope must match prebind owner_scope",
            status_code=403,
        )
    headers: dict[str, str] = {
        RELAY_ISOLATED_HEADER: "1",
        RELAY_PREBIND_HEADER: encode_relay_prebind_header(
            binding.prebind_proof
        ),
        EXPECTED_AUTH_GENERATION_HEADER: str(exp_auth),
        AUTH_GENERATION_HEADER: str(cur_auth),
        EXPECTED_MAINTENANCE_GENERATION_HEADER: str(exp_maint),
        MAINTENANCE_GENERATION_HEADER: str(cur_maint),
        CAPABILITY_SCOPE_HEADER: scope,
    }
    if binding.timeout_projection is not None:
        headers[RELAY_TIMEOUT_PROJECTION_HEADER] = (
            encode_timeout_projection_header(binding.timeout_projection)
        )
    return headers
