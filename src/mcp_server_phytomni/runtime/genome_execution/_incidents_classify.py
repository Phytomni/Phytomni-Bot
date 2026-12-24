# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Signal classification, proof verification, and dedup-key parsing."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import SupervisionState
from ._incidents_models import BlastRadiusGraph
from .platform import (
    Proof,
    TrustedAuthority,
    get_default_authority,
    verify_prebind_proof,
)
from .records import Event, require_non_empty_text
from .supervision import SupervisionStatus, start_key_digest

__all__ = [
    "ContainmentOptions",
    "DedupInput",
    "check_proof_reasons",
    "check_supervision_reasons",
    "is_non_boundary_error",
    "is_tier2_signal",
    "is_tier3_signal",
    "opt_str",
    "parse_dedup_input",
    "resolve_scope_ids",
    "tier1_proof_gaps",
]

_NON_BOUNDARY_KINDS: Final[frozenset[str]] = frozenset(
    {
        "non_boundary_error",
        "disk_full",
        "enospc",
        "missing_dependency",
        "dependency_missing",
        "syntax_error",
        "tool_error",
    }
)
_NON_BOUNDARY_CODES: Final[frozenset[str]] = frozenset(
    {k.upper() for k in _NON_BOUNDARY_KINDS if k != "non_boundary_error"}
)
_TIER3_KINDS: Final[frozenset[str]] = frozenset(
    {"confirmed_breach", "actual_breach", "major_isolation_incident"}
)
_TIER2_KINDS: Final[frozenset[str]] = frozenset(
    {
        "suspected_breach",
        "uncertain_result",
        "isolation_proof_failed",
        "supervision_disconnect",
    }
)
_BOUNDARY_TYPES: Final[frozenset[str]] = frozenset(
    {"boundary_violation", "isolation_incident"}
)


class ContainmentOptions(NamedTuple):
    """Optional trusted verification, graph, and supervision inputs."""

    blast_radius: BlastRadiusGraph | None = None
    supervision_status: SupervisionStatus | None = None
    supervision_safety_proven: bool = False
    authority: TrustedAuthority | None = None
    expected_owner_scope: str | None = None
    trusted_source: bool = True


class DedupInput(NamedTuple):
    """Normalized Tier 1 operation identity used for deduplication."""

    actual_execution_id: str
    operation_id: str
    target_domain: str
    decision_seq: int
    attempt_seq: int
    source_id: str
    target_ref: str | None
    dedup_key: str


def opt_str(payload: Mapping[str, object], key: str) -> str | None:
    """Extract a stripped non-empty string field or return ``None``."""
    raw = payload.get(key)
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def resolve_scope_ids(event: Event, proof: Proof) -> tuple[str, str]:
    """Resolve ``(parent_id, child_id)`` from payload, proof, or event."""
    start = (
        proof.prebind.start
        if isinstance(proof, Proof) and proof.prebind is not None
        else None
    )
    parent = opt_str(event.payload, "parent_id") or (
        start.run_id if start is not None else event.scope_id
    )
    child = opt_str(event.payload, "child_id") or (
        start.child_id if start is not None else event.scope_id
    )
    return (
        require_non_empty_text(parent, "parent_id"),
        require_non_empty_text(child, "child_id"),
    )


def check_proof_reasons(
    event: Event, proof: Proof, opts: ContainmentOptions, now: int
) -> tuple[list[str], str | None]:
    """Verify prebind proof and startup barrier flags fail-closed."""
    if not isinstance(proof, Proof):
        return ["invalid_proof_type"], None
    reasons: list[str] = []
    if proof.ok is not True or proof.rejection_reasons:
        reasons.append("isolation_proof_failed")
    if proof.prebind is None or proof.barrier is None:
        return [*reasons, "missing_isolation_proof"], None
    pre, barrier = proof.prebind, proof.barrier
    reasons.extend(
        verify_prebind_proof(
            pre,
            authority=opts.authority or get_default_authority(),
            now=now,
            expected_owner_scope=opts.expected_owner_scope,
        )
    )
    if pre.start.owner_id != event.owner_id:
        reasons.append("proof_owner_mismatch")
    supplied_child = opt_str(event.payload, "child_id")
    if supplied_child is not None and supplied_child != pre.start.child_id:
        reasons.append("proof_child_mismatch")
    start_digest = start_key_digest(pre.start)
    supplied_start = opt_str(event.payload, "start_digest")
    if supplied_start and supplied_start != start_digest:
        reasons.append("proof_start_mismatch")
    supplied_exec = opt_str(event.payload, "actual_execution_id")
    if supplied_exec is not None and supplied_exec != start_digest:
        reasons.append("proof_execution_mismatch")
    raw_attempt = event.payload.get("attempt_seq")
    if raw_attempt is not None and (
        isinstance(raw_attempt, bool)
        or not isinstance(raw_attempt, int)
        or raw_attempt != pre.start.attempt_seq
    ):
        reasons.append("proof_attempt_mismatch")
    if barrier.actual_generation != pre.start.generation:
        reasons.append("barrier_generation_mismatch")
    for ok, code in (
        (barrier.pre_execution_enforced, "barrier_not_pre_execution"),
        (not barrier.observe_only, "barrier_observe_only"),
        (not barrier.has_wider_direct_access, "storage_wider_direct_access"),
        (not barrier.has_proxy_write_bypass, "storage_proxy_write_bypass"),
        (
            barrier.covers_create_replace_overwrite_delete_read_list,
            "storage_permissions_incomplete",
        ),
        (
            barrier.underlying_storage_enforced,
            "underlying_storage_not_enforced",
        ),
    ):
        if ok is not True:
            reasons.append(code)
    return reasons, pre.digest()


def check_supervision_reasons(
    payload: Mapping[str, object], opts: ContainmentOptions
) -> list[str]:
    """Detect supervision disconnects whose safety cannot be proven."""
    reasons: list[str] = []
    status = opts.supervision_status
    if status is not None:
        unsafe = status.state in {
            SupervisionState.UNREADY.value,
            SupervisionState.UNKNOWN.value,
        }
        dropped = status.enabled and (
            not status.connected
            or status.state != SupervisionState.READY.value
        )
        if status.underlying_storage_enforced is not True:
            reasons.append("supervision_underlying_storage_unproven")
        elif (
            dropped or unsafe
        ) and opts.supervision_safety_proven is not True:
            reasons.append("supervision_disconnected_safety_unproven")
    if (
        payload.get("supervision_disconnected") is True
        and payload.get("safety_proven") is not True
    ):
        reasons.append("supervision_disconnected_safety_unproven")
    return reasons


def is_tier3_signal(event: Event) -> bool:
    """Return True for confirmed breaches or major isolation incidents."""
    p = event.payload
    return (
        opt_str(p, "signal_kind") in _TIER3_KINDS
        or event.event_type in _TIER3_KINDS
        or p.get("confirmed_breach") is True
        or p.get("actual_breach") is True
        or p.get("major_incident") is True
    )


def is_tier2_signal(event: Event) -> bool:
    """Return True for explicit suspected/uncertain/proof-fail signals."""
    p = event.payload
    return (
        opt_str(p, "signal_kind") in _TIER2_KINDS
        or p.get("suspected_breach") is True
        or p.get("isolation_proof_failed") is True
        or p.get("result_uncertain") is True
    )


def is_non_boundary_error(event: Event, opts: ContainmentOptions) -> bool:
    """Return True only for ordinary errors free of any breach indicator."""
    if event.event_type in _BOUNDARY_TYPES or opts.trusted_source is not True:
        return False
    p = event.payload
    kind = opt_str(p, "signal_kind")
    code = opt_str(p, "error_code")
    breach_flags = (
        p.get("suspected_breach") is True,
        p.get("isolation_proof_failed") is True,
        p.get("result_uncertain") is True,
        p.get("boundary_crossed") is True,
        p.get("target_unchanged_proven") is False,
        p.get("no_bypass_proven") is False,
        p.get("blocked_completely") is False,
        p.get("trusted_source") is False,
        kind in _TIER2_KINDS,
    )
    if any(breach_flags):
        return False
    return kind in _NON_BOUNDARY_KINDS or (
        kind is None
        and code is not None
        and code.upper() in _NON_BOUNDARY_CODES
    )


def tier1_proof_gaps(
    payload: Mapping[str, object], opts: ContainmentOptions
) -> list[str]:
    """Return missing proof flags preventing Tier 1 downgrade."""
    gaps: list[str] = []
    if (
        opts.trusted_source is not True
        or payload.get("trusted_source") is False
    ):
        gaps.append("untrusted_evidence_source")
    for flag, code in (
        ("blocked_completely", "blocked_not_proven"),
        ("target_unchanged_proven", "target_unchanged_unproven"),
        ("no_bypass_proven", "no_bypass_unproven"),
    ):
        if payload.get(flag) is not True:
            gaps.append(code)
    return gaps


def parse_dedup_input(
    event: Event, proof: Proof
) -> tuple[DedupInput | None, list[str]]:
    """Parse and validate the D10 operation dedup key from event and proof."""
    p = event.payload
    op_id, domain = opt_str(p, "operation_id"), opt_str(p, "target_domain")
    seq = p.get("decision_seq")
    valid_seq = not isinstance(seq, bool) and isinstance(seq, int) and seq >= 0
    if op_id is None or domain is None or not valid_seq:
        return None, ["missing_dedup_key_field"]
    assert isinstance(seq, int)
    start = (
        proof.prebind.start
        if isinstance(proof, Proof) and proof.prebind is not None
        else None
    )
    exec_id = opt_str(p, "actual_execution_id") or (
        start_key_digest(start) if start is not None else None
    )
    if exec_id is None:
        return None, ["missing_dedup_key_field"]
    raw_attempt = p.get("attempt_seq")
    if raw_attempt is None:
        attempt = start.attempt_seq if start is not None else 1
    elif (
        isinstance(raw_attempt, bool)
        or not isinstance(raw_attempt, int)
        or raw_attempt < 1
    ):
        return None, ["invalid_attempt_seq"]
    else:
        attempt = raw_attempt
    key = canonical_sha256(
        {
            "actual_execution_id": exec_id,
            "decision_seq": seq,
            "operation_id": op_id,
            "target_domain": domain,
        }
    )
    return (
        DedupInput(
            exec_id,
            op_id,
            domain,
            seq,
            attempt,
            opt_str(p, "source_id") or "trusted_default",
            opt_str(p, "target_ref"),
            key,
        ),
        [],
    )
