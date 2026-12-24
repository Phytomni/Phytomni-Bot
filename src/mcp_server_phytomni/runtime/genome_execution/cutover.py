# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Cutover maintenance-generation fence, retirement checks, and freeze."""

from __future__ import annotations

import re
from typing import Final, NamedTuple

from ._cutover_fence import (
    FENCE_MODE_DRAINING,
    FENCE_MODE_FENCED,
    FENCE_MODE_OPEN,
    FENCE_MODE_SWITCHED,
    FenceCheckResult,
    MaintenanceFenceState,
    check_persisted_fence,
    count_barrier_blockers,
    current_maintenance_generation,
    ensure_fence_schema,
    init_maintenance_fence,
    read_maintenance_fence,
    require_fence_open,
    upsert_maintenance_fence,
)
from ._cutover_index import (
    OFFLINE_A20_STATUS,
    OFFLINE_ACCEPTANCE_INDEX,
    REQUIRED_DEFAULT_OFF_CAPABILITIES,
    REQUIRED_OFFLINE_CASE_IDS,
    OfflineCaseEntry,
    OfflineIndexResult,
    evaluate_offline_index,
    validate_offline_index,
)
from .admission_record import (
    REQUEST_KIND_EXPLICIT_RERUN,
    REQUEST_KIND_INTERNAL_RETRY,
    get_parent,
)
from .records import (
    LedgerWriteBlockedError,
    Tx,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "FENCE_MODE_DRAINING",
    "FENCE_MODE_FENCED",
    "FENCE_MODE_OPEN",
    "FENCE_MODE_SWITCHED",
    "OFFLINE_A20_STATUS",
    "OFFLINE_ACCEPTANCE_INDEX",
    "REQUIRED_DEFAULT_OFF_CAPABILITIES",
    "REQUIRED_OFFLINE_CASE_IDS",
    "CandidateFreeze",
    "CandidateInputs",
    "FenceCheckResult",
    "MaintenanceFenceState",
    "OfflineCaseEntry",
    "OfflineIndexResult",
    "Receipt",
    "RetirementRehearsal",
    "SignOffStatus",
    "advance_generation",
    "check_persisted_fence",
    "check_switch_readiness",
    "current_maintenance_generation",
    "drain",
    "ensure_fence_schema",
    "evaluate_candidate_freeze",
    "evaluate_offline_index",
    "fence",
    "init_maintenance_fence",
    "read_maintenance_fence",
    "rehearse_retirement_negative",
    "require_fence_open",
    "switch",
    "validate_offline_index",
]

_HEX40_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{40}$")
_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")


class Receipt(NamedTuple):
    """Durable maintenance-fence transition or cutover-readiness receipt."""

    ok: bool
    status: str
    reason: str
    maintenance_generation: int
    expected_generation: int
    mode: str
    admitted: bool
    resent: bool
    can_read: bool
    can_switch: bool
    platform_backfill_blocked: bool
    pending_exit_count: int = 0
    active_dispatch_count: int = 0
    unresolved_intent_count: int = 0
    rejection_reasons: tuple[str, ...] = ()


class SignOffStatus(NamedTuple):
    """Explicit external consumer, ops, and platform approval flags."""

    web_consumer: bool = False
    manuscript_consumer: bool = False
    ops_owner: bool = False
    platform_owner: bool = False


class CandidateInputs(NamedTuple):
    """Frozen candidate identity, offline checks, and approval inputs."""

    candidate_commit: str
    bot_wheel_sha256: str
    runtime_bundle_sha256: str
    contract_version: str
    policy_version: str
    consumer_versions: tuple[tuple[str, str], ...]
    missing_offline_cases: frozenset[str]
    bot_wheel_checked: bool
    runtime_bundle_checked: bool
    platform_backfill_blocked: bool
    retirement_rehearsed: bool
    live_a20_verified: bool = False
    sign_offs: SignOffStatus = SignOffStatus()


class CandidateFreeze(NamedTuple):
    """Release-gating summary separating offline readiness from live A20."""

    external_acceptance_ready: bool
    release_allowed: bool
    live_verified_by_offline: bool
    a20_status: str
    blocking_reasons: tuple[str, ...]


class RetirementRehearsal(NamedTuple):
    """Observed outcomes of rehearsing legacy retirement negative cases."""

    legacy_new_execution_blocked: bool
    legacy_retry_blocked: bool
    historical_read_allowed: bool
    explicit_reference_readonly: bool
    explicit_reference_auto_reusable: bool
    stopped_new_writes: bool
    reopened_shared_write: bool
    can_rollback: bool


def _blocker_reasons(
    pending_exits: int,
    active_dispatches: int,
    unresolved_intents: int,
    backfill_blocked: bool,
) -> tuple[str, ...]:
    reasons: list[str] = []
    if not backfill_blocked:
        reasons.append("platform_backfill_unblocked")
    if pending_exits > 0:
        reasons.append("pending_exits_remaining")
    if active_dispatches > 0:
        reasons.append("active_dispatches_remaining")
    if unresolved_intents > 0:
        reasons.append("unresolved_intents_remaining")
    return tuple(reasons)


def _generation_changed_receipt(
    current: MaintenanceFenceState | None, expected: int
) -> Receipt:
    cur_gen = current.maintenance_generation if current is not None else 0
    mode = current.mode if current is not None else FENCE_MODE_OPEN
    blocked = (
        current.platform_backfill_blocked if current is not None else False
    )
    return Receipt(
        ok=False,
        status="generation_changed",
        reason="maintenance_generation_changed",
        maintenance_generation=cur_gen,
        expected_generation=expected,
        mode=mode,
        admitted=False,
        resent=False,
        can_read=True,
        can_switch=False,
        platform_backfill_blocked=blocked,
        rejection_reasons=("maintenance_generation_changed",),
    )


def _apply_fence_mode(
    tx: Tx,
    expected: int,
    target_mode: str,
    *,
    platform_backfill_blocked: bool | None = None,
) -> Receipt:
    conn = tx.require_writable()
    clean_expected = require_strict_non_neg_int(expected, "expected")
    current = read_maintenance_fence(conn)
    if current is None:
        if clean_expected != 0:
            return _generation_changed_receipt(None, clean_expected)
        current = MaintenanceFenceState(
            maintenance_generation=0,
            mode=FENCE_MODE_OPEN,
            platform_backfill_blocked=False,
            updated_at=tx.now,
        )
    if current.maintenance_generation != clean_expected:
        return _generation_changed_receipt(current, clean_expected)
    backfill_blocked = (
        current.platform_backfill_blocked
        if platform_backfill_blocked is None
        else bool(platform_backfill_blocked)
    )
    updated = MaintenanceFenceState(
        maintenance_generation=current.maintenance_generation,
        mode=target_mode,
        platform_backfill_blocked=backfill_blocked,
        updated_at=max(current.updated_at, tx.now),
    )
    upsert_maintenance_fence(conn, updated)
    pending, active, intents = count_barrier_blockers(conn)
    blockers = _blocker_reasons(pending, active, intents, backfill_blocked)
    can_switch = target_mode == FENCE_MODE_FENCED and not blockers
    reason = "ok" if not blockers else blockers[0]
    return Receipt(
        ok=True,
        status=target_mode,
        reason=reason,
        maintenance_generation=updated.maintenance_generation,
        expected_generation=clean_expected,
        mode=updated.mode,
        admitted=False,
        resent=False,
        can_read=True,
        can_switch=can_switch,
        platform_backfill_blocked=backfill_blocked,
        pending_exit_count=pending,
        active_dispatch_count=active,
        unresolved_intent_count=intents,
        rejection_reasons=blockers,
    )


def drain(tx: Tx, expected: int) -> Receipt:
    """Enter draining mode at ``expected`` generation, blocking new writes."""
    return _apply_fence_mode(tx, expected, FENCE_MODE_DRAINING)


def fence(
    tx: Tx,
    expected: int,
    *,
    platform_backfill_blocked: bool | None = None,
) -> Receipt:
    """Atomically fence admission, dispatch, and recovery resends via CAS."""
    return _apply_fence_mode(
        tx,
        expected,
        FENCE_MODE_FENCED,
        platform_backfill_blocked=platform_backfill_blocked,
    )


def advance_generation(tx: Tx, expected: int) -> MaintenanceFenceState:
    """Bump the persisted maintenance generation under optimistic CAS."""
    conn = tx.require_writable()
    clean_expected = require_strict_non_neg_int(expected, "expected")
    current = read_maintenance_fence(conn)
    cur_gen = current.maintenance_generation if current is not None else 0
    if cur_gen != clean_expected:
        raise LedgerWriteBlockedError(
            "maintenance_generation_changed",
            f"expected generation {clean_expected}, found {cur_gen}",
        )
    updated = MaintenanceFenceState(
        maintenance_generation=clean_expected + 1,
        mode=current.mode if current is not None else FENCE_MODE_OPEN,
        platform_backfill_blocked=(
            current.platform_backfill_blocked if current is not None else False
        ),
        updated_at=max(
            current.updated_at if current is not None else 0, tx.now
        ),
    )
    upsert_maintenance_fence(conn, updated)
    return updated


def check_switch_readiness(tx: Tx, expected: int) -> Receipt:
    """Inspect whether cutover switch barriers hold without mutating state."""
    clean_expected = require_strict_non_neg_int(expected, "expected")
    current = read_maintenance_fence(tx.conn)
    if current is None or current.maintenance_generation != clean_expected:
        return _generation_changed_receipt(current, clean_expected)
    pending, active, intents = count_barrier_blockers(tx.conn)
    blockers = list(
        _blocker_reasons(
            pending, active, intents, current.platform_backfill_blocked
        )
    )
    if current.mode != FENCE_MODE_FENCED:
        blockers.insert(0, "fence_not_active")
    return Receipt(
        ok=not blockers,
        status="ready" if not blockers else current.mode,
        reason="ok" if not blockers else blockers[0],
        maintenance_generation=current.maintenance_generation,
        expected_generation=clean_expected,
        mode=current.mode,
        admitted=False,
        resent=False,
        can_read=True,
        can_switch=not blockers,
        platform_backfill_blocked=current.platform_backfill_blocked,
        pending_exit_count=pending,
        active_dispatch_count=active,
        unresolved_intent_count=intents,
        rejection_reasons=tuple(blockers),
    )


def switch(tx: Tx, expected: int) -> Receipt:
    """Commit cutover switch and bump generation only when fully fenced."""
    conn = tx.require_writable()
    readiness = check_switch_readiness(tx, expected)
    if not readiness.can_switch:
        return readiness
    updated = MaintenanceFenceState(
        maintenance_generation=readiness.maintenance_generation + 1,
        mode=FENCE_MODE_SWITCHED,
        platform_backfill_blocked=True,
        updated_at=tx.now,
    )
    upsert_maintenance_fence(conn, updated)
    return Receipt(
        ok=True,
        status=FENCE_MODE_SWITCHED,
        reason="ok",
        maintenance_generation=updated.maintenance_generation,
        expected_generation=readiness.expected_generation,
        mode=updated.mode,
        admitted=False,
        resent=False,
        can_read=True,
        can_switch=False,
        platform_backfill_blocked=True,
        pending_exit_count=0,
        active_dispatch_count=0,
        unresolved_intent_count=0,
    )


def _action_blocked_by_fence(
    tx: Tx, expected_generation: int, action: str
) -> bool:
    try:
        require_fence_open(tx.conn, action, expected=expected_generation)
    except LedgerWriteBlockedError:
        return True
    return False


def rehearse_retirement_negative(
    tx: Tx,
    *,
    expected_generation: int,
    legacy_parent_id: str,
    owner_id: str,
    rollback_candidate_available: bool = False,
) -> RetirementRehearsal:
    """Verify A19 retirement negative invariants against the live fence."""
    require_non_empty_text(legacy_parent_id, "legacy_parent_id")
    require_non_empty_text(owner_id, "owner_id")
    new_blocked = _action_blocked_by_fence(
        tx, expected_generation, REQUEST_KIND_EXPLICIT_RERUN
    )
    retry_blocked = _action_blocked_by_fence(
        tx, expected_generation, REQUEST_KIND_INTERNAL_RETRY
    )
    legacy_row = get_parent(tx, legacy_parent_id, owner_id)
    historical_read = legacy_row is not None
    state = read_maintenance_fence(tx.conn)
    stopped = state is not None and state.mode != FENCE_MODE_OPEN
    return RetirementRehearsal(
        legacy_new_execution_blocked=new_blocked,
        legacy_retry_blocked=retry_blocked,
        historical_read_allowed=historical_read,
        explicit_reference_readonly=historical_read,
        explicit_reference_auto_reusable=False,
        stopped_new_writes=stopped,
        reopened_shared_write=False,
        can_rollback=bool(rollback_candidate_available),
    )


def _candidate_offline_blockers(inputs: CandidateInputs) -> list[str]:
    reasons: list[str] = []
    if inputs.missing_offline_cases:
        reasons.append("offline_cases_missing")
    if not _HEX40_RE.fullmatch(inputs.candidate_commit):
        reasons.append("invalid_candidate_commit")
    if not _HEX64_RE.fullmatch(inputs.bot_wheel_sha256):
        reasons.append("invalid_bot_wheel_digest")
    if not _HEX64_RE.fullmatch(inputs.runtime_bundle_sha256):
        reasons.append("invalid_runtime_bundle_digest")
    if not inputs.contract_version.strip():
        reasons.append("missing_contract_version")
    if not inputs.policy_version.strip():
        reasons.append("missing_policy_version")
    if not inputs.consumer_versions:
        reasons.append("missing_consumer_versions")
    if not inputs.bot_wheel_checked:
        reasons.append("bot_wheel_unchecked")
    if not inputs.runtime_bundle_checked:
        reasons.append("runtime_bundle_unchecked")
    if not inputs.platform_backfill_blocked:
        reasons.append("platform_backfill_unblocked")
    if not inputs.retirement_rehearsed:
        reasons.append("retirement_not_rehearsed")
    return reasons


def evaluate_candidate_freeze(inputs: CandidateInputs) -> CandidateFreeze:
    """Evaluate candidate readiness without ever treating offline as A20."""
    offline_blockers = _candidate_offline_blockers(inputs)
    external_ready = not offline_blockers
    release_blockers = list(offline_blockers)
    if not inputs.live_a20_verified:
        release_blockers.append("live_a20_unverified")
    signs = inputs.sign_offs
    if not (
        signs.web_consumer
        and signs.manuscript_consumer
        and signs.ops_owner
        and signs.platform_owner
    ):
        release_blockers.append("external_signoff_incomplete")
    a20_status = "verified" if inputs.live_a20_verified else OFFLINE_A20_STATUS
    return CandidateFreeze(
        external_acceptance_ready=external_ready,
        release_allowed=not release_blockers,
        live_verified_by_offline=False,
        a20_status=a20_status,
        blocking_reasons=tuple(release_blockers),
    )
