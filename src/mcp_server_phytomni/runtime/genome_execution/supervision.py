# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Optional, disabled-by-default execution supervision boundary helpers.

Native platform isolation is always preferred. Independent supervision may be
enabled only when native evidence or orchestration is insufficient, fails
closed when disconnected, and never substitutes for storage enforcement.
"""

from __future__ import annotations

from typing import NamedTuple, Protocol

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import (
    KNOWN_SUPERVISION_STATES,
    SupervisionState,
)
from ...storage.path_policy import StartKey

__all__ = [
    "DEFAULT_MAX_HEARTBEAT_AGE_SECONDS",
    "SupervisionConfig",
    "SupervisionStatus",
    "SupervisionCheck",
    "SupervisionDecision",
    "SupervisionChannel",
    "DisabledSupervisionChannel",
    "evaluate_supervision",
    "start_key_digest",
]

DEFAULT_MAX_HEARTBEAT_AGE_SECONDS = 30


def start_key_digest(start: StartKey) -> str:
    """Return the canonical SHA-256 hex digest of an execution StartKey."""
    return canonical_sha256(start.to_dict())


class SupervisionConfig(NamedTuple):
    """Optional configuration for an external execution supervisor."""

    enabled: bool = False
    channel_id: str | None = None
    max_heartbeat_age_seconds: int = DEFAULT_MAX_HEARTBEAT_AGE_SECONDS


class SupervisionStatus(NamedTuple):
    """Health and binding status reported for one execution supervisor."""

    enabled: bool
    state: str
    connected: bool
    start_digest: str | None
    generation: int | None
    last_heartbeat_at: int | None
    underlying_storage_enforced: bool
    channel_id: str | None = None


class SupervisionCheck(NamedTuple):
    """Inputs evaluated together for one supervision admission decision."""

    supervision_required: bool
    underlying_storage_enforced: bool
    status: SupervisionStatus | None = None
    config: SupervisionConfig | None = None
    now: int = 0


class SupervisionDecision(NamedTuple):
    """Immutable admission decision from :func:`evaluate_supervision`."""

    allowed: bool
    mode: str
    rejection_reasons: tuple[str, ...]


class SupervisionChannel(Protocol):
    """Isolated control interface for an optional external supervisor."""

    def status(self, start: StartKey, *, now: int) -> SupervisionStatus:
        """Return current supervision readiness for ``start``."""
        raise NotImplementedError

    def request_stop(self, start: StartKey, *, reason: str) -> bool:
        """Request fail-closed termination for ``start``."""
        raise NotImplementedError


class DisabledSupervisionChannel:
    """Default no-op supervision channel used when native control suffices."""

    enabled: bool = False

    def status(self, start: StartKey, *, now: int) -> SupervisionStatus:
        """Report supervision as disabled without issuing control actions."""
        del start, now
        return SupervisionStatus(
            enabled=False,
            state=SupervisionState.DISABLED.value,
            connected=False,
            start_digest=None,
            generation=None,
            last_heartbeat_at=None,
            underlying_storage_enforced=True,
            channel_id=None,
        )

    def request_stop(self, start: StartKey, *, reason: str) -> bool:
        """Return ``False`` because no external supervisor is active."""
        del start, reason
        return False


def _heartbeat_is_fresh(
    heartbeat_at: int | None, now: int, max_age: int
) -> bool:
    if isinstance(max_age, bool) or not isinstance(max_age, int):
        return False
    if isinstance(heartbeat_at, bool) or not isinstance(heartbeat_at, int):
        return False
    return (
        max_age >= 0 and heartbeat_at <= now and now - heartbeat_at <= max_age
    )


def _check_enabled_supervision(
    start: StartKey,
    check: SupervisionCheck,
    reasons: set[str],
) -> None:
    cfg, status = check.config, check.status
    if cfg is not None and not cfg.enabled:
        reasons.add("supervision_disabled")
    if status is None:
        reasons.add("supervision_missing")
        return
    if not status.enabled or status.state == SupervisionState.DISABLED.value:
        reasons.add("supervision_disabled")
    if not status.connected:
        reasons.add("supervision_disconnected")
    if status.state != SupervisionState.READY.value:
        reasons.add("supervision_not_ready")
    if status.start_digest != start_key_digest(start):
        reasons.add("supervision_start_mismatch")
    if status.generation != start.generation:
        reasons.add("supervision_generation_mismatch")
    max_age = (
        cfg.max_heartbeat_age_seconds
        if cfg is not None
        else DEFAULT_MAX_HEARTBEAT_AGE_SECONDS
    )
    if (
        cfg is not None
        and cfg.channel_id is not None
        and status.channel_id != cfg.channel_id
    ):
        reasons.add("supervision_channel_mismatch")
    if not _heartbeat_is_fresh(status.last_heartbeat_at, check.now, max_age):
        reasons.add("supervision_heartbeat_stale")


def evaluate_supervision(
    start: StartKey,
    check: SupervisionCheck,
) -> SupervisionDecision:
    """Evaluate supervision status without replacing storage isolation."""
    reasons: set[str] = set()
    if check.underlying_storage_enforced is not True:
        reasons.add("underlying_storage_not_enforced")

    status, cfg = check.status, check.config
    if status is not None and status.state not in KNOWN_SUPERVISION_STATES:
        reasons.add("unknown_supervision_state")
    elif status is not None and status.underlying_storage_enforced is not True:
        reasons.add("underlying_storage_not_enforced")

    must_supervise = check.supervision_required or bool(
        cfg is not None and cfg.enabled
    )
    if must_supervise:
        _check_enabled_supervision(start, check, reasons)
    elif status is not None:
        if status.state in {
            SupervisionState.UNREADY.value,
            SupervisionState.UNKNOWN.value,
        }:
            reasons.add("supervision_not_ready")
        elif (
            status.state == SupervisionState.READY.value
            and not status.connected
        ):
            reasons.add("supervision_disconnected")

    if reasons:
        return SupervisionDecision(
            allowed=False,
            mode="rejected",
            rejection_reasons=tuple(sorted(reasons)),
        )
    supervised = must_supervise or bool(
        status is not None and status.enabled and status.connected
    )
    return SupervisionDecision(
        allowed=True,
        mode="supervised" if supervised else "native_only",
        rejection_reasons=(),
    )
