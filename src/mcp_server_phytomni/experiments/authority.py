# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""External execution authority verification and single-holder state machine.

Verifies out-of-workspace partition authority bound to a non-transferable
process identity, enforces fail-closed behavior when unreachable or unapproved
for live dispatch, and serializes halt -> revoke -> reconcile -> handover.
"""

from __future__ import annotations

import os
import secrets
import sqlite3
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    Any,
    Final,
    NamedTuple,
    NotRequired,
    Protocol,
    Required,
    TypedDict,
    Unpack,
)

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from ._recovery_types import (
    PauseOrderOptions,
    PauseOrderState,
    parse_pause_order_opts,
)
from .materials import utc_now_ms
from .recording import (
    ExperimentError,
    fail,
    opt_token,
    require_bool,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)

__all__ = [
    "APPROVED_PRODUCTION_PROVIDERS",
    "AUTHORITY_STATES",
    "AuthorityProvider",
    "HolderWindowOptions",
    "PauseOrderOptions",
    "TestAuthorityRegistry",
    "TransferOptions",
    "current_process_identity",
    "mint_process_identity",
    "verify_holder",
    "verify_holder_snapshot",
]

APPROVED_PRODUCTION_PROVIDERS: Final[frozenset[str]] = frozenset()
AUTHORITY_STATES: Final[frozenset[str]] = word_set(
    "active halted revoked handed_over quarantined"
)
_EXECUTOR_REPOS: Final[frozenset[str]] = word_set("bot manuscript")
_DISPATCH_MODES: Final[frozenset[str]] = word_set("synthetic live")
_PROCESS_NONCE: Final[str] = secrets.token_hex(16)

_GRANT_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo generation holder_ref process_identity"
)
_GRANT_ALLOWED: Final[frozenset[str]] = _GRANT_REQUIRED | word_set(
    "halt_version valid_from_ts valid_until_ts grant_id"
)
_SCOPE_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo process_identity registry"
)
_SCOPE_ALLOWED: Final[frozenset[str]] = _SCOPE_REQUIRED | word_set(
    "now_ts expected_generation expected_halt_version dispatch_mode "
    "cell_id turn_id"
)
_RECORD_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id executor_repo generation holder_ref process_identity "
    "state halt_version"
)
_WINDOW_OPT_KEYS: Final[frozenset[str]] = word_set(
    "generation valid_from_ts valid_until_ts updated_ts"
)
_TRANSFER_REQUIRED: Final[frozenset[str]] = word_set("expected_generation")
_TRANSFER_ALLOWED: Final[frozenset[str]] = _TRANSFER_REQUIRED | word_set(
    "valid_from_ts valid_until_ts updated_ts"
)
_PROVIDER_ERRORS: Final[tuple[type[Exception], ...]] = (
    OSError,
    RuntimeError,
    TimeoutError,
    ValueError,
    TypeError,
    LookupError,
    AttributeError,
    sqlite3.Error,
)


class HolderWindowOptions(TypedDict, total=False):
    """Optional generation and validity window parameters for registration."""

    generation: int
    valid_from_ts: str | None
    valid_until_ts: str | None
    updated_ts: str | None


class TransferOptions(TypedDict):
    """Handover parameters for ``TestAuthorityRegistry.transfer_holder``."""

    expected_generation: Required[int]
    valid_from_ts: NotRequired[str | None]
    valid_until_ts: NotRequired[str | None]
    updated_ts: NotRequired[str | None]


class AuthorityProvider(Protocol):
    """External out-of-workspace execution authority registry protocol."""

    @property
    def provider_kind(self) -> str:
        """Return ``test_registry`` or an approved production provider kind."""
        ...

    def lookup_partition(
        self, experiment_id: str, executor_repo: str
    ) -> Row | None:
        """Return current authoritative state for one partition, or None."""
        ...


class _ParsedGrant(NamedTuple):
    """Validated holder lease claims extracted from a grant row."""

    experiment_id: str
    executor_repo: str
    generation: int
    holder_ref: str
    process_identity: str
    halt_version: int | None
    valid_from_ts: str | None
    valid_until_ts: str | None


class _ParsedScope(NamedTuple):
    """Validated verification context extracted from a scope row."""

    experiment_id: str
    executor_repo: str
    process_identity: str
    registry: Any
    now_ts: str
    dispatch_mode: str
    expected_generation: int | None
    expected_halt_version: int | None


@dataclass(frozen=True, slots=True)
class _HolderIdentity:
    """Immutable partition and process binding for a holder generation."""

    experiment_id: str
    executor_repo: str
    generation: int
    holder_ref: str
    process_identity: str
    valid_from_ts: str | None
    valid_until_ts: str | None


@dataclass(slots=True)
class _PartitionRecord:
    """Mutable in-memory authority state serialized by registry lock."""

    identity: _HolderIdentity
    state: str
    halt_version: int
    permits_revoked: bool
    in_flight_cleared: bool
    updated_ts: str
    halt_reason: str | None = None

    def to_row(self, pause_state: PauseOrderState | None = None) -> Row:
        """Return a deeply frozen snapshot of this partition record."""
        ident = self.identity
        p_state = pause_state if pause_state is not None else PauseOrderState()
        return freeze_row(
            {
                "experiment_id": ident.experiment_id,
                "executor_repo": ident.executor_repo,
                "generation": ident.generation,
                "holder_ref": ident.holder_ref,
                "process_identity": ident.process_identity,
                "state": self.state,
                "halt_version": self.halt_version,
                "permits_revoked": self.permits_revoked,
                "in_flight_cleared": self.in_flight_cleared,
                "valid_from_ts": ident.valid_from_ts,
                "valid_until_ts": ident.valid_until_ts,
                "updated_ts": self.updated_ts,
                "halt_reason": self.halt_reason,
                "pause_order_version": p_state.version,
                "paused_all": p_state.paused_all,
                "paused_cells": p_state.paused_cells,
            }
        )


def current_process_identity() -> str:
    """Return this running process's non-transferable in-memory identity."""
    return f"proc-{os.getpid()}-{_PROCESS_NONCE}"


def mint_process_identity(label: str = "proc") -> str:
    """Mint a fresh non-transferable process identity for offline testing."""
    clean = require_token(label, "id", "authority.process_label")
    return require_token(
        f"{clean[:64]}-{secrets.token_hex(12)}",
        "id",
        "authority.process_identity",
    )


def _require_executor(value: Any, path: str) -> str:
    """Validate that ``value`` is one of the allowed executor repositories."""
    if not isinstance(value, str) or value not in _EXECUTOR_REPOS:
        fail("invalid_executor", path)
    return value


def _validate_window(
    valid_from: str | None, valid_until: str | None, prefix: str
) -> None:
    """Ensure optional validity bounds form a strictly positive interval."""
    if (
        valid_from is not None
        and valid_until is not None
        and valid_from >= valid_until
    ):
        fail("invalid_validity_window", f"{prefix}.valid_until_ts")


def _check_time_window(
    valid_from: str | None, valid_until: str | None, now_ts: str
) -> None:
    """Enforce active validity bounds against ``now_ts``."""
    if valid_from is not None and now_ts < valid_from:
        fail("authority_not_yet_valid", "authority.valid_from_ts")
    if valid_until is not None and now_ts > valid_until:
        fail("authority_expired", "authority.valid_until_ts")


def _parse_grant(raw: Any) -> _ParsedGrant:
    """Strictly validate closed authority grant claims."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "grant")
    validate_option_keys(
        raw, required=_GRANT_REQUIRED, allowed=_GRANT_ALLOWED, prefix="grant"
    )
    v_from = opt_token(raw.get("valid_from_ts"), "ts", "grant.valid_from_ts")
    v_until = opt_token(
        raw.get("valid_until_ts"), "ts", "grant.valid_until_ts"
    )
    _validate_window(v_from, v_until, "grant")
    opt_token(raw.get("grant_id"), "id", "grant.grant_id")
    raw_hv = raw.get("halt_version")
    hv = (
        None
        if raw_hv is None
        else require_int(raw_hv, "grant.halt_version", minimum=0)
    )
    return _ParsedGrant(
        experiment_id=require_token(
            raw["experiment_id"], "id", "grant.experiment_id"
        ),
        executor_repo=_require_executor(
            raw["executor_repo"], "grant.executor_repo"
        ),
        generation=require_int(
            raw["generation"], "grant.generation", minimum=1
        ),
        holder_ref=require_token(raw["holder_ref"], "id", "grant.holder_ref"),
        process_identity=require_token(
            raw["process_identity"], "id", "grant.process_identity"
        ),
        halt_version=hv,
        valid_from_ts=v_from,
        valid_until_ts=v_until,
    )


def _parse_scope(raw: Any) -> _ParsedScope:
    """Strictly validate closed authority verification scope."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "scope")
    validate_option_keys(
        raw, required=_SCOPE_REQUIRED, allowed=_SCOPE_ALLOWED, prefix="scope"
    )
    registry = raw["registry"]
    if registry is None:
        fail("authority_provider_required", "authority.provider")
    try:
        lookup_fn = getattr(registry, "lookup_partition", None)
    except _PROVIDER_ERRORS:
        fail("authority_unreachable", "authority.provider")
    if not callable(lookup_fn):
        fail("invalid_type", "authority.provider")
    mode = raw.get("dispatch_mode", "synthetic")
    if not isinstance(mode, str) or mode not in _DISPATCH_MODES:
        fail("invalid_value", "scope.dispatch_mode")
    now_raw = raw.get("now_ts")
    now_ts = (
        utc_now_ms()
        if now_raw is None
        else require_token(now_raw, "ts", "scope.now_ts")
    )
    raw_gen = raw.get("expected_generation")
    exp_gen = (
        None
        if raw_gen is None
        else require_int(raw_gen, "scope.expected_generation", minimum=1)
    )
    raw_hv = raw.get("expected_halt_version")
    exp_hv = (
        None
        if raw_hv is None
        else require_int(raw_hv, "scope.expected_halt_version", minimum=0)
    )
    opt_token(raw.get("cell_id"), "id", "scope.cell_id")
    opt_token(raw.get("turn_id"), "id", "scope.turn_id")
    return _ParsedScope(
        experiment_id=require_token(
            raw["experiment_id"], "id", "scope.experiment_id"
        ),
        executor_repo=_require_executor(
            raw["executor_repo"], "scope.executor_repo"
        ),
        process_identity=require_token(
            raw["process_identity"], "id", "scope.process_identity"
        ),
        registry=registry,
        now_ts=now_ts,
        dispatch_mode=mode,
        expected_generation=exp_gen,
        expected_halt_version=exp_hv,
    )


def _check_provider_approval(registry: Any, dispatch_mode: str) -> None:
    """Enforce G2 gate: reject live dispatch without an approved provider."""
    try:
        kind = getattr(registry, "provider_kind")
    except _PROVIDER_ERRORS:
        fail("authority_unreachable", "authority.provider")
    if not isinstance(kind, str) or not kind:
        fail("authority_provider_unapproved", "authority.provider")
    if dispatch_mode == "live":
        if kind not in APPROVED_PRODUCTION_PROVIDERS:
            fail("production_authority_unapproved", "authority.provider")
        return
    allowed_synth = APPROVED_PRODUCTION_PROVIDERS | {"test_registry"}
    if kind not in allowed_synth:
        fail("authority_provider_unapproved", "authority.provider")


def _parse_external_record(
    raw: Any, experiment_id: str, executor_repo: str
) -> dict[str, Any]:
    """Validate an authoritative partition record returned by a registry."""
    if not isinstance(raw, Mapping):
        fail("authority_unreachable", "authority.provider")
    for key in sorted(_RECORD_REQUIRED):
        if key not in raw:
            fail("authority_unreachable", "authority.provider")
    rec_exp = require_token(
        raw["experiment_id"], "id", "authority.experiment_id"
    )
    rec_exec = _require_executor(
        raw["executor_repo"], "authority.executor_repo"
    )
    if rec_exp != experiment_id or rec_exec != executor_repo:
        fail("authority_partition_mismatch", "authority.partition")
    state = raw["state"]
    if not isinstance(state, str) or state not in AUTHORITY_STATES:
        fail("authority_inactive", "authority.state")
    v_from = opt_token(
        raw.get("valid_from_ts"), "ts", "authority.valid_from_ts"
    )
    v_until = opt_token(
        raw.get("valid_until_ts"), "ts", "authority.valid_until_ts"
    )
    _validate_window(v_from, v_until, "authority")
    return {
        "experiment_id": rec_exp,
        "executor_repo": rec_exec,
        "generation": require_int(
            raw["generation"], "authority.generation", minimum=1
        ),
        "holder_ref": require_token(
            raw["holder_ref"], "id", "authority.holder_ref"
        ),
        "process_identity": require_token(
            raw["process_identity"], "id", "authority.process_identity"
        ),
        "state": state,
        "halt_version": require_int(
            raw["halt_version"], "authority.halt_version", minimum=0
        ),
        "permits_revoked": require_bool(
            raw.get("permits_revoked", False), "authority.permits_revoked"
        ),
        "in_flight_cleared": require_bool(
            raw.get("in_flight_cleared", False), "authority.in_flight_cleared"
        ),
        "valid_from_ts": v_from,
        "valid_until_ts": v_until,
    }


def _verify_record_matches(
    parsed_grant: _ParsedGrant,
    parsed_scope: _ParsedScope,
    rec: Mapping[str, Any],
) -> None:
    """Verify active state, generation, holder, process, halt, and window."""
    state = str(rec["state"])
    if state == "quarantined":
        fail("authority_quarantined", "authority.state")
    if state == "halted":
        fail("dispatch_halted", "authority.state")
    if state == "revoked":
        fail("authority_revoked", "authority.state")
    if state != "active":
        fail("authority_inactive", "authority.state")
    if rec["permits_revoked"]:
        fail("authority_revoked", "authority.permits_revoked")
    if parsed_grant.generation != rec["generation"]:
        fail("stale_generation", "authority.generation")
    if parsed_grant.holder_ref != rec["holder_ref"]:
        fail("holder_mismatch", "authority.holder_ref")
    if (
        parsed_grant.process_identity != rec["process_identity"]
        or parsed_scope.process_identity != rec["process_identity"]
    ):
        fail("process_identity_mismatch", "authority.process_identity")
    if (
        parsed_grant.halt_version is not None
        and parsed_grant.halt_version != rec["halt_version"]
    ) or (
        parsed_scope.expected_halt_version is not None
        and parsed_scope.expected_halt_version != rec["halt_version"]
    ):
        fail("halt_version_mismatch", "authority.halt_version")
    _check_time_window(
        parsed_grant.valid_from_ts,
        parsed_grant.valid_until_ts,
        parsed_scope.now_ts,
    )
    _check_time_window(
        rec["valid_from_ts"], rec["valid_until_ts"], parsed_scope.now_ts
    )


def verify_holder_snapshot(grant: Row, scope: Row) -> Row:
    """Verify unique external execution authority and return live snapshot.

    Fails closed when the external registry is missing, unreachable,
    unapproved for live dispatch, halted, revoked, stale-generation,
    expired, or bound to a different process identity.
    """
    parsed_grant = _parse_grant(grant)
    parsed_scope = _parse_scope(scope)
    _check_provider_approval(parsed_scope.registry, parsed_scope.dispatch_mode)
    if parsed_grant.experiment_id != parsed_scope.experiment_id:
        fail("experiment_mismatch", "authority.experiment_id")
    if parsed_grant.executor_repo != parsed_scope.executor_repo:
        fail("executor_mismatch", "authority.executor_repo")
    if parsed_grant.process_identity != parsed_scope.process_identity:
        fail("process_identity_mismatch", "authority.process_identity")
    if (
        parsed_scope.expected_generation is not None
        and parsed_grant.generation != parsed_scope.expected_generation
    ):
        fail("stale_generation", "authority.generation")
    try:
        raw_rec = parsed_scope.registry.lookup_partition(
            parsed_scope.experiment_id, parsed_scope.executor_repo
        )
    except ExperimentError:
        raise
    except _PROVIDER_ERRORS:
        fail("authority_unreachable", "authority.provider")
    if raw_rec is None:
        fail("authority_not_registered", "authority.partition")
    rec = _parse_external_record(
        raw_rec, parsed_scope.experiment_id, parsed_scope.executor_repo
    )
    _verify_record_matches(parsed_grant, parsed_scope, rec)
    return freeze_row(rec)


def verify_holder(grant: Row, scope: Row) -> None:
    """Verify unique external authority for ``grant`` and ``scope``."""
    verify_holder_snapshot(grant, scope)


def _extract_window_ts(
    options: Mapping[str, Any],
) -> tuple[str | None, str | None, str]:
    """Validate optional validity window bounds and updated timestamp."""
    v_from = opt_token(
        options.get("valid_from_ts"), "ts", "authority.valid_from_ts"
    )
    v_until = opt_token(
        options.get("valid_until_ts"), "ts", "authority.valid_until_ts"
    )
    _validate_window(v_from, v_until, "authority")
    raw_upd = options.get("updated_ts")
    updated = (
        utc_now_ms()
        if raw_upd is None
        else require_token(raw_upd, "ts", "authority.updated_ts")
    )
    return v_from, v_until, updated


def _build_active_record(
    partition: tuple[str, str],
    holder_and_proc: tuple[str, str],
    gen_and_hv: tuple[int, int],
    options: Mapping[str, Any],
) -> _PartitionRecord:
    """Build a fresh active ``_PartitionRecord`` after validating options."""
    v_from, v_until, updated = _extract_window_ts(options)
    ident = _HolderIdentity(
        experiment_id=partition[0],
        executor_repo=partition[1],
        generation=gen_and_hv[0],
        holder_ref=holder_and_proc[0],
        process_identity=holder_and_proc[1],
        valid_from_ts=v_from,
        valid_until_ts=v_until,
    )
    return _PartitionRecord(
        identity=ident,
        state="active",
        halt_version=gen_and_hv[1],
        permits_revoked=False,
        in_flight_cleared=False,
        updated_ts=updated,
    )


def _mark_quarantined(rec: _PartitionRecord, reason: str) -> None:
    """Transition ``rec`` into split-brain quarantine with permits revoked."""
    rec.state = "quarantined"
    rec.permits_revoked = True
    rec.in_flight_cleared = False
    rec.halt_version += 1
    rec.halt_reason = reason
    rec.updated_ts = utc_now_ms()


class TestAuthorityRegistry:
    """Thread-safe out-of-workspace test authority registry for G2 offline use.

    Maintains at most one active holder per ``(experiment_id, executor_repo)``
    partition and strictly enforces monotonic generations and the handover
    sequence ``halt_dispatch -> revoke_permits -> confirm_in_flight_cleared ->
    transfer_holder``.
    """

    __test__: Final[bool] = False

    def __init__(self, *, reachable: bool = True) -> None:
        self._lock = threading.RLock()
        self._partitions: dict[tuple[str, str], _PartitionRecord] = {}
        self._retired_generations: dict[tuple[str, str], set[int]] = {}
        self._activated_backups: dict[tuple[str, str], dict[str, str]] = {}
        self._pause_orders: dict[tuple[str, str], PauseOrderState] = {}
        self._reachable = require_bool(reachable, "authority.reachable")

    @property
    def provider_kind(self) -> str:
        """Identify this provider as the offline G2 test registry."""
        return "test_registry"

    def set_reachable(self, reachable: bool) -> None:
        """Toggle reachability to simulate fail-closed authority outages."""
        flag = require_bool(reachable, "authority.reachable")
        with self._lock:
            self._reachable = flag

    def _require_reachable(self) -> None:
        """Fail closed whenever the simulated external service is down."""
        if not self._reachable:
            fail("authority_unreachable", "authority.provider")

    def _get_record(
        self,
        experiment_id: str,
        executor_repo: str,
        *,
        expected_generation: int | None = None,
        allow_quarantined: bool = False,
    ) -> _PartitionRecord:
        """Fetch an existing partition record and optionally check gen."""
        exp_id = require_token(experiment_id, "id", "authority.experiment_id")
        exec_repo = _require_executor(executor_repo, "authority.executor_repo")
        rec = self._partitions.get((exp_id, exec_repo))
        if rec is None:
            fail("authority_not_registered", "authority.partition")
        if not allow_quarantined and rec.state == "quarantined":
            fail("authority_quarantined", "authority.state")
        if expected_generation is not None:
            gen = require_int(
                expected_generation, "authority.generation", minimum=1
            )
            if rec.identity.generation != gen:
                fail("stale_generation", "authority.generation")
        return rec

    def _row_for(self, rec: _PartitionRecord) -> Row:
        """Return frozen partition row carrying live pause-order metadata."""
        key = (rec.identity.experiment_id, rec.identity.executor_repo)
        return rec.to_row(self._pause_orders.get(key))

    def register_holder(
        self,
        *,
        experiment_id: str,
        executor_repo: str,
        holder_ref: str,
        process_identity: str,
        **options: Unpack[HolderWindowOptions],
    ) -> Row:
        """Register the sole active holder for a responsibility partition."""
        validate_option_keys(
            options,
            required=frozenset(),
            allowed=_WINDOW_OPT_KEYS,
            prefix="authority",
        )
        key = (
            require_token(experiment_id, "id", "authority.experiment_id"),
            _require_executor(executor_repo, "authority.executor_repo"),
        )
        holder_proc = (
            require_token(holder_ref, "id", "authority.holder_ref"),
            require_token(
                process_identity, "id", "authority.process_identity"
            ),
        )
        gen = require_int(
            options.get("generation", 1), "authority.generation", minimum=1
        )
        rec = _build_active_record(key, holder_proc, (gen, 0), options)
        with self._lock:
            self._require_reachable()
            if key in self._partitions:
                fail("duplicate_active_holder", "authority.holder_ref")
            retired = self._retired_generations.setdefault(key, set())
            if gen in retired:
                fail("generation_reuse_forbidden", "authority.generation")
            self._partitions[key] = rec
            return self._row_for(rec)

    def halt_dispatch(
        self,
        experiment_id: str,
        executor_repo: str,
        *,
        generation: int | None = None,
        reason: str = "dispatch_halted",
    ) -> Row:
        """Freeze dispatch for the active generation and bump halt_version."""
        clean_reason = require_token(reason, "reason", "authority.halt_reason")
        with self._lock:
            self._require_reachable()
            rec = self._get_record(
                experiment_id, executor_repo, expected_generation=generation
            )
            if rec.state == "revoked":
                fail("authority_revoked", "authority.state")
            rec.state = "halted"
            rec.halt_version += 1
            rec.halt_reason = clean_reason
            rec.updated_ts = utc_now_ms()
            return self._row_for(rec)

    def revoke_permits(
        self,
        experiment_id: str,
        executor_repo: str,
        *,
        generation: int | None = None,
    ) -> Row:
        """Revoke old holder permits and bump halt_version before handover."""
        with self._lock:
            self._require_reachable()
            rec = self._get_record(
                experiment_id, executor_repo, expected_generation=generation
            )
            if rec.state == "active":
                fail("handover_not_halted", "authority.state")
            rec.state = "revoked"
            rec.permits_revoked = True
            rec.halt_version += 1
            rec.updated_ts = utc_now_ms()
            return self._row_for(rec)

    def confirm_in_flight_cleared(
        self,
        experiment_id: str,
        executor_repo: str,
        *,
        generation: int | None = None,
        reconciled_count: int = 0,
    ) -> Row:
        """Record that in-flight attempts for the halted generation cleared."""
        require_int(reconciled_count, "authority.reconciled_count", minimum=0)
        with self._lock:
            self._require_reachable()
            rec = self._get_record(
                experiment_id, executor_repo, expected_generation=generation
            )
            if rec.state == "active":
                fail("partition_still_active", "authority.state")
            if not rec.permits_revoked:
                fail("permits_not_revoked", "authority.permits_revoked")
            rec.in_flight_cleared = True
            rec.updated_ts = utc_now_ms()
            return self._row_for(rec)

    def transfer_holder(
        self,
        experiment_id: str,
        executor_repo: str,
        new_holder_ref: str,
        new_process_identity: str,
        **options: Unpack[TransferOptions],
    ) -> Row:
        """Register the sole next generation after halt, revoke, and audit."""
        validate_option_keys(
            options,
            required=_TRANSFER_REQUIRED,
            allowed=_TRANSFER_ALLOWED,
            prefix="authority",
        )
        exp_gen = require_int(
            options["expected_generation"], "authority.generation", minimum=1
        )
        holder_proc = (
            require_token(new_holder_ref, "id", "authority.holder_ref"),
            require_token(
                new_process_identity, "id", "authority.process_identity"
            ),
        )
        with self._lock:
            self._require_reachable()
            rec = self._get_record(
                experiment_id, executor_repo, expected_generation=exp_gen
            )
            if rec.state == "active":
                fail("handover_not_halted", "authority.state")
            if not rec.permits_revoked:
                fail("permits_not_revoked", "authority.permits_revoked")
            if not rec.in_flight_cleared:
                fail("in_flight_unreconciled", "authority.in_flight_cleared")
            key = (rec.identity.experiment_id, rec.identity.executor_repo)
            retired = self._retired_generations.setdefault(key, set())
            next_gen = rec.identity.generation + 1
            if next_gen in retired:
                fail("generation_reuse_forbidden", "authority.generation")
            updated_rec = _build_active_record(
                key, holder_proc, (next_gen, rec.halt_version + 1), options
            )
            retired.add(rec.identity.generation)
            self._partitions[key] = updated_rec
            return self._row_for(updated_rec)

    def active_holder_count(
        self, experiment_id: str, executor_repo: str
    ) -> int:
        """Return 1 when the partition has a sole active holder, else 0."""
        row = self.lookup_partition(experiment_id, executor_repo)
        is_active = (
            row is not None
            and row["state"] == "active"
            and not bool(row["permits_revoked"])
        )
        return 1 if is_active else 0

    def quarantine_conflict(
        self,
        experiment_id: str,
        executor_repo: str,
        *,
        reason: str = "split_brain_conflict",
    ) -> Row:
        """Isolate both sides of a split-brain or conflict fault."""
        clean = require_token(reason, "reason", "authority.halt_reason")
        with self._lock:
            self._require_reachable()
            rec = self._get_record(
                experiment_id, executor_repo, allow_quarantined=True
            )
            _mark_quarantined(rec, clean)
            return self._row_for(rec)

    def is_backup_activated(
        self, experiment_id: str, executor_repo: str, *, backup_key: str
    ) -> bool:
        """Return True when ``backup_key`` was already claimed on partition."""
        exp_id = require_token(experiment_id, "id", "authority.experiment_id")
        exec_repo = _require_executor(executor_repo, "authority.executor_repo")
        ckey = require_token(backup_key, "id", "authority.backup_key")
        with self._lock:
            self._require_reachable()
            return ckey in self._activated_backups.get((exp_id, exec_repo), {})

    def claim_backup_activation(
        self,
        experiment_id: str,
        executor_repo: str,
        *,
        backup_key: str,
        holder_ref: str,
    ) -> bool:
        """Record first backup activation; quarantine partition on replay."""
        exp_id = require_token(experiment_id, "id", "authority.experiment_id")
        exec_repo = _require_executor(executor_repo, "authority.executor_repo")
        ckey = require_token(backup_key, "id", "authority.backup_key")
        holder = require_token(holder_ref, "id", "authority.holder_ref")
        key = (exp_id, exec_repo)
        with self._lock:
            self._require_reachable()
            rec = self._get_record(exp_id, exec_repo, allow_quarantined=True)
            claimed = self._activated_backups.setdefault(key, {})
            if ckey in claimed:
                _mark_quarantined(rec, "duplicate_backup_activation")
                return False
            claimed[ckey] = holder
            return True

    def apply_pause_order(
        self,
        experiment_id: str,
        executor_repo: str,
        **options: Unpack[PauseOrderOptions],
    ) -> Row:
        """Apply monotonic blind pause order; reject stale versions."""
        ver, p_all, cells, reason = parse_pause_order_opts(options)
        with self._lock:
            self._require_reachable()
            rec = self._get_record(experiment_id, executor_repo)
            key = (rec.identity.experiment_id, rec.identity.executor_repo)
            p_state = self._pause_orders.setdefault(key, PauseOrderState())
            if ver < p_state.version:
                fail("stale_pause_order", "authority.pause_order_version")
            if ver == p_state.version:
                same = (p_state.paused_all, p_state.paused_cells) == (
                    p_all,
                    cells,
                )
                if not same:
                    fail("stale_pause_order", "authority.pause_order_version")
                return rec.to_row(p_state)
            p_state.version, p_state.paused_all = ver, p_all
            p_state.paused_cells = cells
            rec.halt_version += 1
            if p_all and rec.state not in ("revoked", "quarantined"):
                rec.state, rec.halt_reason = "halted", reason
            rec.updated_ts = utc_now_ms()
            return rec.to_row(p_state)

    def lookup_partition(
        self, experiment_id: str, executor_repo: str
    ) -> Row | None:
        """Look up the authoritative live record for one partition."""
        exp_id = require_token(experiment_id, "id", "authority.experiment_id")
        exec_repo = _require_executor(executor_repo, "authority.executor_repo")
        key = (exp_id, exec_repo)
        with self._lock:
            self._require_reachable()
            rec = self._partitions.get(key)
            if rec is None:
                return None
            return rec.to_row(self._pause_orders.get(key))

    def query_state(self, experiment_id: str, executor_repo: str) -> Row:
        """Query live generation, halt version, and state, or fail closed."""
        row = self.lookup_partition(experiment_id, executor_repo)
        if row is None:
            fail("authority_not_registered", "authority.partition")
        return row

    def issue_grant(self, experiment_id: str, executor_repo: str) -> Row:
        """Build a frozen authority grant row matching the active holder."""
        row = self.query_state(experiment_id, executor_repo)
        return freeze_row(
            {
                "experiment_id": row["experiment_id"],
                "executor_repo": row["executor_repo"],
                "generation": row["generation"],
                "holder_ref": row["holder_ref"],
                "process_identity": row["process_identity"],
                "halt_version": row["halt_version"],
                "valid_from_ts": row["valid_from_ts"],
                "valid_until_ts": row["valid_until_ts"],
            }
        )
