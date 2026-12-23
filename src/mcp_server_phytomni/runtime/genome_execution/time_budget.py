# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Single-conversion time budgets, deadline guards, and stop decisions.

Separates parent deadline, single remote execution timeout, polling budget,
and HTTP request timeout. Remote minute conversion occurs exactly once at
the submission boundary; Relay peers validate the unit-bearing projection
without dividing by 60 again. Soft thresholds remain advisory only, and
hard deadlines never fabricate a terminal timeout before exit proof.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Mapping
from typing import Any, Final, NamedTuple, NoReturn

from ...contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    load_strict_json_bytes,
)
from ...contracts.genome_execution import (
    FORBIDDEN_VERSION_TOKENS,
    KNOWN_TIME_UNITS,
    Policy,
    TimeUnit,
    validate_policy,
)
from .admission import Permit
from .admission_record import Parent
from .platform import PrebindProof

__all__ = [
    "EIHEALTH_MAX_MINUTES",
    "EIHEALTH_MIN_MINUTES",
    "RELAY_TIMEOUT_PROJECTION_HEADER",
    "TIMEOUT_PROJECTION_FIELD",
    "TIMEOUT_PROJECTION_SCHEMA_VERSION",
    "TimeBudgetError",
    "ClockAnchor",
    "BudgetClock",
    "effective_now",
    "TimeBudgetBreakdown",
    "TimeTier",
    "TimeTierPolicy",
    "TierSelectionOptions",
    "TierSelection",
    "select_time_tier",
    "minutes",
    "TimeoutProjection",
    "ProjectionContext",
    "project_remote_timeout",
    "ValidationOptions",
    "validate_projection_integrity",
    "validate_projected_timeout",
    "encode_timeout_projection_header",
    "resolve_platform_timeout_policy",
    "validate_relay_timeout_body",
    "DeadlineCheck",
    "DeadlineDecision",
    "evaluate_deadline",
]

TIMEOUT_PROJECTION_SCHEMA_VERSION: Final[int] = 1
TIMEOUT_PROJECTION_FIELD: Final[str] = "timeout_projection"
RELAY_TIMEOUT_PROJECTION_HEADER: Final[str] = "X-Phytomni-Timeout-Projection"
EIHEALTH_MIN_MINUTES: Final[int] = 1
EIHEALTH_MAX_MINUTES: Final[int] = 144000

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_ROUTING_MODES: Final[frozenset[str]] = frozenset({"direct", "auto"})
_PROJECTION_INT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "schema_version",
        "value",
        "source_net_seconds",
        "parent_deadline_utc",
        "cap_value",
        "stop_reserve_seconds",
        "delivery_reserve_seconds",
    }
)
_PROJECTION_STR_FIELDS: Final[frozenset[str]] = frozenset(
    {"unit", "policy_version", "policy_digest"}
)


class TimeBudgetError(ValueError):
    """Fail-closed timeout projection or deadline validation error."""

    def __init__(self, code: str, detail: str, status_code: int = 400) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
        self.status_code = status_code


def _fail(code: str, detail: str, status_code: int = 400) -> NoReturn:
    raise TimeBudgetError(code, detail, status_code)


class ClockAnchor(NamedTuple):
    """In-process wall and monotonic anchor guarding against rollback."""

    wall_at_start: int
    mono_at_start: float


class BudgetClock:
    """Injectable clock combining persisted UTC epoch with monotonic guard."""

    def __init__(
        self,
        wall_fn: Callable[[], int],
        mono_fn: Callable[[], float],
        anchor: ClockAnchor | None = None,
    ) -> None:
        self._wall_fn = wall_fn
        self._mono_fn = mono_fn
        self.anchor = anchor or ClockAnchor(wall_fn(), mono_fn())

    def now(self) -> int:
        """Return effective UTC seconds resistant to wall-clock rollback."""
        return effective_now(self._wall_fn(), self._mono_fn(), self.anchor)

    def reanchor(self) -> ClockAnchor:
        """Refresh the anchor using a single monotonic clock sample."""
        mono = self._mono_fn()
        updated = ClockAnchor(
            effective_now(self._wall_fn(), mono, self.anchor), mono
        )
        self.anchor = updated
        return updated


class TimeBudgetBreakdown(NamedTuple):
    """Independent time budgets plus advisory-only soft thresholds."""

    parent_deadline_utc: int
    single_remote_timeout_seconds: int
    poll_interval_seconds: int
    max_poll_seconds: int
    http_request_timeout_seconds: int
    expected_duration_seconds: int | None = None
    suspect_stall_seconds: int | None = None

    def validate(self) -> None:
        """Verify all four independent budgets and optional soft bounds."""
        for label in (
            "parent_deadline_utc",
            "single_remote_timeout_seconds",
            "poll_interval_seconds",
            "max_poll_seconds",
            "http_request_timeout_seconds",
        ):
            _require_positive_int(getattr(self, label), label)
        if self.max_poll_seconds < self.poll_interval_seconds:
            _fail("invalid_poll_budget", "max_poll must be >= poll_interval")
        _require_opt_positive(
            self.expected_duration_seconds, "expected_duration_seconds"
        )
        _require_opt_positive(
            self.suspect_stall_seconds, "suspect_stall_seconds"
        )


class TimeTier(NamedTuple):
    """Platform-published authorized execution time tier."""

    tier_id: str
    max_parent_seconds: int
    max_single_remote_seconds: int
    stop_reserve_seconds: int
    delivery_reserve_seconds: int
    cap_minutes: int
    downstream_time_unit: str
    unit_confirmed: bool


class TimeTierPolicy(NamedTuple):
    """Versioned collection of platform-authorized time tiers."""

    policy_version: str
    tiers: tuple[TimeTier, ...]


class TierSelectionOptions(NamedTuple):
    """Optional controls passed to :func:`select_time_tier`."""

    routing_mode: str = "direct"
    bot_selected_single_seconds: int | None = None
    model_suggested_seconds: int | None = None
    user_deadline_override: int | None = None


class TierSelection(NamedTuple):
    """Result of Bot tier selection with model suggestions advisory only."""

    tier: TimeTier
    policy_version: str
    authorized_single_seconds: int
    advisory_model_seconds: int | None
    model_suggestion_ignored: bool
    model_suggestion_clamped: bool
    routing_mode: str
    reason: str


class TimeoutProjection(NamedTuple):
    """Unit-bearing timeout converted at most once at the submit boundary."""

    schema_version: int
    value: int
    unit: str
    source_net_seconds: int
    parent_deadline_utc: int
    cap_value: int
    converted_once: bool
    policy_version: str
    policy_digest: str
    stop_reserve_seconds: int
    delivery_reserve_seconds: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize this projection into a plain JSON-compatible mapping."""
        return dict(self._asdict())

    @classmethod
    def from_dict(cls, raw: object) -> TimeoutProjection:
        """Strictly parse and mathematically verify one projection mapping."""
        expected = frozenset(cls._fields)
        if not isinstance(raw, Mapping) or not all(
            isinstance(key, str) for key in raw
        ):
            _fail("invalid_timeout_projection", "expected JSON object")
        if set(raw.keys()) != expected:
            _fail("invalid_timeout_projection", "unexpected projection keys")
        for name in _PROJECTION_INT_FIELDS:
            _require_strict_int(raw[name], name)
        for name in _PROJECTION_STR_FIELDS:
            if not isinstance(raw[name], str) or not raw[name]:
                _fail("invalid_timeout_projection", f"invalid {name}")
        if raw["converted_once"] is not True:
            _fail("timeout_not_single_converted", "converted_once != True")
        proj = cls(
            raw["schema_version"],
            raw["value"],
            raw["unit"],
            raw["source_net_seconds"],
            raw["parent_deadline_utc"],
            raw["cap_value"],
            True,
            raw["policy_version"],
            raw["policy_digest"],
            raw["stop_reserve_seconds"],
            raw["delivery_reserve_seconds"],
        )
        _verify_projection_math(proj)
        return proj


class ProjectionContext(NamedTuple):
    """Inputs required to project one single-conversion remote timeout."""

    parent: Parent
    policy: Policy
    now: int
    downstream_time_unit: str
    unit_confirmed: bool
    authorized_single_seconds: int
    cap_min: int | None = None
    stop_reserve_seconds: int | None = None
    delivery_reserve_seconds: int | None = None
    prebind_proof: PrebindProof | None = None
    permit: Permit | None = None


class ValidationOptions(NamedTuple):
    """Receiver-side invariants checked without repeating unit conversion."""

    now: int
    expected_unit: str
    max_cap_value: int | None = None
    expected_policy_version: str | None = None
    expected_policy_digest: str | None = None
    payload_timeout: object = None


class DeadlineCheck(NamedTuple):
    """Inputs evaluated for soft advisories and hard-deadline termination."""

    parent_deadline_utc: int
    effective_now: int
    remote_exit_confirmed: bool = False
    expected_duration_seconds: int | None = None
    suspect_stall_seconds: int | None = None
    elapsed_seconds: int | None = None


class DeadlineDecision(NamedTuple):
    """Controlled-termination decision derived from deadline and exit proof."""

    expired: bool
    effective_now: int
    parent_deadline_utc: int
    remaining_seconds: int
    allow_new_dispatch: bool
    allow_normal_publication: bool
    stop_requested: bool
    reconcile_allowed: bool
    containment_allowed: bool
    cleanup_allowed: bool
    remote_exit_confirmed: bool
    confirmed_timeout_terminal: bool
    status: str
    advisory_signals: tuple[str, ...]


def _require_strict_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail("invalid_integer", f"{label} must be a strict int")
    return value


def _require_non_neg_int(value: object, label: str) -> int:
    parsed = _require_strict_int(value, label)
    if parsed < 0:
        _fail("invalid_integer", f"{label} must be >= 0")
    return parsed


def _require_positive_int(value: object, label: str) -> int:
    parsed = _require_strict_int(value, label)
    if parsed < 1:
        _fail("invalid_integer", f"{label} must be >= 1")
    return parsed


def _require_opt_positive(value: object, label: str) -> int | None:
    return None if value is None else _require_positive_int(value, label)


def _remaining_after_reserves(
    deadline: int, now: int, stop_res: int, deliv_res: int
) -> int:
    return deadline - now - stop_res - deliv_res


def _require_finite_monotonic(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail("invalid_monotonic", f"{label} must be a finite number")
    parsed = float(value)
    if not math.isfinite(parsed):
        _fail("invalid_monotonic", f"{label} must be a finite number")
    return parsed


def _require_pinned_token(value: object, label: str) -> str:
    if not isinstance(value, str) or not value or value != value.strip():
        _fail("invalid_token", f"{label} must be pinned text")
    if value.lower() in FORBIDDEN_VERSION_TOKENS:
        _fail("latest_fallback_forbidden", f"{label} forbids {value!r}")
    return value


def _verify_projection_math(proj: TimeoutProjection) -> None:
    if proj.schema_version != TIMEOUT_PROJECTION_SCHEMA_VERSION:
        _fail("unsupported_projection_schema", "unsupported schema version")
    _require_pinned_token(proj.policy_version, "policy_version")
    if not _HEX64_RE.fullmatch(proj.policy_digest):
        _fail("invalid_policy_digest", "policy_digest must be 64-hex sha256")
    for label in ("value", "cap_value", "parent_deadline_utc"):
        _require_positive_int(getattr(proj, label), label)
    for label in ("stop_reserve_seconds", "delivery_reserve_seconds"):
        _require_non_neg_int(getattr(proj, label), label)
    if proj.unit not in KNOWN_TIME_UNITS:
        _fail("unknown_time_unit", f"unknown time unit: {proj.unit!r}")
    if proj.value > proj.cap_value:
        _fail("timeout_exceeds_cap", "projected value exceeds platform cap")
    if proj.unit == TimeUnit.MINUTES.value:
        expected = minutes(proj.source_net_seconds, proj.cap_value)
        if expected is None or proj.value != expected:
            _fail("timeout_conversion_mismatch", "bad minute conversion")
        return
    if proj.source_net_seconds < 1 or proj.value != min(
        proj.source_net_seconds, proj.cap_value
    ):
        _fail("timeout_conversion_mismatch", "bad second conversion")


def minutes(net_s: int, cap_min: int) -> int | None:
    """Convert net seconds to whole minutes once, or ``None`` if ``< 60``.

    Floors positive budgets of at least 60 seconds and clamps them to
    ``cap_min``. Sub-minute, zero, and negative budgets return ``None`` so
    callers refuse dispatch rather than submitting zero or rounding up.
    """
    net = _require_strict_int(net_s, "net_s")
    cap = _require_positive_int(cap_min, "cap_min")
    if net < 60:
        return None
    return min(net // 60, cap)


def effective_now(wall_now: int, mono_now: float, anchor: ClockAnchor) -> int:
    """Return effective UTC seconds protected against wall-clock rollback."""
    wall = _require_non_neg_int(wall_now, "wall_now")
    mono = _require_finite_monotonic(mono_now, "mono_now")
    anchor_wall = _require_non_neg_int(anchor.wall_at_start, "wall_at_start")
    anchor_mono = _require_finite_monotonic(
        anchor.mono_at_start, "mono_at_start"
    )
    elapsed = int(max(0.0, mono - anchor_mono))
    return max(wall, anchor_wall + elapsed)


def _validate_tier_entry(tier: TimeTier) -> None:
    _require_pinned_token(tier.tier_id, "tier_id")
    max_parent = _require_positive_int(
        tier.max_parent_seconds, "max_parent_seconds"
    )
    max_single = _require_positive_int(
        tier.max_single_remote_seconds, "max_single_remote_seconds"
    )
    stop_res = _require_non_neg_int(
        tier.stop_reserve_seconds, "stop_reserve_seconds"
    )
    deliv_res = _require_non_neg_int(
        tier.delivery_reserve_seconds, "delivery_reserve_seconds"
    )
    if max_single > max_parent - stop_res - deliv_res:
        _fail("invalid_time_tier", "max_single exceeds parent minus reserves")
    _require_positive_int(tier.cap_minutes, "cap_minutes")
    if tier.unit_confirmed is not True or (
        tier.downstream_time_unit not in KNOWN_TIME_UNITS
    ):
        _fail("unconfirmed_time_unit", "tier unit must be confirmed")


def _evaluate_model_suggestion(
    suggestion: int | None, tier_cap: int
) -> tuple[int | None, bool, bool, str]:
    if suggestion is None:
        return None, False, False, "authorized_tier_default"
    if isinstance(suggestion, bool) or not isinstance(suggestion, int):
        return None, True, False, "model_suggestion_invalid_ignored"
    if suggestion <= 0:
        return suggestion, True, False, "model_suggestion_non_positive_ignored"
    if suggestion > tier_cap:
        return suggestion, False, True, "model_suggestion_clamped_to_tier_cap"
    return suggestion, True, False, "model_suggestion_advisory_only"


def _resolve_tier_map(policy: TimeTierPolicy, requested_tier: str) -> TimeTier:
    tier_id = _require_pinned_token(requested_tier, "requested_tier")
    tier_map: dict[str, TimeTier] = {}
    for item in policy.tiers:
        if item.tier_id in tier_map:
            _fail("duplicate_time_tier", f"duplicate tier: {item.tier_id}")
        tier_map[item.tier_id] = item
    if tier_id not in tier_map:
        _fail("tier_not_authorized", f"unknown time tier: {tier_id}")
    tier = tier_map[tier_id]
    _validate_tier_entry(tier)
    return tier


def select_time_tier(
    policy: TimeTierPolicy,
    requested_tier: str,
    *,
    options: TierSelectionOptions | None = None,
) -> TierSelection:
    """Select one authorized tier with identical direct and auto rules."""
    opts = options or TierSelectionOptions()
    if opts.user_deadline_override is not None:
        _fail("user_deadline_override_forbidden", "user deadlines disabled")
    if opts.routing_mode not in _ROUTING_MODES:
        _fail("invalid_routing_mode", f"unsupported mode: {opts.routing_mode}")
    policy_version = _require_pinned_token(
        policy.policy_version, "policy_version"
    )
    tier = _resolve_tier_map(policy, requested_tier)
    if opts.bot_selected_single_seconds is None:
        authorized = tier.max_single_remote_seconds
    else:
        authorized = _require_positive_int(
            opts.bot_selected_single_seconds, "bot_selected_single_seconds"
        )
        if authorized > tier.max_single_remote_seconds:
            _fail("single_timeout_exceeds_tier", "exceeds authorized tier cap")
    advisory, ignored, clamped, reason = _evaluate_model_suggestion(
        opts.model_suggested_seconds, tier.max_single_remote_seconds
    )
    return TierSelection(
        tier=tier,
        policy_version=policy_version,
        authorized_single_seconds=authorized,
        advisory_model_seconds=advisory,
        model_suggestion_ignored=ignored,
        model_suggestion_clamped=clamped,
        routing_mode=opts.routing_mode,
        reason=reason,
    )


def _check_projection_auth(ctx: ProjectionContext, now: int) -> None:
    if ctx.unit_confirmed is not True or (
        ctx.downstream_time_unit not in KNOWN_TIME_UNITS
    ):
        _fail("unconfirmed_time_unit", "downstream unit must be confirmed")
    if ctx.permit is not None and (
        not isinstance(ctx.permit, Permit) or ctx.permit.allowed is not True
    ):
        _fail("permit_not_allowed", "permit is not admissible")
    if ctx.prebind_proof is not None and (
        not isinstance(ctx.prebind_proof, PrebindProof)
        or not (
            ctx.prebind_proof.issued_at <= now < ctx.prebind_proof.expires_at
        )
    ):
        _fail("prebind_window_invalid", "prebind proof invalid at now", 409)


def _check_projection_context(
    ctx: ProjectionContext,
) -> tuple[int, int, int, int]:
    if not isinstance(ctx.parent, Parent):
        _fail("invalid_parent", "parent must be Parent")
    if not ctx.parent.accepted or ctx.parent.conflict:
        _fail(
            "parent_not_accepted", "parent must be accepted without conflict"
        )
    if not isinstance(ctx.policy, Policy) or validate_policy(ctx.policy):
        _fail("invalid_policy", "locked policy is invalid")
    if (
        ctx.parent.policy_version != ctx.policy.policy_version
        or ctx.parent.policy_digest != ctx.policy.policy_digest
    ):
        _fail("policy_mismatch", "policy differs from accepted parent", 409)
    if (
        ctx.parent.deadline
        > ctx.parent.accepted_at + ctx.policy.parent_deadline_seconds
    ):
        _fail("deadline_exceeds_policy", "parent deadline exceeds policy", 409)
    now = _require_non_neg_int(ctx.now, "now")
    if now < ctx.parent.accepted_at:
        _fail("clock_before_acceptance", "now precedes parent acceptance")
    _check_projection_auth(ctx, now)
    authorized = _require_positive_int(
        ctx.authorized_single_seconds, "authorized_single_seconds"
    )
    if authorized > ctx.policy.max_remote_execution_seconds:
        _fail("single_timeout_exceeds_policy", "exceeds locked policy max")
    stop_res = (
        ctx.policy.stop_reserve_seconds
        if ctx.stop_reserve_seconds is None
        else _require_non_neg_int(
            ctx.stop_reserve_seconds, "stop_reserve_seconds"
        )
    )
    deliv_res = (
        ctx.policy.delivery_reserve_seconds
        if ctx.delivery_reserve_seconds is None
        else _require_non_neg_int(
            ctx.delivery_reserve_seconds, "delivery_reserve_seconds"
        )
    )
    if (
        stop_res < ctx.policy.stop_reserve_seconds
        or deliv_res < ctx.policy.delivery_reserve_seconds
    ):
        _fail("reserve_below_policy", "reserves below locked policy")
    return now, authorized, stop_res, deliv_res


class _ProjectedValues(NamedTuple):
    net_s: int
    unit: str
    cap_val: int
    value: int
    reserves: tuple[int, int]


def _build_projection(
    ctx: ProjectionContext, spec: _ProjectedValues
) -> TimeoutProjection:
    return TimeoutProjection(
        TIMEOUT_PROJECTION_SCHEMA_VERSION,
        spec.value,
        spec.unit,
        spec.net_s,
        ctx.parent.deadline,
        spec.cap_val,
        True,
        ctx.parent.policy_version,
        ctx.parent.policy_digest,
        spec.reserves[0],
        spec.reserves[1],
    )


def project_remote_timeout(
    ctx: ProjectionContext,
) -> TimeoutProjection | None:
    """Compute a single boundary timeout projection from parent budget.

    Returns ``None`` when the remaining net budget after subtracting stop and
    delivery reserves cannot support a minimum dispatchable unit (``< 60s``
    for minutes, ``< 1s`` for seconds).
    """
    now, authorized, stop_res, deliv_res = _check_projection_context(ctx)
    rem = _remaining_after_reserves(
        ctx.parent.deadline, now, stop_res, deliv_res
    )
    net_s = min(authorized, rem)
    if net_s < ctx.policy.min_remote_dispatch_seconds:
        return None
    if ctx.downstream_time_unit == TimeUnit.MINUTES.value:
        if ctx.cap_min is None:
            _fail("missing_platform_cap", "cap_min required for minutes")
        cap_val = _require_positive_int(ctx.cap_min, "cap_min")
        converted = minutes(net_s, cap_val)
        if converted is None:
            return None
        return _build_projection(
            ctx,
            _ProjectedValues(
                net_s,
                TimeUnit.MINUTES.value,
                cap_val,
                converted,
                (stop_res, deliv_res),
            ),
        )
    if net_s < 1:
        return None
    cap_s = ctx.policy.max_remote_execution_seconds
    return _build_projection(
        ctx,
        _ProjectedValues(
            net_s,
            TimeUnit.SECONDS.value,
            cap_s,
            min(net_s, cap_s),
            (stop_res, deliv_res),
        ),
    )


def validate_projection_integrity(raw: object) -> TimeoutProjection:
    """Validate projection structure and conversion math without wall clock."""
    if isinstance(raw, TimeoutProjection):
        return TimeoutProjection.from_dict(raw.to_dict())
    return TimeoutProjection.from_dict(raw)


def validate_projected_timeout(
    raw: object, options: ValidationOptions
) -> TimeoutProjection:
    """Validate a received projection without dividing by 60 a second time."""
    if options.expected_unit not in KNOWN_TIME_UNITS:
        _fail("unknown_time_unit", f"bad unit: {options.expected_unit!r}")
    now = _require_non_neg_int(options.now, "now")
    proj = validate_projection_integrity(raw)
    if proj.unit != options.expected_unit:
        _fail("time_unit_mismatch", f"expected {options.expected_unit}")
    if options.max_cap_value is not None:
        max_cap = _require_positive_int(options.max_cap_value, "max_cap_value")
        if proj.cap_value > max_cap or proj.value > max_cap:
            _fail("timeout_exceeds_cap", "exceeds receiver platform cap")
    if (
        options.expected_policy_version is not None
        and proj.policy_version != options.expected_policy_version
    ):
        _fail("policy_version_mismatch", "policy_version mismatch", 409)
    if (
        options.expected_policy_digest is not None
        and proj.policy_digest != options.expected_policy_digest
    ):
        _fail("policy_digest_mismatch", "policy_digest mismatch", 409)
    if now >= proj.parent_deadline_utc:
        _fail("parent_deadline_expired", "parent deadline expired", 409)
    rem = _remaining_after_reserves(
        proj.parent_deadline_utc,
        now,
        proj.stop_reserve_seconds,
        proj.delivery_reserve_seconds,
    )
    min_needed = 60 if proj.unit == TimeUnit.MINUTES.value else 1
    if rem < min_needed:
        _fail("parent_budget_exhausted", "below dispatch minimum", 409)
    required_seconds = (
        proj.value * 60 if proj.unit == TimeUnit.MINUTES.value else proj.value
    )
    if required_seconds > rem:
        _fail(
            "timeout_exceeds_remaining_budget",
            "projected timeout exceeds current remaining net budget",
            409,
        )
    if options.payload_timeout is not None:
        payload_val = _require_strict_int(
            options.payload_timeout, "payload_timeout"
        )
        if payload_val != proj.value:
            _fail("timeout_payload_mismatch", "payload timeout mismatch")
    return proj


def encode_timeout_projection_header(projection: TimeoutProjection) -> str:
    """Encode a validated projection compactly for Relay header transport."""
    validated = validate_projection_integrity(projection)
    return canonical_json_bytes(validated.to_dict()).decode("utf-8")


def _parse_header_projection(raw_header: str) -> TimeoutProjection:
    try:
        parsed = load_strict_json_bytes(raw_header.encode("utf-8"))
    except (UnicodeDecodeError, CanonicalJsonError) as exc:
        raise TimeBudgetError("invalid_timeout_projection", str(exc)) from None
    return TimeoutProjection.from_dict(parsed)


def resolve_platform_timeout_policy(
    platform_config: object,
) -> tuple[str, int]:
    """Return explicitly confirmed ``(unit, cap)`` or fail closed (409)."""
    raw_unit = (
        getattr(platform_config, "ANALYSIS_TIME_UNIT", None)
        if platform_config is not None
        else None
    )
    if raw_unit is None:
        _fail(
            "unconfirmed_platform_time_unit",
            "ANALYSIS_TIME_UNIT must be explicitly confirmed",
            409,
        )
    if not isinstance(raw_unit, str) or raw_unit not in KNOWN_TIME_UNITS:
        _fail("unknown_time_unit", f"invalid platform unit: {raw_unit!r}")
    cap_attr = (
        "ANALYSIS_TIMEOUT_CAP_MINUTES"
        if raw_unit == TimeUnit.MINUTES.value
        else "ANALYSIS_TIMEOUT_CAP_SECONDS"
    )
    raw_cap = (
        getattr(platform_config, cap_attr, None)
        if platform_config is not None
        else None
    )
    if raw_cap is None:
        _fail(
            "unconfirmed_platform_timeout_cap",
            f"{cap_attr} must be explicitly configured",
            409,
        )
    return raw_unit, _require_positive_int(raw_cap, cap_attr)


def _load_strict_analysis_object(body: bytes) -> dict[str, Any]:
    try:
        strict = load_strict_json_bytes(body)
    except (UnicodeDecodeError, CanonicalJsonError) as exc:
        raise TimeBudgetError("invalid_request", str(exc)) from None
    if not isinstance(strict, dict):
        _fail("invalid_request", "expected JSON object")
    return strict


def validate_relay_timeout_body(
    body: bytes,
    *,
    header_value: str | None,
    now: int,
    platform_config: object = None,
) -> bytes:
    """Validate and strip an optional Relay timeout projection envelope."""
    try:
        probe = json.loads(body)
    except (UnicodeDecodeError, ValueError):
        if header_value is not None:
            _fail("invalid_request", "invalid analysis payload")
        return body
    if not isinstance(probe, dict):
        if header_value is not None:
            _fail("invalid_request", "expected JSON object")
        return body
    has_body = TIMEOUT_PROJECTION_FIELD in probe
    if header_value is None and not has_body:
        return body
    payload = _load_strict_analysis_object(body)
    header_proj = (
        _parse_header_projection(header_value)
        if header_value is not None
        else None
    )
    body_proj = (
        validate_projection_integrity(payload.pop(TIMEOUT_PROJECTION_FIELD))
        if has_body
        else None
    )
    if (
        header_proj is not None
        and body_proj is not None
        and header_proj != body_proj
    ):
        _fail("conflicting_timeout_projection", "header and body differ")
    chosen = header_proj if header_proj is not None else body_proj
    if "timeout" not in payload or payload["timeout"] is None:
        _fail("missing_timeout_value", "explicit payload timeout required")
    expected_unit, max_cap = resolve_platform_timeout_policy(platform_config)
    validate_projected_timeout(
        chosen,
        ValidationOptions(
            now=now,
            expected_unit=expected_unit,
            max_cap_value=max_cap,
            payload_timeout=payload["timeout"],
        ),
    )
    return json.dumps(
        payload, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")


def _collect_soft_advisories(check: DeadlineCheck) -> tuple[str, ...]:
    if check.elapsed_seconds is None:
        return ()
    elapsed = _require_non_neg_int(check.elapsed_seconds, "elapsed_seconds")
    expected = _require_opt_positive(
        check.expected_duration_seconds, "expected_duration_seconds"
    )
    stall = _require_opt_positive(
        check.suspect_stall_seconds, "suspect_stall_seconds"
    )
    signals: list[str] = []
    if expected is not None and elapsed > expected:
        signals.append("expected_duration_exceeded")
    if stall is not None and elapsed > stall:
        signals.append("shadow_stall_suspected")
    return tuple(signals)


def evaluate_deadline(check: DeadlineCheck) -> DeadlineDecision:
    """Evaluate soft advisories and hard-deadline controlled termination."""
    deadline = _require_positive_int(
        check.parent_deadline_utc, "parent_deadline_utc"
    )
    now = _require_non_neg_int(check.effective_now, "effective_now")
    if not isinstance(check.remote_exit_confirmed, bool):
        _fail("invalid_bool", "remote_exit_confirmed must be a bool")
    advisories = _collect_soft_advisories(check)
    expired = now >= deadline
    exit_ok = check.remote_exit_confirmed
    if expired:
        status = (
            "deadline_reached_exit_confirmed"
            if exit_ok
            else "deadline_reached_awaiting_exit"
        )
    elif "shadow_stall_suspected" in advisories:
        status = "shadow_stall_suspected"
    elif "expected_duration_exceeded" in advisories:
        status = "soft_expected_exceeded"
    else:
        status = "within_budget"
    return DeadlineDecision(
        expired=expired,
        effective_now=now,
        parent_deadline_utc=deadline,
        remaining_seconds=0 if expired else deadline - now,
        allow_new_dispatch=not expired,
        allow_normal_publication=not expired,
        stop_requested=expired,
        reconcile_allowed=True,
        containment_allowed=True,
        cleanup_allowed=True,
        remote_exit_confirmed=exit_ok,
        confirmed_timeout_terminal=expired and exit_ok,
        status=status,
        advisory_signals=advisories,
    )
