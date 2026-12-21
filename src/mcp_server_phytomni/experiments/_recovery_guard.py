# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Five-boundary holder version lock, pause order, and blind drift alert."""

from __future__ import annotations

import contextlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, NotRequired, Required, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from ._recovery_types import (
    HOLDER_BOUNDARIES,
    VERSION_LOCK_FIELDS,
    RecoveryRow,
    parse_version_lock,
    reject_blind_keys,
    reject_secret_keys,
)
from .authority import verify_holder_snapshot
from .materials import utc_now_ms
from .recording import (
    ExperimentError,
    fail,
    hash_canonical_json,
    is_sequence,
    opt_token,
    require_bool,
    require_id_list,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "HolderBoundaryOptions",
    "check_holder_boundary",
    "check_holder_may_send",
    "validate_new_version_batch",
]

_HOLDER_REQ: Final[frozenset[str]] = word_set("experiment_id executor_repo")
_HOLDER_ALL: Final[frozenset[str]] = _HOLDER_REQ | word_set(
    "plan_digest batch_id cell_id grant scope registry workspace "
    "current_pause_order_version last_trusted_point active_pause_cells "
    "active_pause_all"
)
_PAUSE_ORDER_REQ: Final[frozenset[str]] = word_set(
    "decision_version directive_kind"
)
_PAUSE_ORDER_ALL: Final[frozenset[str]] = _PAUSE_ORDER_REQ | word_set(
    "experiment_id plan_digest executor_repo pause_all paused_cells "
    "still_paused_cells released_cells pause_decision_version scope_digest "
    "directive_digest schema_version pause_protocol_version resumable "
    "release_allowed blocking_reasons missing_executors affected_batches "
    "dependency_ref scope_mode scope_summary"
)
_SCOPE_MODES: Final[frozenset[str]] = word_set(
    "comparison_closure shared_dependency_batches full_experiment "
    "partition_local"
)
_BATCH_META_REQ: Final[frozenset[str]] = word_set("batch_id version_lock")
_URL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:https?|wss?|ftp)://", re.IGNORECASE
)
_DRIFT_TRIGGERS: Final[dict[str, str]] = {
    "model_version": "deployment_drift",
    "deployment_version": "deployment_drift",
    "workflow_version": "workflow_drift",
    "template_digest": "template_drift",
    "material_digest": "data_snapshot_drift",
    "contract_version": "dependency_drift",
}
_EXECUTORS: Final[frozenset[str]] = word_set("bot manuscript")
_DIRECTIVE_KINDS: Final[frozenset[str]] = word_set("pause hold release")


class HolderBoundaryOptions(TypedDict):
    """Keyword arguments accepted by ``check_holder_boundary``."""

    expected_versions: Required[Row]
    observed_versions: Required[Row]
    pause_order: NotRequired[Row | None]
    scope_verified: NotRequired[bool]
    now_ts: NotRequired[str | None]


@dataclass(frozen=True, slots=True)
class _DriftAlertInput:
    """Bundled context for assembling a sanitized blind drift alert."""

    holder: Mapping[str, Any]
    drifted_fields: tuple[str, ...]
    expected: Mapping[str, Any]
    observed: Mapping[str, Any]
    scope_verified: bool
    decision_version: int
    now_ts: str


def _check_no_urls(node: Any, path: str) -> None:
    """Reject raw URLs or endpoints inside blind alerts."""
    stack: list[Any] = [node]
    while stack:
        cur = stack.pop()
        if isinstance(cur, str) and _URL_RE.search(cur):
            fail("url_leak_forbidden", path)
        elif isinstance(cur, Mapping):
            stack.extend(cur.values())
        elif is_sequence(cur):
            stack.extend(cur)


def _best_effort_halt_partition(
    holder: Mapping[str, Any],
    exp_id: str,
    exec_repo: str,
    reason: str,
) -> None:
    """Halt external authority registry and local workspace on drift."""
    reg = holder.get("registry")
    if reg is not None and callable(getattr(reg, "halt_dispatch", None)):
        gen: int | None = None
        grant = holder.get("grant")
        if isinstance(grant, Mapping) and "generation" in grant:
            gen = require_int(
                grant["generation"], "holder.grant.generation", minimum=1
            )
        with contextlib.suppress(ExperimentError):
            reg.halt_dispatch(exp_id, exec_repo, generation=gen, reason=reason)
    ws = holder.get("workspace")
    if ws is not None and callable(getattr(ws, "halt_intake", None)):
        with contextlib.suppress(ExperimentError):
            ws.halt_intake(reason)


def _parse_holder(raw: Any) -> dict[str, Any]:
    """Validate holder context mapping passed to ``check_holder_boundary``."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "holder")
    validate_option_keys(
        raw, required=_HOLDER_REQ, allowed=_HOLDER_ALL, prefix="holder"
    )
    skip = frozenset({"registry", "workspace", "scope"})
    reject_secret_keys(raw, "holder", skip_keys=skip)
    reject_blind_keys(raw, "holder", skip_keys=skip)
    exec_repo = raw["executor_repo"]
    if not isinstance(exec_repo, str) or exec_repo not in _EXECUTORS:
        fail("invalid_executor", "holder.executor_repo")
    return {
        "experiment_id": require_token(
            raw["experiment_id"], "id", "holder.experiment_id"
        ),
        "executor_repo": exec_repo,
        "plan_digest": opt_token(
            raw.get("plan_digest"), "sha256", "holder.plan_digest"
        ),
        "batch_id": opt_token(raw.get("batch_id"), "id", "holder.batch_id"),
        "cell_id": opt_token(raw.get("cell_id"), "id", "holder.cell_id"),
        "grant": raw.get("grant"),
        "scope": raw.get("scope"),
        "registry": raw.get("registry"),
        "workspace": raw.get("workspace"),
        "current_pause_order_version": require_int(
            raw.get("current_pause_order_version", 0),
            "holder.current_pause_order_version",
            minimum=0,
        ),
        "last_trusted_point": opt_token(
            raw.get("last_trusted_point"), "ts", "holder.last_trusted_point"
        ),
        "active_pause_cells": tuple(
            require_id_list(
                raw.get("active_pause_cells", ()), "holder.active_pause_cells"
            )
        ),
        "active_pause_all": require_bool(
            raw.get("active_pause_all", False), "holder.active_pause_all"
        ),
    }


def _parse_optional_reason_seq(raw: Any, path: str) -> tuple[str, ...]:
    """Validate optional sequence of reason codes."""
    if raw is None:
        return ()
    if not is_sequence(raw):
        fail("invalid_type", path)
    return tuple(require_token(item, "reason", path) for item in raw)


def _parse_optional_exec_seq(raw: Any, path: str) -> tuple[str, ...]:
    """Validate optional sequence of executor repository identifiers."""
    if raw is None:
        return ()
    if not is_sequence(raw):
        fail("invalid_type", path)
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str) or item not in _EXECUTORS:
            fail("invalid_executor", path)
        out.append(item)
    return tuple(out)


def _validate_pause_order_envelope(plain: Mapping[str, Any]) -> dict[str, Any]:
    """Validate optional Task 19 directive envelope fields."""
    raw_exec = plain.get("executor_repo")
    if raw_exec is not None and (
        not isinstance(raw_exec, str) or raw_exec not in _EXECUTORS
    ):
        fail("invalid_executor", "pause_order.executor_repo")
    raw_mode = plain.get("scope_mode")
    if raw_mode is not None and (
        not isinstance(raw_mode, str) or raw_mode not in _SCOPE_MODES
    ):
        fail("invalid_value", "pause_order.scope_mode")
    raw_sum = plain.get("scope_summary")
    if raw_sum is not None and not isinstance(raw_sum, Mapping):
        fail("invalid_type", "pause_order.scope_summary")
    raw_sv = plain.get("schema_version")
    if raw_sv is not None and (
        require_int(raw_sv, "pause_order.schema_version", minimum=1) != 1
    ):
        fail("invalid_schema_version", "pause_order.schema_version")
    raw_pv = plain.get("pause_protocol_version")
    if raw_pv is not None and raw_pv != "c5-pause-v1":
        fail("invalid_protocol_version", "pause_order.pause_protocol_version")
    if plain.get("pause_decision_version") is not None:
        require_int(
            plain["pause_decision_version"],
            "pause_order.pause_decision_version",
            minimum=1,
        )
    opt_token(plain.get("dependency_ref"), "id", "pause_order.dependency_ref")
    opt_token(plain.get("scope_digest"), "sha256", "pause_order.scope_digest")
    opt_token(
        plain.get("directive_digest"), "sha256", "pause_order.directive_digest"
    )
    require_id_list(
        plain.get("affected_batches", ()), "pause_order.affected_batches"
    )
    return {
        "experiment_id": opt_token(
            plain.get("experiment_id"), "id", "pause_order.experiment_id"
        ),
        "executor_repo": raw_exec,
        "plan_digest": opt_token(
            plain.get("plan_digest"), "sha256", "pause_order.plan_digest"
        ),
    }


def _parse_pause_order(raw: Any) -> dict[str, Any] | None:
    """Validate an incoming monotonic blind pause/hold/release order."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        fail("invalid_type", "pause_order")
    reject_secret_keys(raw, "pause_order")
    reject_blind_keys(raw, "pause_order")
    plain = thaw_strict_json(raw, "pause_order")
    validate_option_keys(
        plain,
        required=_PAUSE_ORDER_REQ,
        allowed=_PAUSE_ORDER_ALL,
        prefix="pause_order",
    )
    kind = plain["directive_kind"]
    if not isinstance(kind, str) or kind not in _DIRECTIVE_KINDS:
        fail("invalid_value", "pause_order.directive_kind")
    env = _validate_pause_order_envelope(plain)
    resumable = (
        None
        if plain.get("resumable") is None
        else require_bool(plain["resumable"], "pause_order.resumable")
    )
    release_allowed = (
        None
        if plain.get("release_allowed") is None
        else require_bool(
            plain["release_allowed"], "pause_order.release_allowed"
        )
    )
    return {
        **env,
        "decision_version": require_int(
            plain["decision_version"],
            "pause_order.decision_version",
            minimum=1,
        ),
        "directive_kind": kind,
        "pause_all": require_bool(
            plain.get("pause_all", False), "pause_order.pause_all"
        ),
        "resumable": resumable,
        "release_allowed": release_allowed,
        "blocking_reasons": _parse_optional_reason_seq(
            plain.get("blocking_reasons"), "pause_order.blocking_reasons"
        ),
        "missing_executors": _parse_optional_exec_seq(
            plain.get("missing_executors"), "pause_order.missing_executors"
        ),
        "paused_cells": tuple(
            require_id_list(
                plain.get("paused_cells", ()), "pause_order.paused_cells"
            )
        ),
        "still_paused_cells": tuple(
            require_id_list(
                plain.get("still_paused_cells", ()),
                "pause_order.still_paused_cells",
            )
        ),
        "released_cells": tuple(
            require_id_list(
                plain.get("released_cells", ()), "pause_order.released_cells"
            )
        ),
    }


def _query_registry_pause_state(
    holder: Mapping[str, Any],
) -> tuple[int, bool, tuple[str, ...], str | None]:
    """Read monotonic pause-order state from the external registry if given."""
    base_state = (
        int(holder["current_pause_order_version"]),
        bool(holder["active_pause_all"]),
        tuple(holder["active_pause_cells"]),
    )
    reg = holder.get("registry")
    if reg is None or not callable(getattr(reg, "lookup_partition", None)):
        return (*base_state, None)
    try:
        rec = reg.lookup_partition(
            str(holder["experiment_id"]), str(holder["executor_repo"])
        )
    except ExperimentError as exc:
        if exc.code == "authority_unreachable":
            return (*base_state, "authority_unreachable")
        raise
    if not isinstance(rec, Mapping):
        return (*base_state, None)
    cur_ver = max(base_state[0], int(rec.get("pause_order_version", 0)))
    paused_all = base_state[1] or bool(rec.get("paused_all", False))
    cells = tuple(
        sorted(
            set(base_state[2]) | {str(c) for c in rec.get("paused_cells", ())}
        )
    )
    return cur_ver, paused_all, cells, None


def _verify_order_matches_holder(
    holder: Mapping[str, Any], order: Mapping[str, Any]
) -> None:
    """Enforce partition & plan digest binding and cell non-contradiction."""
    if (
        order["experiment_id"] is not None
        and order["experiment_id"] != holder["experiment_id"]
    ):
        fail("experiment_mismatch", "pause_order.experiment_id")
    if (
        order["executor_repo"] is not None
        and order["executor_repo"] != holder["executor_repo"]
    ):
        fail("executor_mismatch", "pause_order.executor_repo")
    if (
        order["plan_digest"] is not None
        and holder["plan_digest"] is not None
        and order["plan_digest"] != holder["plan_digest"]
    ):
        fail("plan_digest_mismatch", "pause_order.plan_digest")
    released = set(order["released_cells"])
    paused_union = set(order["still_paused_cells"]) | set(
        order["paused_cells"]
    )
    if released & paused_union:
        fail("contradictory_pause_order", "pause_order.released_cells")


def _apply_release_directive(
    order: Mapping[str, Any],
    cell_id: str | None,
    reasons: list[str],
    paused_all: bool,
) -> tuple[list[str], bool]:
    """Evaluate a monotonic ``release`` directive fail-closed."""
    denied = (
        order["release_allowed"] is False
        or order["resumable"] is False
        or bool(order["blocking_reasons"])
        or bool(order["missing_executors"])
    )
    if denied:
        reasons.extend(order["blocking_reasons"])
        if order["missing_executors"]:
            reasons.append("missing_executor_ack")
        if order["release_allowed"] is False or order["resumable"] is False:
            reasons.append("release_not_allowed")
        return sorted(set(reasons)), paused_all
    released = set(order["released_cells"])
    still_paused = set(order["still_paused_cells"]) | set(
        order["paused_cells"]
    )
    if order["pause_all"]:
        reasons.append("partition_paused_all")
        return sorted(set(reasons)), True
    if cell_id is not None and cell_id in still_paused:
        reasons.append("cell_paused")
        return sorted(set(reasons)), paused_all
    if cell_id is not None and cell_id in released:
        cleaned = [
            r
            for r in reasons
            if r not in ("cell_paused", "partition_paused_all")
        ]
        return sorted(set(cleaned)), False
    return sorted(set(reasons)), paused_all


def _apply_hold_or_pause(
    order: Mapping[str, Any],
    cell_id: str | None,
    reasons: list[str],
    paused_all: bool,
) -> tuple[list[str], bool]:
    """Evaluate ``hold`` (always blocking) or ``pause`` directive."""
    if order["directive_kind"] == "hold":
        reasons.append("pause_hold_active")
        reasons.extend(order["blocking_reasons"])
        if order["missing_executors"]:
            reasons.append("missing_executor_ack")
    elif order["blocking_reasons"] or order["missing_executors"]:
        reasons.extend(order["blocking_reasons"])
        if order["missing_executors"]:
            reasons.append("missing_executor_ack")
    if order["pause_all"]:
        paused_all = True
        reasons.append("partition_paused_all")
    elif cell_id is not None and (
        cell_id in order["paused_cells"]
        or cell_id in order["still_paused_cells"]
    ):
        reasons.append("cell_paused")
    return sorted(set(reasons)), paused_all


def _evaluate_pause_order(
    holder: Mapping[str, Any],
    order: Mapping[str, Any] | None,
) -> tuple[list[str], int, bool]:
    """Enforce monotonic pause order and cell/partition halt coverage."""
    cur_ver, paused_all, paused_cells, auth_err = _query_registry_pause_state(
        holder
    )
    reasons: list[str] = []
    if auth_err is not None:
        reasons.append(auth_err)
    cell_id = holder.get("cell_id")
    if paused_all:
        reasons.append("partition_paused_all")
    elif cell_id is not None and cell_id in paused_cells:
        reasons.append("cell_paused")

    if order is None:
        return sorted(set(reasons)), cur_ver, paused_all

    _verify_order_matches_holder(holder, order)
    inc_ver = int(order["decision_version"])
    kind = str(order["directive_kind"])
    if inc_ver < cur_ver or (kind == "release" and inc_ver <= cur_ver):
        reasons.append("stale_pause_order")
        return sorted(set(reasons)), cur_ver, paused_all

    if kind == "release":
        next_reasons, next_paused_all = _apply_release_directive(
            order, cell_id, reasons, paused_all
        )
        return next_reasons, inc_ver, next_paused_all
    next_reasons, next_paused_all = _apply_hold_or_pause(
        order, cell_id, reasons, paused_all
    )
    return next_reasons, inc_ver, next_paused_all


def _build_blind_drift_alert(ctx: _DriftAlertInput) -> dict[str, Any]:
    """Build a blind alert strictly compatible with Manuscript c5_pause."""
    primary = ctx.drifted_fields[0]
    trigger = _DRIFT_TRIGGERS.get(primary, "dependency_drift")
    reported = [str(ctx.holder["cell_id"])] if ctx.holder["cell_id"] else []
    seed = {
        "experiment_id": ctx.holder["experiment_id"],
        "drifted_fields": list(ctx.drifted_fields),
        "decision_version": ctx.decision_version,
        "now_ts": ctx.now_ts,
    }
    alert_id = f"drift-{hash_canonical_json(seed, 'drift.alert')[:16]}"
    alert: dict[str, Any] = {
        "experiment_id": str(ctx.holder["experiment_id"]),
        "alert_id": alert_id,
        "decision_version": ctx.decision_version,
        "trigger_kind": trigger,
        "reporter_executor": str(ctx.holder["executor_repo"]),
        "dependency_ref": f"dep-{primary}",
        "expected_version": str(ctx.expected[primary]),
        "observed_version": str(ctx.observed[primary]),
        "last_trusted_point": ctx.holder["last_trusted_point"] or ctx.now_ts,
        "boundary_clear": ctx.scope_verified,
        "scope_determinable": ctx.scope_verified,
        "reported_cells": reported,
        "precautionary_paused_executors": [str(ctx.holder["executor_repo"])],
    }
    if ctx.holder["plan_digest"] is not None:
        alert["plan_digest"] = str(ctx.holder["plan_digest"])
    reject_secret_keys(alert, "drift.alert")
    reject_blind_keys(alert, "drift.alert")
    _check_no_urls(alert, "drift.alert")
    return alert


def _build_drift_response(
    boundary: str,
    ctx: _DriftAlertInput,
    prior_reasons: list[str],
) -> RecoveryRow:
    """Halt partition, emit blind alert, and build drift boundary response."""
    _best_effort_halt_partition(
        ctx.holder,
        str(ctx.holder["experiment_id"]),
        str(ctx.holder["executor_repo"]),
        "version_drift_detected",
    )
    alert = _build_blind_drift_alert(ctx)
    pause_all_flag = not ctx.scope_verified
    return RecoveryRow(
        {
            "boundary": boundary,
            "may_send": False,
            "drift_detected": True,
            "drifted_fields": ctx.drifted_fields,
            "halted": True,
            "pause_all": pause_all_flag,
            "scope_mode": (
                "full_experiment" if pause_all_flag else "partition_local"
            ),
            "new_batch_required": True,
            "pause_order_version": ctx.decision_version,
            "blocking_reasons": tuple(
                sorted(set(prior_reasons) | {"version_drift_detected"})
            ),
            "c5_pause_alert": alert,
        }
    )


def check_holder_may_send(grant: Row, scope: Row) -> RecoveryRow:
    """Inspect whether ``grant`` holds live, non-revoked send authority."""
    if not isinstance(grant, Mapping):
        fail("invalid_type", "grant")
    if not isinstance(scope, Mapping):
        fail("invalid_type", "scope")
    reg = scope.get("registry")
    active_count = 0
    state: str | None = None
    exp_id = grant.get("experiment_id")
    exec_repo = grant.get("executor_repo")
    if (
        reg is not None
        and isinstance(exp_id, str)
        and isinstance(exec_repo, str)
        and callable(getattr(reg, "lookup_partition", None))
    ):
        try:
            rec = reg.lookup_partition(exp_id, exec_repo)
            if isinstance(rec, Mapping):
                state = str(rec.get("state"))
                if state == "active" and not bool(
                    rec.get("permits_revoked", False)
                ):
                    active_count = 1
        except ExperimentError:
            active_count = 0
    try:
        live = verify_holder_snapshot(grant, scope)
    except ExperimentError as exc:
        return RecoveryRow(
            {
                "may_send": False,
                "active_holders": active_count,
                "reason": exc.code,
                "state": state,
            }
        )
    return RecoveryRow(
        {
            "may_send": True,
            "active_holders": max(active_count, 1),
            "reason": None,
            "state": str(live["state"]),
        }
    )


def _append_live_authority_blocks(
    parsed_holder: Mapping[str, Any], ts: str, reasons: list[str]
) -> None:
    """Append authority-inactive reason when holder grant/scope cannot send."""
    if (
        parsed_holder["grant"] is not None
        and parsed_holder["scope"] is not None
    ):
        scope_map = {**dict(parsed_holder["scope"]), "now_ts": ts}
        auth_check = check_holder_may_send(
            parsed_holder["grant"], freeze_row(scope_map)
        )
        if not auth_check.may_send:
            reasons.append(str(auth_check.reason or "authority_inactive"))


def check_holder_boundary(
    boundary: str,
    holder: Row,
    **options: Unpack[HolderBoundaryOptions],
) -> RecoveryRow:
    """Enforce version lock, monotonic pause order, and live authority."""
    if not isinstance(boundary, str) or boundary not in HOLDER_BOUNDARIES:
        fail("invalid_boundary", "guard.boundary")
    verified_flag = require_bool(
        options.get("scope_verified", True), "guard.scope_verified"
    )
    ts = (
        utc_now_ms()
        if options.get("now_ts") is None
        else require_token(options.get("now_ts"), "ts", "guard.now_ts")
    )
    parsed_holder = _parse_holder(holder)
    exp_v = parse_version_lock(
        options["expected_versions"], "expected_versions"
    )
    obs_v = parse_version_lock(
        options["observed_versions"], "observed_versions"
    )
    drifted = tuple(
        field for field in VERSION_LOCK_FIELDS if exp_v[field] != obs_v[field]
    )
    reasons, effective_ver, paused_all = _evaluate_pause_order(
        parsed_holder, _parse_pause_order(options.get("pause_order"))
    )
    _append_live_authority_blocks(parsed_holder, ts, reasons)
    if drifted:
        return _build_drift_response(
            boundary,
            _DriftAlertInput(
                holder=parsed_holder,
                drifted_fields=drifted,
                expected=exp_v,
                observed=obs_v,
                scope_verified=verified_flag,
                decision_version=max(effective_ver, 0) + 1,
                now_ts=ts,
            ),
            reasons,
        )
    may_send = not reasons
    return RecoveryRow(
        {
            "boundary": boundary,
            "may_send": may_send,
            "drift_detected": False,
            "drifted_fields": (),
            "halted": not may_send,
            "pause_all": paused_all,
            "scope_mode": "full_experiment" if paused_all else "none",
            "new_batch_required": False,
            "pause_order_version": effective_ver,
            "blocking_reasons": tuple(sorted(set(reasons))),
            "c5_pause_alert": None,
        }
    )


def validate_new_version_batch(old_batch: Row, new_batch: Row) -> RecoveryRow:
    """Require a distinct batch_id whenever any version lock field changes."""
    if not isinstance(old_batch, Mapping):
        fail("invalid_type", "old_batch")
    if not isinstance(new_batch, Mapping):
        fail("invalid_type", "new_batch")
    validate_option_keys(
        old_batch,
        required=_BATCH_META_REQ,
        allowed=_BATCH_META_REQ,
        prefix="old_batch",
    )
    validate_option_keys(
        new_batch,
        required=_BATCH_META_REQ,
        allowed=_BATCH_META_REQ,
        prefix="new_batch",
    )
    old_id = require_token(old_batch["batch_id"], "id", "old_batch.batch_id")
    new_id = require_token(new_batch["batch_id"], "id", "new_batch.batch_id")
    old_v = parse_version_lock(
        old_batch["version_lock"], "old_batch.version_lock"
    )
    new_v = parse_version_lock(
        new_batch["version_lock"], "new_batch.version_lock"
    )
    changed = tuple(
        field for field in VERSION_LOCK_FIELDS if old_v[field] != new_v[field]
    )
    if changed and new_id == old_id:
        fail("new_batch_required_for_version_change", "batch.batch_id")
    return RecoveryRow(
        {
            "allowed": True,
            "version_changed": bool(changed),
            "changed_fields": changed,
            "old_batch_id": old_id,
            "new_batch_id": new_id,
        }
    )
