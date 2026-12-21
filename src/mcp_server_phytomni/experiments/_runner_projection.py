# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal projection scheduling, cutoff gate, and live-auth checks.

Keeps ``runner.py`` concise while sharing one scheduling pipeline across
synthetic doubles and independently authorized observed executions, with
observation-window cutoff gating and full assigned-cell accounting.
"""

from __future__ import annotations

import threading
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, TypedDict

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Row,
    Rows,
    RunConfigContractError,
    freeze_row,
    thaw_row,
)
from mcp_server_phytomni.contracts.run_digests import (
    effective_config_digest,
    run_receipt_digest,
)

from ._recovery_types import (
    RecoveryRow,
    reject_blind_keys,
    reject_secret_keys,
)
from .materials import utc_now_ms
from .recording import (
    PROJECTION_PROTOCOL_VERSION,
    RunContext,
    derive_scoped_id,
    encode_canonical_json,
    fail,
    is_sequence,
    opt_token,
    require_int,
    require_token,
    thaw_strict_json,
    validate_option_keys,
    word_set,
)

__all__ = [
    "CutoffGate",
    "ExecuteProjectionOptions",
    "ProjectionHooks",
    "execute_projection_impl",
    "make_not_run_scenario_row",
    "recompute_snapshot_run_digests",
    "verify_live_authorization",
]

_TRUST_LOCK_KEYS: Final[frozenset[str]] = word_set(
    "schema_version experiment_id executor_repo batch_id observation_id "
    "authority_generation holder_ref def_sha plan_sha producer_sha "
    "reader_sha contract_version projection_protocol_version plan_digest "
    "projection_digest allowed_scope valid_from_ts valid_until_ts revoked"
)
_AUTH_MATCH_FIELDS: Final[tuple[str, ...]] = (
    "experiment_id",
    "executor_repo",
    "batch_id",
    "projection_protocol_version",
    "plan_digest",
    "projection_digest",
)
_COMMIT_SHA_FIELDS: Final[tuple[str, ...]] = (
    "def_sha",
    "plan_sha",
    "producer_sha",
    "reader_sha",
)
_CROSS_SCOPES: Final[frozenset[str]] = word_set(
    "cross_arm cross_replicate external_run"
)
_EXEC_OPT_KEYS: Final[frozenset[str]] = word_set(
    "intervention_catalog holder_guard cutoff_gate authorization now_ts"
)
_OBS_EXTRA_KEYS: Final[frozenset[str]] = word_set(
    "internal_rerank external_rerank retrieval_mode retrieval_scope_digest "
    "bound_model deployment_verified_version deployment_evidence_digest "
    "missing_evidence_reasons non_attributable_reasons policy_deviation_codes "
    "cache_identity dedup_identity evidence_digest evidence_access_digest "
    "service_version data_snapshot_version retrieval_policy "
    "internal_rerank_policy external_rerank_policy cache_hit_scope "
    "dedup_hit_scope rerank_degraded_reason"
)
_RERANK_DEGRADED_RAW: Final[frozenset[str]] = word_set(
    "degraded_off unmet_unavailable"
)
_UNVERIFIED_REASON: Final[str] = "deployment_manifest_unavailable"


class ExecuteProjectionOptions(TypedDict, total=False):
    """Optional scheduling controls for ``execute_projection``."""

    intervention_catalog: Rows | None
    holder_guard: Row | None
    cutoff_gate: CutoffGate | None
    authorization: Row | None
    now_ts: str | None


@dataclass(frozen=True, slots=True)
class ProjectionHooks:
    """Runner callbacks supplied to ``execute_projection_impl``."""

    run_cell: Callable[..., Awaitable[Row]]
    enforce_boundary: Callable[..., None]


@dataclass(frozen=True, slots=True)
class _GateIdentity:
    """Immutable experiment, batch, and observation identifiers."""

    experiment_id: str
    batch_id: str
    observation_id: str


@dataclass(slots=True)
class _GateState:
    """Lock-protected cutoff state and in-flight dispatch registry."""

    sealed: bool = False
    cutoff_ts: str | None = None
    in_flight: dict[str, Row] = field(default_factory=dict)
    cancelled: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _ExtraEventSpec:
    """Parameters for appending one observed attempt/stage event."""

    event_type: str
    subject_kind: str
    subject_id: str
    reason_code: str | None = None
    cache_scope: str | None = None
    dispatch_id: str | None = None


class CutoffGate:
    """Thread-safe observation-window cutoff gate without in-flight cancel."""

    def __init__(
        self,
        *,
        experiment_id: str,
        batch_id: str,
        observation_id: str,
    ) -> None:
        self._lock = threading.RLock()
        self._id = _GateIdentity(
            experiment_id=require_token(
                experiment_id, "id", "cutoff.experiment_id"
            ),
            batch_id=require_token(batch_id, "id", "cutoff.batch_id"),
            observation_id=require_token(
                observation_id, "id", "cutoff.observation_id"
            ),
        )
        self._state = _GateState()

    @property
    def experiment_id(self) -> str:
        """Return the experiment ID bound to this cutoff window."""
        return self._id.experiment_id

    @property
    def batch_id(self) -> str:
        """Return the batch ID bound to this cutoff window."""
        return self._id.batch_id

    @property
    def observation_id(self) -> str:
        """Return the observation window ID bound to this gate."""
        return self._id.observation_id

    @property
    def is_sealed(self) -> bool:
        """Return True once cutoff sealing has closed new dispatches."""
        with self._lock:
            return self._state.sealed

    @property
    def cutoff_ts(self) -> str | None:
        """Return the sealed cutoff timestamp, or None while open."""
        with self._lock:
            return self._state.cutoff_ts

    @property
    def in_flight_dispatch_ids(self) -> tuple[str, ...]:
        """Return sorted dispatch IDs recorded in flight at cutoff."""
        with self._lock:
            return tuple(sorted(self._state.in_flight))

    @property
    def cancelled_dispatches(self) -> tuple[str, ...]:
        """Return cancelled dispatches (always empty: cutoff never cancels)."""
        with self._lock:
            return self._state.cancelled

    def check_dispatch_allowed(self) -> None:
        """Fail closed when this observation window is already sealed."""
        with self._lock:
            if self._state.sealed:
                fail("cutoff_dispatch_blocked", "cutoff.window")

    def register_in_flight(self, dispatch: Row) -> None:
        """Register one in-flight dispatch before cutoff seals."""
        if not isinstance(dispatch, Mapping):
            fail("invalid_type", "cutoff.dispatch")
        did = require_token(
            dispatch.get("dispatch_id"), "id", "cutoff.dispatch_id"
        )
        cid = require_token(dispatch.get("cell_id"), "id", "cutoff.cell_id")
        rid = require_token(dispatch.get("run_id"), "id", "cutoff.run_id")
        with self._lock:
            if self._state.sealed:
                fail("cutoff_dispatch_blocked", "cutoff.window")
            self._state.in_flight[did] = freeze_row(
                {"cell_id": cid, "dispatch_id": did, "run_id": rid}
            )

    def mark_completed(self, dispatch_id: str) -> None:
        """Remove a settled dispatch ID from the in-flight registry."""
        did = require_token(dispatch_id, "id", "cutoff.dispatch_id")
        with self._lock:
            self._state.in_flight.pop(did, None)

    def seal(self, cutoff_ts: str) -> Row:
        """Lock cutoff without sending cancel instructions to in-flight."""
        ts = require_token(cutoff_ts, "ts", "cutoff.cutoff_ts")
        with self._lock:
            if self._state.sealed and self._state.cutoff_ts != ts:
                fail("cutoff_already_sealed", "cutoff.cutoff_ts")
            self._state.sealed = True
            self._state.cutoff_ts = ts
            return RecoveryRow(
                {
                    "experiment_id": self._id.experiment_id,
                    "batch_id": self._id.batch_id,
                    "observation_id": self._id.observation_id,
                    "cutoff_ts": ts,
                    "is_sealed": True,
                    "cancel_sent": False,
                    "cancelled_dispatches": self._state.cancelled,
                    "in_flight_dispatch_ids": tuple(
                        sorted(self._state.in_flight)
                    ),
                }
            )


def _validate_auth_header_and_shas(clean: Mapping[str, Any]) -> None:
    sv = clean["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", "authorization.schema_version")
    if clean["projection_protocol_version"] != PROJECTION_PROTOCOL_VERSION:
        fail(
            "invalid_protocol_version",
            "authorization.projection_protocol_version",
        )
    if clean["executor_repo"] != "bot":
        fail("invalid_executor", "authorization.executor_repo")
    cv = require_int(
        clean["contract_version"],
        "authorization.contract_version",
        minimum=1,
    )
    if cv != SCHEMA_VERSION:
        fail("invalid_contract_version", "authorization.contract_version")
    for id_key in (
        "experiment_id",
        "batch_id",
        "observation_id",
        "holder_ref",
    ):
        require_token(clean[id_key], "id", f"authorization.{id_key}")
    for dig_key in ("plan_digest", "projection_digest"):
        require_token(clean[dig_key], "sha256", f"authorization.{dig_key}")
    for sha_key in _COMMIT_SHA_FIELDS:
        require_token(clean[sha_key], "commit", f"authorization.{sha_key}")


def verify_live_authorization(
    plan: Row,
    authorization: Row | None,
    *,
    now_ts: str | None = None,
) -> None:
    """Require a closed, valid controlled_real grant for observed runs."""
    if authorization is None or not isinstance(authorization, Mapping):
        fail("live_authorization_required", "execution.authorization")
    clean = thaw_strict_json(authorization, "authorization")
    reject_secret_keys(clean, "authorization")
    reject_blind_keys(clean, "authorization")
    validate_option_keys(
        clean,
        required=_TRUST_LOCK_KEYS,
        allowed=_TRUST_LOCK_KEYS,
        prefix="authorization",
    )
    _validate_auth_header_and_shas(clean)
    if clean["allowed_scope"] != "controlled_real":
        fail("live_authorization_required", "authorization.allowed_scope")
    revoked = clean["revoked"]
    if not isinstance(revoked, bool):
        fail("invalid_type", "authorization.revoked")
    if revoked:
        fail("revoked_trust_lock", "authorization.revoked")
    require_int(
        clean["authority_generation"],
        "authorization.authority_generation",
        minimum=1,
    )
    for field_name in _AUTH_MATCH_FIELDS:
        if clean[field_name] != plan[field_name]:
            fail("trust_projection_mismatch", f"authorization.{field_name}")
    vf = require_token(
        clean["valid_from_ts"], "ts", "authorization.valid_from_ts"
    )
    vu = require_token(
        clean["valid_until_ts"], "ts", "authorization.valid_until_ts"
    )
    if vf >= vu:
        fail("invalid_validity_window", "authorization.valid_until_ts")
    effective_now = (
        require_token(now_ts, "ts", "now_ts")
        if now_ts is not None
        else utc_now_ms()
    )
    if effective_now < vf:
        fail("trust_lock_not_yet_valid", "authorization.valid_from_ts")
    if effective_now > vu:
        fail("trust_lock_expired", "authorization.valid_until_ts")


def _find_by_key(items: Sequence[Row], key: str, value: str) -> Row:
    for row in items:
        if row.get(key) == value:
            return row
    fail("foreign_cell", f"projection.{key}")


def make_not_run_scenario_row(
    plan: Row,
    cell: Row,
    *,
    reason: str = "cutoff_reached",
) -> Row:
    """Build a schema-valid ``not_run`` scenario row for an unstarted cell."""
    cid = require_token(cell.get("cell_id"), "id", "cell.cell_id")
    sc = _find_by_key(
        plan["scenarios"], "scenario_id", str(cell["scenario_id"])
    )
    arm = _find_by_key(plan["arms"], "arm_id", str(cell["arm_id"]))
    reason_tok = require_token(
        reason, "reason", "scenario.stop_or_unrun_reason"
    )
    return freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": str(plan["experiment_id"]),
            "cell_id": cid,
            "scenario_id": str(sc["scenario_id"]),
            "question_id": str(sc["question_id"]),
            "replicate_id": str(cell["replicate_id"]),
            "arm_id": str(arm["arm_id"]),
            "input_source_stratum": str(sc["input_source_stratum"]),
            "execution_mode": str(arm["execution_mode"]),
            "entry_mode": str(arm["entry_mode"]),
            "initial_goal_id": str(sc["initial_goal_id"]),
            "initial_goal_digest": str(sc["initial_goal_digest"]),
            "script_digest": sc["script_digest"],
            "budget_policy": thaw_strict_json(
                sc["budget_policy"], "budget_policy"
            ),
            "progress_state": "not_run",
            "terminal_status": None,
            "stop_or_unrun_reason": reason_tok,
            "usage": {
                **dict.fromkeys(
                    (
                        "tool_attempts_charged",
                        "tool_attempts_pending",
                        "model_calls",
                    ),
                    0,
                ),
                **dict.fromkeys(
                    (
                        "prompt_tokens",
                        "completion_tokens",
                        "cost_usd",
                        "duration_ms",
                    ),
                    None,
                ),
                "has_unknown_usage": False,
            },
            "budget_violation": False,
            "shared_evidence_refs": [],
        }
    )


def _record_not_run_cell(
    plan: Row, cell: Row, context: RunContext, *, reason: str
) -> None:
    cid = str(cell["cell_id"])
    sid = derive_scoped_id("stream", cid)
    sc_row = make_not_run_scenario_row(plan, cell, reason=reason)
    context.recorder.append_all(
        (("scenarios", sc_row),),
        streams=((cid, context.producer_id, sid),),
    )
    if context.witness is not None:
        context.witness.register_stream(
            freeze_row(
                {
                    "cell_id": cid,
                    "producer_id": context.producer_id,
                    "stream_id": sid,
                    "last_seq": 0,
                }
            )
        )


def _merge_unique_reasons(existing: Sequence[str], added: Any) -> list[str]:
    if not is_sequence(added):
        fail("invalid_type", "reasons")
    out = list(existing)
    for item in added:
        tok = require_token(item, "reason", "reasons")
        if tok not in out:
            out.append(tok)
    return out


def _apply_stage_extras(
    stage: dict[str, Any], extras: Mapping[str, Any]
) -> None:
    for key in (
        "cache_identity",
        "dedup_identity",
        "retrieval_policy",
        "internal_rerank_policy",
        "external_rerank_policy",
    ):
        if key in extras:
            stage[key] = extras[key]
    for sha_key in ("evidence_digest", "evidence_access_digest"):
        if sha_key in extras:
            stage[sha_key] = opt_token(
                extras[sha_key], "sha256", f"executor.{sha_key}"
            )


def _apply_attempt_extras(
    attempt: dict[str, Any], extras: Mapping[str, Any]
) -> None:
    for key in (
        "internal_rerank",
        "external_rerank",
        "retrieval_mode",
        "retrieval_scope_digest",
        "bound_model",
        "deployment_verified_version",
        "deployment_evidence_digest",
        "service_version",
        "data_snapshot_version",
    ):
        if key in extras:
            attempt[key] = thaw_row(extras[key])
    if "policy_deviation_codes" in extras:
        attempt["policy_deviation_codes"] = _merge_unique_reasons(
            attempt["policy_deviation_codes"],
            extras["policy_deviation_codes"],
        )
    if "missing_evidence_reasons" in extras:
        attempt["missing_evidence_reasons"] = _merge_unique_reasons(
            attempt["missing_evidence_reasons"],
            extras["missing_evidence_reasons"],
        )


def _models_mismatched(req: Any, bound: Any, rep: Any) -> bool:
    if req is None:
        return False
    bound_diff = bound is not None and bound != req
    rep_diff = rep is not None and bound is not None and rep != bound
    return bound_diff or rep_diff


def _derive_rerank_reasons(
    stage: Mapping[str, Any], attempt: Mapping[str, Any]
) -> list[str]:
    reasons: list[str] = []
    internal = attempt["internal_rerank"]
    if internal["applicable"]:
        if internal["effective"] == "unknown":
            reasons.append("unknown_internal_rerank_state")
        elif stage["internal_rerank_policy"] in ("on", "off"):
            expected = (
                "enabled"
                if stage["internal_rerank_policy"] == "on"
                else "disabled"
            )
            if internal["effective"] != expected:
                reasons.append("internal_rerank_mismatch")
    external = attempt["external_rerank"]
    if external["applicable"]:
        pol = external["policy"]
        raw = external["raw_status"]
        eff = external["effective"]
        if pol == "on" and eff != "enabled":
            reasons.append("external_rerank_unmet")
        elif pol == "off" and eff != "disabled":
            reasons.append("external_rerank_mismatch")
        elif pol == "auto" and raw in _RERANK_DEGRADED_RAW:
            reasons.append("external_rerank_degraded")
    return reasons


def _derive_attribution_reasons(
    stage: Mapping[str, Any],
    attempt: Mapping[str, Any],
    scenario: Mapping[str, Any],
    extras: Mapping[str, Any],
) -> tuple[list[str], list[str]]:
    missing: list[str] = list(attempt["missing_evidence_reasons"])
    raw_non_attr = extras.get("non_attributable_reasons", ())
    if not is_sequence(raw_non_attr):
        fail("invalid_type", "executor.non_attributable_reasons")
    non_attr: list[str] = _merge_unique_reasons((), raw_non_attr)
    if extras.get("cache_hit_scope") in _CROSS_SCOPES:
        non_attr = _merge_unique_reasons(
            non_attr, ("cross_group_cache_reuse",)
        )
    if extras.get("dedup_hit_scope") in _CROSS_SCOPES:
        non_attr = _merge_unique_reasons(
            non_attr, ("cross_group_dedup_reuse",)
        )
    if attempt["outcome"] != "succeeded":
        non_attr = _merge_unique_reasons(non_attr, ("execution_failed",))
    if scenario.get("budget_violation"):
        non_attr = _merge_unique_reasons(non_attr, ("budget_exceeded",))
    if attempt["deployment_verified_version"] is None:
        if not missing:
            missing = _merge_unique_reasons(missing, (_UNVERIFIED_REASON,))
        non_attr = _merge_unique_reasons(non_attr, (missing[0],))
    rep = attempt["reported_model"]
    if rep == "unknown":
        non_attr = _merge_unique_reasons(non_attr, ("unknown_upstream_model",))
    elif _models_mismatched(
        attempt["requested_model"], attempt["bound_model"], rep
    ):
        non_attr = _merge_unique_reasons(
            non_attr, ("effective_model_mismatch",)
        )
    non_attr = _merge_unique_reasons(
        non_attr, _derive_rerank_reasons(stage, attempt)
    )
    return missing, non_attr


def _build_extra_event(
    exp_id: str,
    base_ev: Mapping[str, Any],
    attempt: Mapping[str, Any],
    seq: int,
    spec: _ExtraEventSpec,
) -> dict[str, Any]:
    cid = str(base_ev["cell_id"])
    return {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": exp_id,
        "cell_id": cid,
        "subject_kind": spec.subject_kind,
        "subject_id": spec.subject_id,
        "run_id": str(attempt["run_id"]),
        "role_key": str(attempt["role_key"]),
        "producer_id": str(base_ev["producer_id"]),
        "stream_id": str(base_ev["stream_id"]),
        "seq": seq,
        "event_id": derive_scoped_id("evt", cid, f"-{seq}"),
        "event_ts": str(attempt["started_ts"]),
        "recorded_ts": attempt["finished_ts"],
        "causal_refs": [str(base_ev["event_id"])],
        "event_type": spec.event_type,
        "reason_code": spec.reason_code,
        "dispatch_id": spec.dispatch_id,
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": spec.cache_scope,
        "count_delta": None,
        "evidence_ref": None,
    }


def _append_extra_events(
    plain: dict[str, Any],
    cid: str,
    stage: Mapping[str, Any],
    attempt: Mapping[str, Any],
    extras: Mapping[str, Any],
) -> None:
    cell_evs = [ev for ev in plain["events"] if ev["cell_id"] == cid]
    if not cell_evs:
        return
    base_ev = cell_evs[-1]
    specs: list[_ExtraEventSpec] = []
    ext_rr = attempt["external_rerank"]
    if ext_rr["applicable"] and ext_rr["raw_status"] in _RERANK_DEGRADED_RAW:
        specs.append(
            _ExtraEventSpec(
                event_type="rerank_degraded",
                subject_kind="attempt",
                subject_id=str(attempt["dispatch_id"]),
                reason_code=(
                    ext_rr["degraded_reason"] or "external_rerank_degraded"
                ),
                dispatch_id=str(attempt["dispatch_id"]),
            )
        )
    if extras.get("cache_hit_scope"):
        specs.append(
            _ExtraEventSpec(
                event_type="cache_hit",
                subject_kind="stage",
                subject_id=str(stage["stage_id"]),
                cache_scope=str(extras["cache_hit_scope"]),
            )
        )
    if extras.get("dedup_hit_scope"):
        specs.append(
            _ExtraEventSpec(
                event_type="dedup_hit",
                subject_kind="stage",
                subject_id=str(stage["stage_id"]),
                cache_scope=str(extras["dedup_hit_scope"]),
            )
        )
    next_seq = int(base_ev["seq"])
    exp_id = str(plain["experiment_id"])
    for spec in specs:
        next_seq += 1
        plain["events"].append(
            _build_extra_event(exp_id, base_ev, attempt, next_seq, spec)
        )
    for wm in plain["stream_watermarks"]:
        if wm["cell_id"] == cid and wm["stream_id"] == base_ev["stream_id"]:
            wm["last_seq"] = max(int(wm["last_seq"]), next_seq)


def recompute_snapshot_run_digests(plain: dict[str, Any]) -> None:
    """Recompute effective_config_digest and run_receipt_digest for runs."""
    for run in plain["runs"]:
        cid, rid = str(run["cell_id"]), str(run["run_id"])
        children = tuple(
            row
            for table in ("stages", "work_units", "attempts", "events")
            for row in plain[table]
            if row["cell_id"] == cid and row["run_id"] == rid
        )
        try:
            run["effective_config_digest"] = effective_config_digest(
                run, children
            )
            run["run_receipt_digest"] = run_receipt_digest(run, children)
        except RunConfigContractError as exc:
            fail(exc.code, exc.path)


def _apply_cross_cell_isolation(plain: dict[str, Any]) -> None:
    sc_by_cid = {str(s["cell_id"]): s for s in plain["scenarios"]}
    run_by_cid = {str(r["cell_id"]): r for r in plain["runs"]}
    stage_by_cid = {str(st["cell_id"]): st for st in plain["stages"]}

    by_question: dict[str, list[str]] = {}
    for cid, sc in sc_by_cid.items():
        if cid not in run_by_cid or cid not in stage_by_cid:
            continue
        if stage_by_cid[cid].get("dedup_identity") == "production-default":
            run = run_by_cid[cid]
            run["non_attributable_reasons"] = _merge_unique_reasons(
                run["non_attributable_reasons"],
                ("non_isolated_dedup_identity",),
            )
        by_question.setdefault(str(sc["question_id"]), []).append(cid)

    for cids in by_question.values():
        cache_groups: dict[str, set[tuple[str, str, str, str]]] = {}
        dedup_groups: dict[str, set[tuple[str, str, str, str]]] = {}
        for cid in cids:
            run = run_by_cid[cid]
            st = stage_by_cid[cid]
            gkey = (
                cid,
                str(sc_by_cid[cid]["arm_id"]),
                str(sc_by_cid[cid].get("replicate_id", "")),
                str(run["effective_config_digest"]),
            )
            cache_id = st.get("cache_identity")
            if isinstance(cache_id, str) and cache_id != "bypassed":
                cache_groups.setdefault(cache_id, set()).add(gkey)
            dedup_id = st.get("dedup_identity")
            if isinstance(dedup_id, str):
                dedup_groups.setdefault(dedup_id, set()).add(gkey)
        for cid in cids:
            run = run_by_cid[cid]
            st = stage_by_cid[cid]
            if len(cache_groups.get(str(st.get("cache_identity")), set())) > 1:
                run["non_attributable_reasons"] = _merge_unique_reasons(
                    run["non_attributable_reasons"],
                    ("cross_group_cache_reuse",),
                )
            if len(dedup_groups.get(str(st.get("dedup_identity")), set())) > 1:
                run["non_attributable_reasons"] = _merge_unique_reasons(
                    run["non_attributable_reasons"],
                    ("cross_group_dedup_reuse",),
                )


def _enrich_snapshot_with_extras(
    snapshot: Row,
    captured: Mapping[str, Mapping[str, Any]],
) -> Row:
    if not captured:
        return snapshot
    plain = thaw_row(snapshot)
    sc_by_cid = {str(s["cell_id"]): s for s in plain["scenarios"]}
    st_by_cid = {str(st["cell_id"]): st for st in plain["stages"]}
    att_by_cid = {str(a["cell_id"]): a for a in plain["attempts"]}
    run_by_cid = {str(r["cell_id"]): r for r in plain["runs"]}

    for cid, extras in captured.items():
        if cid not in run_by_cid:
            continue
        stage = st_by_cid[cid]
        attempt = att_by_cid[cid]
        run = run_by_cid[cid]
        _apply_stage_extras(stage, extras)
        _apply_attempt_extras(attempt, extras)
        missing, non_attr = _derive_attribution_reasons(
            stage, attempt, sc_by_cid[cid], extras
        )
        run["missing_evidence_reasons"] = _merge_unique_reasons(
            run["missing_evidence_reasons"], missing
        )
        run["non_attributable_reasons"] = _merge_unique_reasons(
            run["non_attributable_reasons"], non_attr
        )
        _append_extra_events(plain, cid, stage, attempt, extras)

    recompute_snapshot_run_digests(plain)
    _apply_cross_cell_isolation(plain)
    recompute_snapshot_run_digests(plain)
    return freeze_row(plain)


def _verify_matching_projection(plan: Row, context: RunContext) -> Row:
    if not isinstance(plan, Mapping):
        fail("invalid_type", "projection")
    if encode_canonical_json(
        thaw_strict_json(plan, "projection"), "projection"
    ) != encode_canonical_json(
        thaw_strict_json(context.projection, "projection"), "projection"
    ):
        fail("trust_projection_mismatch", "projection")
    return context.projection


def _check_cutoff_gate_binding(gate: CutoffGate | None, trusted: Row) -> None:
    if gate is None:
        return
    if not isinstance(gate, CutoffGate):
        fail("invalid_type", "cutoff_gate")
    if gate.experiment_id != str(trusted["experiment_id"]):
        fail("parent_mismatch", "cutoff_gate.experiment_id")
    if gate.batch_id != str(trusted["batch_id"]):
        fail("parent_mismatch", "cutoff_gate.batch_id")


def _build_capturing_context(
    context: RunContext,
    captured: dict[str, dict[str, Any]],
) -> RunContext:
    orig_exec = context.executor

    async def _wrapped(cell_input: Row, ctx: RunContext) -> Row:
        raw = await orig_exec(cell_input, ctx)
        if isinstance(raw, Mapping):
            extras = {k: raw[k] for k in _OBS_EXTRA_KEYS if k in raw}
            if extras:
                captured[str(cell_input["cell_id"])] = extras
        return raw

    return RunContext(
        projection=context.projection,
        executor=_wrapped,
        recorder=context.recorder,
        clock=context.clock,
        allowed_profiles=context.allowed_profiles,
        observation_mode=context.observation_mode,
        producer_id=context.producer_id,
        witness=context.witness,
        prompt_resolver=context.prompt_resolver,
    )


async def execute_projection_impl(
    plan: Row,
    context: RunContext,
    *,
    hooks: ProjectionHooks,
    options: Mapping[str, Any],
) -> Row:
    """Schedule all assigned cells through one shared synthetic/live path."""
    validate_option_keys(
        options,
        required=frozenset(),
        allowed=_EXEC_OPT_KEYS,
        prefix="options",
    )
    trusted = _verify_matching_projection(plan, context)
    gate: CutoffGate | None = options.get("cutoff_gate")
    _check_cutoff_gate_binding(gate, trusted)
    if context.observation_mode == "observed":
        verify_live_authorization(
            trusted,
            options.get("authorization"),
            now_ts=options.get("now_ts"),
        )
    holder_guard = options.get("holder_guard")
    hooks.enforce_boundary(
        "startup",
        holder_guard,
        expected_exp_id=str(trusted["experiment_id"]),
    )
    captured: dict[str, dict[str, Any]] = {}
    exec_context = _build_capturing_context(context, captured)
    for cell in trusted["assigned_cells"]:
        if gate is not None and gate.is_sealed:
            _record_not_run_cell(
                trusted, cell, exec_context, reason="cutoff_reached"
            )
            continue
        await hooks.run_cell(
            cell,
            exec_context,
            intervention_catalog=options.get("intervention_catalog"),
            holder_guard=holder_guard,
        )
    snap = context.recorder.snapshot(
        experiment_id=str(trusted["experiment_id"]),
        batch_id=str(trusted["batch_id"]),
        plan_digest=str(trusted["plan_digest"]),
        projection_digest=str(trusted["projection_digest"]),
        assigned_cell_ids=[
            str(cell["cell_id"]) for cell in trusted["assigned_cells"]
        ],
    )
    enriched = _enrich_snapshot_with_extras(snap, captured)
    if captured and context.witness is not None:
        for wm in enriched["stream_watermarks"]:
            if str(wm["cell_id"]) in captured:
                context.witness.register_stream(freeze_row(wm))
    return enriched
