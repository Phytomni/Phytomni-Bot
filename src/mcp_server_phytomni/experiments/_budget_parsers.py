# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Closed-schema parsers and immutable projections for C5 budget records."""

from __future__ import annotations

import json
import math
import secrets
import sqlite3
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

from mcp_server_phytomni.contracts.bot_run_config import Row, freeze_row

from ._workspace_ops import canonical_text_and_sha, req_id
from .materials import utc_now_ms
from .recording import (
    fail,
    opt_token,
    require_bool,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)

__all__ = [
    "ACTIVE_PENDING_STATES",
    "CALL_CATEGORIES",
    "NON_TOOL_CATEGORIES",
    "PERMIT_STATES",
    "BudgetCounts",
    "ParsedAttempt",
    "ParsedOverrun",
    "ParsedPermitRef",
    "ParsedPolicy",
    "ParsedReceipt",
    "ParsedUsage",
    "attempt_binding_sha",
    "effective_deadline",
    "mint_dispatch_id",
    "mint_permit_id",
    "parse_attempt",
    "parse_overrun",
    "parse_permit_ref",
    "parse_policy",
    "parse_receipt",
    "parse_usage",
    "permit_row_to_frozen",
    "usage_row_to_frozen",
]

PERMIT_STATES: Final[frozenset[str]] = word_set(
    "reserved consumed settled_consumed settled_released pending_unknown "
    "revoked expired"
)
ACTIVE_PENDING_STATES: Final[tuple[str, ...]] = (
    "reserved",
    "consumed",
    "pending_unknown",
)
CALL_CATEGORIES: Final[frozenset[str]] = word_set(
    "model retrieval external_rerank nl2sql database tool relay_gateway"
)
NON_TOOL_CATEGORIES: Final[frozenset[str]] = word_set("model relay_gateway")
_SENT_VALS: Final[frozenset[str]] = word_set("confirmed_sent")
_UNSENT_VALS: Final[frozenset[str]] = word_set(
    "confirmed_not_sent proved_unsent"
)
_UNKNOWN_VALS: Final[frozenset[str]] = word_set("unknown send_unknown")

_POLICY_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id cell_id turn_tool_cap scenario_tool_cap max_turns"
)
_POLICY_ALLOWED: Final[frozenset[str]] = _POLICY_REQUIRED | word_set(
    "deadline_ts"
)
_ATTEMPT_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id cell_id turn_id turn_seq call_id attempt_no call_category "
    "request_digest"
)
_ATTEMPT_ALLOWED: Final[frozenset[str]] = _ATTEMPT_REQUIRED | word_set(
    "parent_call_id counts_against_tool_budget deadline_ts now_ts "
    "requested_sends goal_achieved budget_policy grant scope"
)
_PERMIT_REF_REQUIRED: Final[frozenset[str]] = word_set("dispatch_id permit_id")
_PERMIT_REF_ALLOWED: Final[frozenset[str]] = _PERMIT_REF_REQUIRED | word_set(
    "experiment_id cell_id turn_id turn_seq call_id attempt_no parent_call_id "
    "call_category counts_against_tool_budget generation halt_version "
    "holder_ref process_identity state deadline_ts request_digest reserved_ts "
    "consumed_ts settled_ts settlement_reason overrun_violation now_ts "
    "grant scope"
)
_RECEIPT_REQUIRED: Final[frozenset[str]] = word_set(
    "experiment_id dispatch_id dispatch_confirmation"
)
_RECEIPT_ALLOWED: Final[frozenset[str]] = _RECEIPT_REQUIRED | word_set(
    "now_ts reason usage grant scope"
)
_OVERRUN_ALLOWED: Final[frozenset[str]] = _ATTEMPT_REQUIRED | word_set(
    "dispatch_id parent_call_id counts_against_tool_budget now_ts reason "
    "usage grant scope"
)
_USAGE_ALLOWED: Final[frozenset[str]] = word_set(
    "model prompt_tokens completion_tokens total_tokens elapsed_ms cost_usd"
)
_USAGE_NUMERIC_FIELDS: Final[tuple[str, ...]] = (
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "elapsed_ms",
    "cost_usd",
)


class ParsedPolicy(NamedTuple):
    """Validated frozen dual-budget limits for one scenario cell."""

    experiment_id: str
    cell_id: str
    turn_tool_cap: int
    scenario_tool_cap: int
    max_turns: int
    deadline_ts: str | None


class ParsedAttempt(NamedTuple):
    """Validated outbound attempt reservation request."""

    experiment_id: str
    cell_id: str
    turn_id: str
    turn_seq: int
    call_id: str
    attempt_no: int
    parent_call_id: str | None
    call_category: str
    counts_against_tool_budget: bool
    request_digest: str
    deadline_ts: str | None
    now_ts: str
    requested_sends: int
    goal_achieved: bool | None
    inline_policy: ParsedPolicy | None
    inline_grant: Row | None
    inline_scope: Row | None


class ParsedPermitRef(NamedTuple):
    """Validated permit reference passed into ``consume``."""

    dispatch_id: str
    permit_id: str
    generation: int | None
    halt_version: int | None
    now_ts: str | None
    inline_grant: Row | None
    inline_scope: Row | None
    field_checks: tuple[tuple[str, Any], ...]


class ParsedUsage(NamedTuple):
    """Validated separate model/token/latency/cost ledger record."""

    model: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    elapsed_ms: int | None
    cost_usd: float | None
    is_lower_bound: bool
    unknown_fields: tuple[str, ...]


class ParsedReceipt(NamedTuple):
    """Validated independent dispatch settlement receipt."""

    experiment_id: str
    dispatch_id: str
    confirmation: str
    now_ts: str
    reason: str | None
    usage: ParsedUsage | None
    inline_grant: Row | None
    inline_scope: Row | None


class ParsedOverrun(NamedTuple):
    """Validated external overrun observation for reconciliation."""

    experiment_id: str
    cell_id: str
    turn_id: str
    turn_seq: int
    call_id: str
    attempt_no: int
    dispatch_id: str
    explicit_dispatch_id: bool
    parent_call_id: str | None
    call_category: str
    counts_against_tool_budget: bool
    request_digest: str
    now_ts: str
    reason: str
    usage: ParsedUsage
    inline_grant: Row | None
    inline_scope: Row | None


class BudgetCounts(NamedTuple):
    """Current settled, pending, and overrun counts for a cell and turn."""

    turn_actual: int
    turn_pending: int
    scenario_actual: int
    scenario_pending: int
    pending_unknown: int
    consumed_unsettled: int
    overrun_rows: int


def mint_dispatch_id() -> str:
    """Allocate a fresh globally unique opaque ``dispatch_id``."""
    return f"disp-{secrets.token_hex(12)}"


def mint_permit_id() -> str:
    """Allocate a fresh globally unique opaque ``permit_id``."""
    return f"perm-{secrets.token_hex(12)}"


def effective_deadline(
    policy_deadline: str | None, attempt_deadline: str | None
) -> str | None:
    """Return the stricter (earlier) of policy and attempt deadlines."""
    if policy_deadline is None:
        return attempt_deadline
    if attempt_deadline is None:
        return policy_deadline
    return min(policy_deadline, attempt_deadline)


def _opt_nonneg_int(value: Any, path: str) -> int | None:
    """Validate optional non-negative integer without bool coercion."""
    return None if value is None else require_int(value, path, minimum=0)


def _opt_nonneg_float(value: Any, path: str) -> float | None:
    """Validate optional finite non-negative float/int without bools."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        fail("invalid_type", path)
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        fail("invalid_value", path)
    return 0.0 if num == 0.0 else num


def _opt_mapping_arg(
    raw: Mapping[str, Any], key: str, path: str
) -> Row | None:
    """Extract an optional mapping argument without mutating it."""
    val = raw.get(key)
    if val is None:
        return None
    if not isinstance(val, Mapping):
        fail("invalid_type", path)
    return val


def _validate_category_and_budget(
    raw: Mapping[str, Any], prefix: str
) -> tuple[str, bool]:
    """Validate ``call_category`` and ``counts_against_tool_budget``."""
    cat = raw["call_category"]
    if not isinstance(cat, str) or cat not in CALL_CATEGORIES:
        fail("invalid_value", f"{prefix}.call_category")
    default_counts = cat not in NON_TOOL_CATEGORIES
    raw_counts = raw.get("counts_against_tool_budget", default_counts)
    counts = require_bool(raw_counts, f"{prefix}.counts_against_tool_budget")
    if cat in NON_TOOL_CATEGORIES and counts:
        fail("invalid_value", f"{prefix}.counts_against_tool_budget")
    return cat, counts


def parse_policy(raw: Any, expected_exp_id: str) -> ParsedPolicy:
    """Strictly validate one per-cell dual-budget policy."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "policy")
    validate_option_keys(
        raw,
        required=_POLICY_REQUIRED,
        allowed=_POLICY_ALLOWED,
        prefix="policy",
    )
    exp_id = req_id(raw, "experiment_id", "policy")
    if exp_id != expected_exp_id:
        fail("parent_mismatch", "policy.experiment_id")
    return ParsedPolicy(
        experiment_id=exp_id,
        cell_id=req_id(raw, "cell_id", "policy"),
        turn_tool_cap=require_int(
            raw["turn_tool_cap"], "policy.turn_tool_cap", minimum=0
        ),
        scenario_tool_cap=require_int(
            raw["scenario_tool_cap"], "policy.scenario_tool_cap", minimum=0
        ),
        max_turns=require_int(raw["max_turns"], "policy.max_turns", minimum=1),
        deadline_ts=opt_token(
            raw.get("deadline_ts"), "ts", "policy.deadline_ts"
        ),
    )


def parse_usage(
    raw: Any, *, must_be_empty: bool = False, prefix: str = "receipt.usage"
) -> ParsedUsage:
    """Strictly parse optional usage metrics and compute lower-bound flag."""
    if raw is None:
        return ParsedUsage(
            None, None, None, None, None, None, True, _USAGE_NUMERIC_FIELDS
        )
    if not isinstance(raw, Mapping):
        fail("invalid_type", prefix)
    validate_option_keys(
        raw, required=frozenset(), allowed=_USAGE_ALLOWED, prefix=prefix
    )
    model = opt_token(raw.get("model"), "id", f"{prefix}.model")
    p_tok = _opt_nonneg_int(
        raw.get("prompt_tokens"), f"{prefix}.prompt_tokens"
    )
    c_tok = _opt_nonneg_int(
        raw.get("completion_tokens"), f"{prefix}.completion_tokens"
    )
    t_tok = _opt_nonneg_int(raw.get("total_tokens"), f"{prefix}.total_tokens")
    e_ms = _opt_nonneg_int(raw.get("elapsed_ms"), f"{prefix}.elapsed_ms")
    cost = _opt_nonneg_float(raw.get("cost_usd"), f"{prefix}.cost_usd")
    if must_be_empty:
        if any(
            v is not None for v in (model, p_tok, c_tok, t_tok, e_ms, cost)
        ):
            fail("invalid_value", prefix)
        return ParsedUsage(None, None, None, None, None, None, False, ())
    if p_tok is not None and c_tok is not None:
        if t_tok is None:
            t_tok = p_tok + c_tok
        elif t_tok != p_tok + c_tok:
            fail("invalid_value", f"{prefix}.total_tokens")
    elif t_tok is not None and (
        (p_tok is not None and t_tok < p_tok)
        or (c_tok is not None and t_tok < c_tok)
    ):
        fail("invalid_value", f"{prefix}.total_tokens")
    values = {
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "total_tokens": t_tok,
        "elapsed_ms": e_ms,
        "cost_usd": cost,
    }
    unknown = tuple(k for k in _USAGE_NUMERIC_FIELDS if values[k] is None)
    return ParsedUsage(
        model=model,
        prompt_tokens=p_tok,
        completion_tokens=c_tok,
        total_tokens=t_tok,
        elapsed_ms=e_ms,
        cost_usd=cost,
        is_lower_bound=bool(unknown),
        unknown_fields=unknown,
    )


def parse_attempt(raw: Any, expected_exp_id: str) -> ParsedAttempt:
    """Strictly validate an outbound attempt reservation request."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "attempt")
    validate_option_keys(
        raw,
        required=_ATTEMPT_REQUIRED,
        allowed=_ATTEMPT_ALLOWED,
        prefix="attempt",
    )
    exp_id = req_id(raw, "experiment_id", "attempt")
    if exp_id != expected_exp_id:
        fail("parent_mismatch", "attempt.experiment_id")
    cat, counts = _validate_category_and_budget(raw, "attempt")
    req_sends = require_int(
        raw.get("requested_sends", 1), "attempt.requested_sends", minimum=0
    )
    if req_sends > 1:
        fail("invalid_value", "attempt.requested_sends")
    raw_goal = raw.get("goal_achieved")
    goal = (
        None
        if raw_goal is None
        else require_bool(raw_goal, "attempt.goal_achieved")
    )
    raw_pol = raw.get("budget_policy")
    inline_policy = (
        None if raw_pol is None else parse_policy(raw_pol, expected_exp_id)
    )
    now_raw = raw.get("now_ts")
    now_ts = (
        utc_now_ms()
        if now_raw is None
        else require_token(now_raw, "ts", "attempt.now_ts")
    )
    return ParsedAttempt(
        experiment_id=exp_id,
        cell_id=req_id(raw, "cell_id", "attempt"),
        turn_id=req_id(raw, "turn_id", "attempt"),
        turn_seq=require_int(raw["turn_seq"], "attempt.turn_seq", minimum=1),
        call_id=req_id(raw, "call_id", "attempt"),
        attempt_no=require_int(
            raw["attempt_no"], "attempt.attempt_no", minimum=1
        ),
        parent_call_id=opt_token(
            raw.get("parent_call_id"), "id", "attempt.parent_call_id"
        ),
        call_category=cat,
        counts_against_tool_budget=counts,
        request_digest=require_token(
            raw["request_digest"], "sha256", "attempt.request_digest"
        ),
        deadline_ts=opt_token(
            raw.get("deadline_ts"), "ts", "attempt.deadline_ts"
        ),
        now_ts=now_ts,
        requested_sends=req_sends,
        goal_achieved=goal,
        inline_policy=inline_policy,
        inline_grant=_opt_mapping_arg(raw, "grant", "attempt.grant"),
        inline_scope=_opt_mapping_arg(raw, "scope", "attempt.scope"),
    )


def _validate_permit_meta_fields(
    raw: Mapping[str, Any], checks: list[tuple[str, Any]]
) -> None:
    """Validate optional digest, deadline, state, and timestamp fields."""
    if "request_digest" in raw:
        checks.append(
            (
                "request_digest",
                require_token(
                    raw["request_digest"], "sha256", "permit.request_digest"
                ),
            )
        )
    if "deadline_ts" in raw:
        checks.append(
            (
                "deadline_ts",
                opt_token(raw["deadline_ts"], "ts", "permit.deadline_ts"),
            )
        )
    if "state" in raw:
        st = raw["state"]
        if not isinstance(st, str) or st not in PERMIT_STATES:
            fail("invalid_value", "permit.state")
        checks.append(("state", st))
    for ts_col in ("reserved_ts", "consumed_ts", "settled_ts"):
        if ts_col in raw:
            opt_token(raw[ts_col], "ts", f"permit.{ts_col}")
    if "settlement_reason" in raw:
        opt_token(
            raw["settlement_reason"], "reason", "permit.settlement_reason"
        )
    if "overrun_violation" in raw:
        require_bool(raw["overrun_violation"], "permit.overrun_violation")


def _validate_permit_optional_fields(
    raw: Mapping[str, Any],
) -> tuple[tuple[str, Any], ...]:
    """Strictly validate every optional permit field and collect DB checks."""
    checks: list[tuple[str, Any]] = []
    for col in (
        "cell_id",
        "turn_id",
        "call_id",
        "holder_ref",
        "process_identity",
    ):
        if col in raw:
            checks.append(
                (col, require_token(raw[col], "id", f"permit.{col}"))
            )
    for col in ("turn_seq", "attempt_no"):
        if col in raw:
            checks.append(
                (col, require_int(raw[col], f"permit.{col}", minimum=1))
            )
    if "parent_call_id" in raw:
        checks.append(
            (
                "parent_call_id",
                opt_token(
                    raw["parent_call_id"], "id", "permit.parent_call_id"
                ),
            )
        )
    if "call_category" in raw:
        cat = raw["call_category"]
        if not isinstance(cat, str) or cat not in CALL_CATEGORIES:
            fail("invalid_value", "permit.call_category")
        checks.append(("call_category", cat))
    if "counts_against_tool_budget" in raw:
        checks.append(
            (
                "counts_against_tool_budget",
                require_bool(
                    raw["counts_against_tool_budget"],
                    "permit.counts_against_tool_budget",
                ),
            )
        )
    _validate_permit_meta_fields(raw, checks)
    return tuple(checks)


def parse_permit_ref(raw: Any, expected_exp_id: str) -> ParsedPermitRef:
    """Strictly validate a permit reference supplied to ``consume``."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "permit")
    validate_option_keys(
        raw,
        required=_PERMIT_REF_REQUIRED,
        allowed=_PERMIT_REF_ALLOWED,
        prefix="permit",
    )
    exp_raw = raw.get("experiment_id")
    if exp_raw is not None:
        exp_id = require_token(exp_raw, "id", "permit.experiment_id")
        if exp_id != expected_exp_id:
            fail("parent_mismatch", "permit.experiment_id")
    raw_gen = raw.get("generation")
    gen = (
        None
        if raw_gen is None
        else require_int(raw_gen, "permit.generation", minimum=1)
    )
    raw_hv = raw.get("halt_version")
    hv = (
        None
        if raw_hv is None
        else require_int(raw_hv, "permit.halt_version", minimum=0)
    )
    return ParsedPermitRef(
        dispatch_id=req_id(raw, "dispatch_id", "permit"),
        permit_id=req_id(raw, "permit_id", "permit"),
        generation=gen,
        halt_version=hv,
        now_ts=opt_token(raw.get("now_ts"), "ts", "permit.now_ts"),
        inline_grant=_opt_mapping_arg(raw, "grant", "permit.grant"),
        inline_scope=_opt_mapping_arg(raw, "scope", "permit.scope"),
        field_checks=_validate_permit_optional_fields(raw),
    )


def parse_receipt(raw: Any, expected_exp_id: str) -> ParsedReceipt:
    """Strictly validate an independent settlement receipt."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "receipt")
    validate_option_keys(
        raw,
        required=_RECEIPT_REQUIRED,
        allowed=_RECEIPT_ALLOWED,
        prefix="receipt",
    )
    exp_id = req_id(raw, "experiment_id", "receipt")
    if exp_id != expected_exp_id:
        fail("parent_mismatch", "receipt.experiment_id")
    raw_conf = raw["dispatch_confirmation"]
    if not isinstance(raw_conf, str):
        fail("invalid_type", "receipt.dispatch_confirmation")
    if raw_conf in _SENT_VALS:
        norm = "confirmed_sent"
    elif raw_conf in _UNSENT_VALS:
        norm = "confirmed_not_sent"
    elif raw_conf in _UNKNOWN_VALS:
        norm = "unknown"
    else:
        fail("invalid_value", "receipt.dispatch_confirmation")
    now_raw = raw.get("now_ts")
    now_ts = (
        utc_now_ms()
        if now_raw is None
        else require_token(now_raw, "ts", "receipt.now_ts")
    )
    raw_usage = raw.get("usage")
    if norm == "confirmed_not_sent":
        usage: ParsedUsage | None = parse_usage(
            raw_usage, must_be_empty=True, prefix="receipt.usage"
        )
    elif norm == "confirmed_sent":
        usage = parse_usage(raw_usage, prefix="receipt.usage")
    else:
        usage = (
            None
            if raw_usage is None
            else parse_usage(raw_usage, prefix="receipt.usage")
        )
    return ParsedReceipt(
        experiment_id=exp_id,
        dispatch_id=req_id(raw, "dispatch_id", "receipt"),
        confirmation=norm,
        now_ts=now_ts,
        reason=opt_token(raw.get("reason"), "reason", "receipt.reason"),
        usage=usage,
        inline_grant=_opt_mapping_arg(raw, "grant", "receipt.grant"),
        inline_scope=_opt_mapping_arg(raw, "scope", "receipt.scope"),
    )


def parse_overrun(raw: Any, expected_exp_id: str) -> ParsedOverrun:
    """Strictly validate an externally observed overrun dispatch record."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "observation")
    validate_option_keys(
        raw,
        required=_ATTEMPT_REQUIRED,
        allowed=_OVERRUN_ALLOWED,
        prefix="observation",
    )
    exp_id = req_id(raw, "experiment_id", "observation")
    if exp_id != expected_exp_id:
        fail("parent_mismatch", "observation.experiment_id")
    cat, counts = _validate_category_and_budget(raw, "observation")
    now_raw = raw.get("now_ts")
    now_ts = (
        utc_now_ms()
        if now_raw is None
        else require_token(now_raw, "ts", "observation.now_ts")
    )
    raw_disp = raw.get("dispatch_id")
    explicit_disp = raw_disp is not None
    dispatch_id = (
        mint_dispatch_id()
        if raw_disp is None
        else require_token(raw_disp, "id", "observation.dispatch_id")
    )
    reason = opt_token(raw.get("reason"), "reason", "observation.reason")
    return ParsedOverrun(
        experiment_id=exp_id,
        cell_id=req_id(raw, "cell_id", "observation"),
        turn_id=req_id(raw, "turn_id", "observation"),
        turn_seq=require_int(
            raw["turn_seq"], "observation.turn_seq", minimum=1
        ),
        call_id=req_id(raw, "call_id", "observation"),
        attempt_no=require_int(
            raw["attempt_no"], "observation.attempt_no", minimum=1
        ),
        dispatch_id=dispatch_id,
        explicit_dispatch_id=explicit_disp,
        parent_call_id=opt_token(
            raw.get("parent_call_id"), "id", "observation.parent_call_id"
        ),
        call_category=cat,
        counts_against_tool_budget=counts,
        request_digest=require_token(
            raw["request_digest"], "sha256", "observation.request_digest"
        ),
        now_ts=now_ts,
        reason=reason or "observed_overrun",
        usage=parse_usage(raw.get("usage"), prefix="observation.usage"),
        inline_grant=_opt_mapping_arg(raw, "grant", "observation.grant"),
        inline_scope=_opt_mapping_arg(raw, "scope", "observation.scope"),
    )


def attempt_binding_sha(
    attempt: ParsedAttempt | ParsedOverrun,
) -> tuple[str, str]:
    """Compute canonical JSON and SHA-256 of an attempt's immutable binding."""
    payload = {
        "attempt_no": attempt.attempt_no,
        "call_category": attempt.call_category,
        "call_id": attempt.call_id,
        "cell_id": attempt.cell_id,
        "counts_against_tool_budget": attempt.counts_against_tool_budget,
        "experiment_id": attempt.experiment_id,
        "parent_call_id": attempt.parent_call_id,
        "request_digest": attempt.request_digest,
        "turn_id": attempt.turn_id,
        "turn_seq": attempt.turn_seq,
    }
    return canonical_text_and_sha(payload, "budget_permits")


def permit_row_to_frozen(row: sqlite3.Row) -> Row:
    """Project one SQLite ``budget_permits`` row to an immutable ``Row``."""
    return freeze_row(
        {
            "experiment_id": str(row["experiment_id"]),
            "cell_id": str(row["cell_id"]),
            "turn_id": str(row["turn_id"]),
            "turn_seq": int(row["turn_seq"]),
            "call_id": str(row["call_id"]),
            "attempt_no": int(row["attempt_no"]),
            "dispatch_id": str(row["dispatch_id"]),
            "permit_id": str(row["permit_id"]),
            "parent_call_id": row["parent_call_id"],
            "call_category": str(row["call_category"]),
            "counts_against_tool_budget": bool(
                row["counts_against_tool_budget"]
            ),
            "generation": int(row["generation"]),
            "halt_version": int(row["halt_version"]),
            "holder_ref": str(row["holder_ref"]),
            "process_identity": str(row["process_identity"]),
            "state": str(row["state"]),
            "deadline_ts": row["deadline_ts"],
            "request_digest": str(row["request_digest"]),
            "reserved_ts": str(row["reserved_ts"]),
            "consumed_ts": row["consumed_ts"],
            "settled_ts": row["settled_ts"],
            "settlement_reason": row["settlement_reason"],
            "overrun_violation": bool(row["overrun_violation"]),
        }
    )


def usage_row_to_frozen(row: sqlite3.Row) -> Row:
    """Project one SQLite ``usage_ledger`` row to an immutable ``Row``."""
    return freeze_row(
        {
            "experiment_id": str(row["experiment_id"]),
            "cell_id": str(row["cell_id"]),
            "turn_id": str(row["turn_id"]),
            "dispatch_id": str(row["dispatch_id"]),
            "call_category": str(row["call_category"]),
            "model": row["model"],
            "prompt_tokens": row["prompt_tokens"],
            "completion_tokens": row["completion_tokens"],
            "total_tokens": row["total_tokens"],
            "elapsed_ms": row["elapsed_ms"],
            "cost_usd": row["cost_usd"],
            "is_lower_bound": bool(row["is_lower_bound"]),
            "unknown_fields": tuple(
                json.loads(str(row["unknown_fields_json"]))
            ),
            "recorded_ts": str(row["recorded_ts"]),
        }
    )
