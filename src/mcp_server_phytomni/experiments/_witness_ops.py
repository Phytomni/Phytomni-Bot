# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal closed-schema parsers and attestation helpers for C5 witness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Final, NamedTuple

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Rows,
    thaw_row,
)

from ._budget_parsers import parse_usage
from .recording import (
    fail,
    is_sequence,
    opt_token,
    require_bool,
    require_id_list,
    require_int,
    require_token,
    validate_option_keys,
    word_set,
)

METERING_BOUNDARIES: Final[frozenset[str]] = word_set(
    "direct_http direct_llm direct_css direct_nl2sql direct_db "
    "relay_css relay_forward relay_bi relay_gateway synthetic_transport"
)
TOOL_CATEGORIES: Final[frozenset[str]] = word_set(
    "retrieval external_rerank nl2sql database tool"
)
NON_TOOL_CATEGORIES: Final[frozenset[str]] = word_set("model relay_gateway")
CALL_CATEGORIES: Final[frozenset[str]] = TOOL_CATEGORIES | NON_TOOL_CATEGORIES
DISPATCH_CONFIRMATIONS: Final[frozenset[str]] = word_set(
    "reserved_unconfirmed confirmed_sent proved_unsent send_unknown"
)
DISPATCH_OUTCOMES: Final[frozenset[str]] = word_set(
    "succeeded failed cancelled timed_out unknown unconfirmed"
)
SETTLEMENT_STATES: Final[frozenset[str]] = word_set(
    "in_flight settled_consumed settled_released pending_unknown unsettled"
)
EXECUTOR_REPOS: Final[frozenset[str]] = word_set("bot manuscript")
ZERO_CALL_CLOSE_CONDITIONS: Final[tuple[str, ...]] = (
    "boundary_closed",
    "cell_registered_before_cutoff",
    "zero_tool_dispatches_observed",
    "no_unknown_or_unconfirmed_dispatches",
    "no_observer_faults",
    "independent_custodian_source",
)
WITNESS_FILENAMES: Final[tuple[str, ...]] = (
    "streams.json",
    "sends.jsonl",
    "witness.json",
    "attestations.json",
)
STREAM_DIR_KEYS: Final[frozenset[str]] = word_set(
    "cell_id producer_id stream_id last_seq"
)

_STREAM_REQ: Final[frozenset[str]] = word_set(
    "experiment_id batch_id cell_id producer_id stream_id metering_boundary"
)
_STREAM_ALL: Final[frozenset[str]] = _STREAM_REQ | word_set("last_seq")
_INTENT_REQ: Final[frozenset[str]] = word_set(
    "experiment_id batch_id cell_id turn_id turn_seq producer_id stream_id "
    "call_id attempt_no dispatch_id permit_id generation halt_version "
    "holder_ref process_identity metering_boundary call_category "
    "counts_against_tool_budget request_digest recorded_ts"
)
_INTENT_ALL: Final[frozenset[str]] = _INTENT_REQ | word_set(
    "run_id parent_call_id"
)
_OUTCOME_REQ: Final[frozenset[str]] = word_set(
    "experiment_id batch_id dispatch_id dispatch_confirmation outcome "
    "settlement_state settled_ts"
)
_OUTCOME_ALL: Final[frozenset[str]] = _OUTCOME_REQ | word_set(
    "error_code response_digest usage call_ledger_ref"
)
_DIRECT_REQ: Final[frozenset[str]] = _INTENT_REQ | word_set(
    "dispatch_confirmation outcome settlement_state settled_ts"
)
_DIRECT_ALL: Final[frozenset[str]] = _DIRECT_REQ | word_set(
    "run_id parent_call_id error_code response_digest usage call_ledger_ref"
)
_SEND_DISK_KEYS: Final[frozenset[str]] = _DIRECT_ALL | word_set(
    "schema_version executor_repo seq"
)
_CUTOFF_REQ: Final[frozenset[str]] = word_set(
    "experiment_id batch_id cutoff_ts"
)
_CUTOFF_ALL: Final[frozenset[str]] = _CUTOFF_REQ | word_set(
    "observation_id assigned_cell_ids"
)
_USAGE_KEYS: Final[tuple[str, ...]] = (
    "model",
    "cost_usd",
    "elapsed_ms",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
)


class ParsedStream(NamedTuple):
    """Validated immutable stream registration entry."""

    experiment_id: str
    batch_id: str
    cell_id: str
    producer_id: str
    stream_id: str
    metering_boundary: str
    last_seq: int


class ParsedCutoff(NamedTuple):
    """Validated boundary cutoff specification for ``close_boundary``."""

    experiment_id: str
    batch_id: str
    cutoff_ts: str
    observation_id: str | None
    assigned_cell_ids: tuple[str, ...] | None


def normalize_witness_usage(
    raw: Any, *, must_be_empty: bool, prefix: str
) -> dict[str, Any] | None:
    """Strictly validate closed 6-key usage metrics aligned with budget."""
    if raw is None:
        return None
    parsed = parse_usage(raw, must_be_empty=must_be_empty, prefix=prefix)
    if must_be_empty:
        return None
    out: dict[str, Any] = {}
    for key in _USAGE_KEYS:
        val = getattr(parsed, key)
        if val is not None:
            out[key] = val
    return out or None


def _check_parent_ids(
    raw: Mapping[str, Any], expected: tuple[str, str], prefix: str
) -> tuple[str, str]:
    exp_id = require_token(
        raw["experiment_id"], "id", f"{prefix}.experiment_id"
    )
    batch_id = require_token(raw["batch_id"], "id", f"{prefix}.batch_id")
    if exp_id != expected[0]:
        fail("parent_mismatch", f"{prefix}.experiment_id")
    if batch_id != expected[1]:
        fail("parent_mismatch", f"{prefix}.batch_id")
    return exp_id, batch_id


def _check_boundary_and_category(
    raw: Mapping[str, Any], prefix: str
) -> tuple[str, str, bool]:
    boundary = raw["metering_boundary"]
    if not isinstance(boundary, str) or boundary not in METERING_BOUNDARIES:
        fail("invalid_metering_boundary", f"{prefix}.metering_boundary")
    cat = raw["call_category"]
    if not isinstance(cat, str) or cat not in CALL_CATEGORIES:
        fail("invalid_call_category", f"{prefix}.call_category")
    counts = require_bool(
        raw["counts_against_tool_budget"],
        f"{prefix}.counts_against_tool_budget",
    )
    if counts and (cat in NON_TOOL_CATEGORIES or boundary == "relay_gateway"):
        fail("invalid_value", f"{prefix}.counts_against_tool_budget")
    return boundary, cat, counts


def validate_outcome_triplet(
    conf: Any, outcome: Any, settlement: Any, prefix: str
) -> tuple[str, str, str]:
    """Validate confirmation, outcome, and settlement-state consistency."""
    if not isinstance(conf, str) or conf not in DISPATCH_CONFIRMATIONS:
        fail("invalid_value", f"{prefix}.dispatch_confirmation")
    if not isinstance(outcome, str) or outcome not in DISPATCH_OUTCOMES:
        fail("invalid_value", f"{prefix}.outcome")
    if not isinstance(settlement, str) or settlement not in SETTLEMENT_STATES:
        fail("invalid_value", f"{prefix}.settlement_state")
    if conf in ("send_unknown", "reserved_unconfirmed") and outcome not in (
        "unknown",
        "unconfirmed",
    ):
        fail("invalid_value", f"{prefix}.outcome")
    if conf == "proved_unsent" and outcome == "succeeded":
        fail("invalid_value", f"{prefix}.outcome")
    valid_settle = {
        "confirmed_sent": ("settled_consumed", "unsettled"),
        "proved_unsent": ("settled_released", "unsettled"),
        "send_unknown": ("pending_unknown", "unsettled"),
        "reserved_unconfirmed": ("in_flight", "pending_unknown", "unsettled"),
    }
    if settlement not in valid_settle[conf]:
        fail("invalid_value", f"{prefix}.settlement_state")
    return conf, outcome, settlement


def _parse_optional_outcome_extras(
    raw: Mapping[str, Any], conf: str, prefix: str
) -> dict[str, Any]:
    resp_dig = opt_token(
        raw.get("response_digest"), "sha256", f"{prefix}.response_digest"
    )
    is_unsent = conf == "proved_unsent"
    if is_unsent and resp_dig is not None:
        fail("invalid_value", f"{prefix}.response_digest")
    usage = normalize_witness_usage(
        raw.get("usage"),
        must_be_empty=is_unsent,
        prefix=f"{prefix}.usage",
    )
    return {
        "error_code": opt_token(
            raw.get("error_code"), "reason", f"{prefix}.error_code"
        ),
        "response_digest": resp_dig,
        "usage": usage,
        "call_ledger_ref": opt_token(
            raw.get("call_ledger_ref"), "id", f"{prefix}.call_ledger_ref"
        ),
    }


def parse_stream_key(raw: Any, expected: tuple[str, str]) -> ParsedStream:
    """Strictly validate one stream registration mapping."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "stream")
    validate_option_keys(
        raw, required=_STREAM_REQ, allowed=_STREAM_ALL, prefix="stream"
    )
    exp_id, batch_id = _check_parent_ids(raw, expected, "stream")
    boundary = raw["metering_boundary"]
    if not isinstance(boundary, str) or boundary not in METERING_BOUNDARIES:
        fail("invalid_metering_boundary", "stream.metering_boundary")
    return ParsedStream(
        experiment_id=exp_id,
        batch_id=batch_id,
        cell_id=require_token(raw["cell_id"], "id", "stream.cell_id"),
        producer_id=require_token(
            raw["producer_id"], "id", "stream.producer_id"
        ),
        stream_id=require_token(raw["stream_id"], "id", "stream.stream_id"),
        metering_boundary=boundary,
        last_seq=require_int(
            raw.get("last_seq", 0), "stream.last_seq", minimum=0
        ),
    )


def _parse_intent_fields(
    raw: Mapping[str, Any], expected: tuple[str, str], prefix: str
) -> dict[str, Any]:
    exp_id, batch_id = _check_parent_ids(raw, expected, prefix)
    boundary, cat, counts = _check_boundary_and_category(raw, prefix)
    id_fields = (
        "cell_id",
        "turn_id",
        "producer_id",
        "stream_id",
        "call_id",
        "dispatch_id",
        "permit_id",
        "holder_ref",
        "process_identity",
    )
    return {
        "experiment_id": exp_id,
        "batch_id": batch_id,
        **{k: require_token(raw[k], "id", f"{prefix}.{k}") for k in id_fields},
        "run_id": opt_token(raw.get("run_id"), "id", f"{prefix}.run_id"),
        "parent_call_id": opt_token(
            raw.get("parent_call_id"), "id", f"{prefix}.parent_call_id"
        ),
        "turn_seq": require_int(
            raw["turn_seq"], f"{prefix}.turn_seq", minimum=1
        ),
        "attempt_no": require_int(
            raw["attempt_no"], f"{prefix}.attempt_no", minimum=1
        ),
        "generation": require_int(
            raw["generation"], f"{prefix}.generation", minimum=1
        ),
        "halt_version": require_int(
            raw["halt_version"], f"{prefix}.halt_version", minimum=0
        ),
        "metering_boundary": boundary,
        "call_category": cat,
        "counts_against_tool_budget": counts,
        "request_digest": require_token(
            raw["request_digest"], "sha256", f"{prefix}.request_digest"
        ),
        "recorded_ts": require_token(
            raw["recorded_ts"], "ts", f"{prefix}.recorded_ts"
        ),
    }


def parse_send_intent(raw: Any, expected: tuple[str, str]) -> dict[str, Any]:
    """Validate pre-send intent record bound to permit and generation."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "dispatch")
    validate_option_keys(
        raw, required=_INTENT_REQ, allowed=_INTENT_ALL, prefix="dispatch"
    )
    return {
        **_parse_intent_fields(raw, expected, "dispatch"),
        "dispatch_confirmation": "reserved_unconfirmed",
        "outcome": "unconfirmed",
        "settlement_state": "in_flight",
        "error_code": None,
        "response_digest": None,
        "usage": None,
        "call_ledger_ref": None,
        "settled_ts": None,
    }


def parse_send_outcome(raw: Any, expected: tuple[str, str]) -> dict[str, Any]:
    """Validate post-send witness outcome and settlement update."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "outcome")
    validate_option_keys(
        raw, required=_OUTCOME_REQ, allowed=_OUTCOME_ALL, prefix="outcome"
    )
    exp_id, batch_id = _check_parent_ids(raw, expected, "outcome")
    conf, outcome, settlement = validate_outcome_triplet(
        raw["dispatch_confirmation"],
        raw["outcome"],
        raw["settlement_state"],
        "outcome",
    )
    return {
        "experiment_id": exp_id,
        "batch_id": batch_id,
        "dispatch_id": require_token(
            raw["dispatch_id"], "id", "outcome.dispatch_id"
        ),
        "dispatch_confirmation": conf,
        "outcome": outcome,
        "settlement_state": settlement,
        **_parse_optional_outcome_extras(raw, conf, "outcome"),
        "settled_ts": require_token(
            raw["settled_ts"], "ts", "outcome.settled_ts"
        ),
    }


def parse_direct_dispatch(
    raw: Any, expected: tuple[str, str]
) -> dict[str, Any]:
    """Validate a single-step dispatch record supplied to record_dispatch."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "dispatch")
    validate_option_keys(
        raw, required=_DIRECT_REQ, allowed=_DIRECT_ALL, prefix="dispatch"
    )
    fields = _parse_intent_fields(raw, expected, "dispatch")
    conf, outcome, settlement = validate_outcome_triplet(
        raw["dispatch_confirmation"],
        raw["outcome"],
        raw["settlement_state"],
        "dispatch",
    )
    return {
        **fields,
        "dispatch_confirmation": conf,
        "outcome": outcome,
        "settlement_state": settlement,
        **_parse_optional_outcome_extras(raw, conf, "dispatch"),
        "settled_ts": require_token(
            raw["settled_ts"], "ts", "dispatch.settled_ts"
        ),
    }


def validate_send_disk_row(
    raw: Mapping[str, Any], expected: tuple[str, str], prefix: str
) -> dict[str, Any]:
    """Strictly validate one persisted ``sends.jsonl`` row against schema."""
    validate_option_keys(
        raw, required=_SEND_DISK_KEYS, allowed=_SEND_DISK_KEYS, prefix=prefix
    )
    sv = raw["schema_version"]
    if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
        fail("invalid_schema_version", f"{prefix}.schema_version")
    repo = raw["executor_repo"]
    if not isinstance(repo, str) or repo not in EXECUTOR_REPOS:
        fail("invalid_executor", f"{prefix}.executor_repo")
    fields = _parse_intent_fields(raw, expected, prefix)
    conf, outcome, settlement = validate_outcome_triplet(
        raw["dispatch_confirmation"],
        raw["outcome"],
        raw["settlement_state"],
        prefix,
    )
    seq = require_int(raw["seq"], f"{prefix}.seq", minimum=0)
    if conf == "proved_unsent" and seq != 0:
        fail("invalid_value", f"{prefix}.seq")
    if conf != "proved_unsent" and seq < 1:
        fail("invalid_value", f"{prefix}.seq")
    settled_raw = raw["settled_ts"]
    if settled_raw is None:
        if conf != "reserved_unconfirmed" or settlement != "in_flight":
            fail("invalid_value", f"{prefix}.settled_ts")
        settled_ts: str | None = None
    else:
        settled_ts = require_token(settled_raw, "ts", f"{prefix}.settled_ts")
    return {
        "schema_version": SCHEMA_VERSION,
        "executor_repo": repo,
        "seq": seq,
        **fields,
        "dispatch_confirmation": conf,
        "outcome": outcome,
        "settlement_state": settlement,
        **_parse_optional_outcome_extras(raw, conf, prefix),
        "settled_ts": settled_ts,
    }


def validate_stream_dir_rows(
    rows: Any,
    err_path: str,
    *,
    require_sorted: bool = False,
) -> dict[str, tuple[str, str, int]]:
    """Validate closed 4-key stream directory rows and reject duplicate IDs."""
    if not is_sequence(rows):
        fail("invalid_type", err_path)
    out: dict[str, tuple[str, str, int]] = {}
    order_keys: list[tuple[str, str, str]] = []
    for idx, row in enumerate(rows):
        row_path = f"{err_path}[{idx}]"
        if not isinstance(row, Mapping):
            fail("invalid_type", row_path)
        validate_option_keys(
            row,
            required=STREAM_DIR_KEYS,
            allowed=STREAM_DIR_KEYS,
            prefix=row_path,
        )
        sid = require_token(row["stream_id"], "id", f"{row_path}.stream_id")
        if sid in out:
            fail("duplicate_key", f"{row_path}.stream_id")
        cid = require_token(row["cell_id"], "id", f"{row_path}.cell_id")
        pid = require_token(
            row["producer_id"], "id", f"{row_path}.producer_id"
        )
        seq = require_int(row["last_seq"], f"{row_path}.last_seq", minimum=0)
        out[sid] = (cid, pid, seq)
        order_keys.append((cid, pid, sid))
    if require_sorted and order_keys != sorted(order_keys):
        fail("invalid_order", err_path)
    return out


def parse_cutoff(raw: Any, expected: tuple[str, str]) -> ParsedCutoff:
    """Validate closed boundary cutoff metadata."""
    if not isinstance(raw, Mapping):
        fail("invalid_type", "cutoff")
    validate_option_keys(
        raw, required=_CUTOFF_REQ, allowed=_CUTOFF_ALL, prefix="cutoff"
    )
    exp_id, batch_id = _check_parent_ids(raw, expected, "cutoff")
    raw_assigned = raw.get("assigned_cell_ids")
    assigned = (
        None
        if raw_assigned is None
        else tuple(
            sorted(
                require_id_list(
                    raw_assigned, "cutoff.assigned_cell_ids", unique=True
                )
            )
        )
    )
    return ParsedCutoff(
        experiment_id=exp_id,
        batch_id=batch_id,
        cutoff_ts=require_token(raw["cutoff_ts"], "ts", "cutoff.cutoff_ts"),
        observation_id=opt_token(
            raw.get("observation_id"), "id", "cutoff.observation_id"
        ),
        assigned_cell_ids=assigned,
    )


def is_unknown_send(rec: Mapping[str, Any]) -> bool:
    """Return True when a send record has unknown/unsettled boundary state."""
    conf = rec["dispatch_confirmation"]
    return (
        conf in ("send_unknown", "reserved_unconfirmed")
        or rec["outcome"] in ("unknown", "unconfirmed")
        or rec["settlement_state"]
        in ("in_flight", "pending_unknown", "unsettled")
    )


def derive_cell_attestation(
    cell_id: str,
    stream_ids: Sequence[str],
    cell_sends: Sequence[Mapping[str, Any]],
    *,
    observer_fault: bool,
) -> dict[str, Any]:
    """Derive deterministic per-cell zero-call and completeness attestation."""
    wire_sends = [
        r for r in cell_sends if r["dispatch_confirmation"] != "proved_unsent"
    ]
    tool_sends = [r for r in wire_sends if r["counts_against_tool_budget"]]
    confirmed = [
        r for r in cell_sends if r["dispatch_confirmation"] == "confirmed_sent"
    ]
    failed = [
        r
        for r in confirmed
        if r["outcome"] in ("failed", "cancelled", "timed_out")
    ]
    unsent = [
        r for r in cell_sends if r["dispatch_confirmation"] == "proved_unsent"
    ]
    unknown = [r for r in cell_sends if is_unknown_send(r)]

    reasons: list[str] = []
    if not stream_ids:
        reasons.append("unregistered_cell")
    if unknown:
        reasons.append("unknown_dispatch_outcome")
    if observer_fault:
        reasons.append("observer_fault")
    dedup = sorted(set(reasons))
    verified = not dedup
    return {
        "cell_id": cell_id,
        "stream_ids": sorted(stream_ids),
        "dispatch_count": len(wire_sends),
        "tool_dispatch_count": len(tool_sends),
        "confirmed_sent_count": len(confirmed),
        "failed_count": len(failed),
        "proved_unsent_count": len(unsent),
        "unknown_count": len(unknown),
        "zero_call": verified and not wire_sends,
        "zero_tool_call": verified and not tool_sends,
        "verified": verified,
        "reasons": dedup,
    }


def thaw_rows(rows: Rows) -> list[dict[str, Any]]:
    """Convert frozen ``Rows`` into plain dicts for canonical encoding."""
    return [thaw_row(row) for row in rows]
