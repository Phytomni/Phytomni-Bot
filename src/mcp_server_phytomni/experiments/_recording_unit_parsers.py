# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Strict parsers and validators for C5 stage-unit recording."""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, NoReturn

from mcp_server_phytomni.contracts.bot_run_config import (
    ID_PATTERN,
    REASON_CODE_PATTERN,
    SHA256_PATTERN,
    Row,
    Rows,
    freeze_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    CanonicalJsonError,
    canonical_json_bytes,
    canonical_sha256,
)

__all__ = [
    "FailFn",
    "OUTPUT_ALLOWED",
    "OUTPUT_REQ",
    "SOURCE_TO_STATUS",
    "SOURCES",
    "SelectedArtifacts",
    "SelectionCost",
    "SelectionProvenance",
    "SourceConsistencySpec",
    "UNIT_REF_ALLOWED",
    "UNIT_REF_REQ",
    "UNIT_STATUSES",
    "canonical_bytes_safe",
    "canonical_hash_safe",
    "check_candidates",
    "check_keys",
    "opt_id",
    "opt_reason",
    "opt_sha",
    "parse_selection_artifacts",
    "parse_stage_meta",
    "parse_unit_specs",
    "req_id",
    "req_int",
    "scope_tuple",
    "validate_source_consistency",
]

type FailFn = Callable[[str, str], NoReturn]

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_REASON_RE: Final[re.Pattern[str]] = re.compile(REASON_CODE_PATTERN)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)

_STAGE_REQ: Final[frozenset[str]] = frozenset({"stage_id", "stage_key"})
_STAGE_ALLOWED: Final[frozenset[str]] = _STAGE_REQ | frozenset(
    {
        "experiment_id",
        "cell_id",
        "run_id",
        "stage_order",
        "stage_entry_seq",
        "prior_stage_id",
        "reentry_reason",
        "upstream_input_source",
        "stage_input_digest",
    }
)
_UNIT_SPEC_REQ: Final[frozenset[str]] = frozenset(
    {"work_unit_id", "unit_index"}
)
_UNIT_SPEC_ALLOWED: Final[frozenset[str]] = _UNIT_SPEC_REQ | frozenset(
    {"role_key", "unit_label", "expected_source_unit_id", "input_digest"}
)
UNIT_REF_REQ: Final[frozenset[str]] = frozenset({"stage_id", "work_unit_id"})
UNIT_REF_ALLOWED: Final[frozenset[str]] = UNIT_REF_REQ | frozenset(
    {"experiment_id", "cell_id", "run_id", "unit_index", "stage_key"}
)
OUTPUT_REQ: Final[frozenset[str]] = frozenset({"source", "unit_status"})
OUTPUT_ALLOWED: Final[frozenset[str]] = OUTPUT_REQ | frozenset(
    {
        "selected_output_digest",
        "actual_output_digest",
        "substitution_source_unit_id",
        "substitution_reason",
        "selection_rule",
        "candidates",
        "versions",
        "attempt_count",
        "failure_cost",
        "error_code",
        "prior_output_digest",
        "rejection_reason",
        "material_digest",
        "material_ref",
        "checkpoint_ref",
        "missing_evidence_reasons",
    }
)
_CANDIDATE_REQ: Final[frozenset[str]] = frozenset(
    {"candidate_id", "eligible", "output_digest"}
)
_CANDIDATE_ALLOWED: Final[frozenset[str]] = _CANDIDATE_REQ | frozenset(
    {"source", "rank"}
)
_VERSION_REQ: Final[frozenset[str]] = frozenset(
    {"version_id", "kind", "status"}
)
_VERSION_ALLOWED: Final[frozenset[str]] = _VERSION_REQ | frozenset(
    {"output_digest", "error_code", "attempt_no"}
)
_COST_INT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "model_calls",
        "tool_attempts_charged",
        "tool_attempts_pending",
        "prompt_tokens",
        "completion_tokens",
        "duration_ms",
        "failed_attempts",
    }
)
_COST_ALLOWED: Final[frozenset[str]] = _COST_INT_KEYS | frozenset({"cost_usd"})

SOURCES: Final[frozenset[str]] = frozenset({"unit_output", "draft", "none"})
UNIT_STATUSES: Final[frozenset[str]] = frozenset(
    {"succeeded", "failed", "cancelled", "timed_out", "unknown"}
)
_VERSION_KINDS: Final[frozenset[str]] = frozenset(
    {
        "plan",
        "evidence",
        "draft",
        "critique",
        "revision",
        "summary",
        "approval",
        "follow_up",
    }
)
_VERSION_STATUSES: Final[frozenset[str]] = frozenset(
    {"succeeded", "failed", "empty", "rejected", "cancelled", "timed_out"}
)
_UPSTREAM_SOURCES: Final[frozenset[str]] = frozenset(
    {
        "frozen_baseline",
        "frozen_candidate",
        "frozen_independent",
        "initial_turn",
        "live_parent",
    }
)
SOURCE_TO_STATUS: Final[
    dict[str, Literal["unit_output", "draft_substituted", "none"]]
] = {
    "unit_output": "unit_output",
    "draft": "draft_substituted",
    "none": "none",
}


@dataclass(frozen=True, slots=True)
class SelectionCost:
    """Immutable rule, attempt, failure-cost, and error fields."""

    selection_rule: str | None
    attempt_count: int
    failure_cost: Row
    error_code: str | None
    rejection_reason: str | None


@dataclass(frozen=True, slots=True)
class SelectionProvenance:
    """Immutable version and evidence-provenance metadata."""

    prior_output_digest: str | None
    versions: Rows
    material_digest: str | None
    material_ref: str | None
    checkpoint_ref: str | None
    missing_evidence_reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SelectedArtifacts:
    """Immutable cost and provenance bundle for a unit output."""

    cost: SelectionCost
    provenance: SelectionProvenance

    def to_fields(self) -> dict[str, Any]:
        """Return flat JSON-ready field mapping for frozen row export."""
        return {
            "selection_rule": self.cost.selection_rule,
            "attempt_count": self.cost.attempt_count,
            "failure_cost": dict(self.cost.failure_cost),
            "error_code": self.cost.error_code,
            "prior_output_digest": self.provenance.prior_output_digest,
            "rejection_reason": self.cost.rejection_reason,
            "versions": list(self.provenance.versions),
            "material_digest": self.provenance.material_digest,
            "material_ref": self.provenance.material_ref,
            "checkpoint_ref": self.provenance.checkpoint_ref,
            "missing_evidence_reasons": list(
                self.provenance.missing_evidence_reasons
            ),
        }


@dataclass(frozen=True, slots=True)
class SourceConsistencySpec:
    """Inputs validated by ``validate_source_consistency``."""

    source_raw: str
    status_raw: str
    sel_dig: str | None
    sub_src: str | None
    sub_reason: str | None


def _is_seq(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(
        value, (str, bytes, bytearray)
    )


def check_keys(
    raw: Any,
    *,
    required: frozenset[str],
    allowed: frozenset[str],
    prefix: str,
    fail_fn: FailFn,
) -> Mapping[str, Any]:
    """Validate closed mapping keys without echoing unknown key names."""
    if not isinstance(raw, Mapping):
        fail_fn("invalid_type", prefix)
    for key in sorted(required):
        if key not in raw:
            fail_fn("missing_field", f"{prefix}.{key}")
    for key in raw:
        if key not in allowed:
            fail_fn("unexpected_field", f"{prefix}.<key>")
    return raw


def req_id(val: Any, path: str, fail_fn: FailFn) -> str:
    """Validate a required C5 identifier token."""
    if not isinstance(val, str) or not _ID_RE.fullmatch(val):
        fail_fn("invalid_id", path)
    return val


def opt_id(val: Any, path: str, fail_fn: FailFn) -> str | None:
    """Validate an optional C5 identifier token."""
    return None if val is None else req_id(val, path, fail_fn)


def opt_sha(val: Any, path: str, fail_fn: FailFn) -> str | None:
    """Validate an optional lowercase 64-hex SHA-256 digest."""
    if val is None:
        return None
    if not isinstance(val, str) or not _SHA256_RE.fullmatch(val):
        fail_fn("invalid_sha256", path)
    return val


def opt_reason(val: Any, path: str, fail_fn: FailFn) -> str | None:
    """Validate an optional sanitized reason code."""
    if val is None:
        return None
    if not isinstance(val, str) or not _REASON_RE.fullmatch(val):
        fail_fn("invalid_format", path)
    return val


def req_int(val: Any, path: str, fail_fn: FailFn, *, minimum: int = 0) -> int:
    """Validate a non-boolean integer satisfying ``val >= minimum``."""
    if isinstance(val, bool) or not isinstance(val, int):
        fail_fn("invalid_type", path)
    if val < minimum:
        fail_fn("invalid_value", path)
    return val


def scope_tuple(
    raw: Mapping[str, Any], prefix: str, fail_fn: FailFn
) -> tuple[str, str, str]:
    """Extract normalized ``(experiment_id, cell_id, run_id)`` scope keys."""
    exp_id = opt_id(
        raw.get("experiment_id"), f"{prefix}.experiment_id", fail_fn
    )
    cell_id = opt_id(raw.get("cell_id"), f"{prefix}.cell_id", fail_fn)
    run_id = opt_id(raw.get("run_id"), f"{prefix}.run_id", fail_fn)
    return (exp_id or "", cell_id or "", run_id or "")


def canonical_bytes_safe(value: Any, path: str, fail_fn: FailFn) -> bytes:
    """Encode ``value`` canonically or raise a sanitized experiment error."""
    try:
        return canonical_json_bytes(value)
    except (CanonicalJsonError, TypeError):
        return fail_fn("invalid_format", path)


def canonical_hash_safe(value: Any, path: str, fail_fn: FailFn) -> str:
    """Return canonical SHA-256 hex digest or raise a sanitized error."""
    try:
        return canonical_sha256(value)
    except (CanonicalJsonError, TypeError):
        return fail_fn("invalid_format", path)


def _parse_failure_cost(raw: Any, fail_fn: FailFn) -> Row:
    if raw is None:
        return freeze_row({})
    mapping = check_keys(
        raw,
        required=frozenset(),
        allowed=_COST_ALLOWED,
        prefix="output.failure_cost",
        fail_fn=fail_fn,
    )
    out: dict[str, Any] = {}
    for key, val in mapping.items():
        path = f"output.failure_cost.{key}"
        if key in _COST_INT_KEYS:
            out[key] = req_int(val, path, fail_fn, minimum=0)
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                fail_fn("invalid_type", path)
            num = float(val)
            if not math.isfinite(num) or num < 0.0:
                fail_fn("invalid_value", path)
            out[key] = num
    return freeze_row(out)


def _parse_versions(raw: Any, fail_fn: FailFn) -> Rows:
    if raw is None:
        return ()
    if not _is_seq(raw):
        fail_fn("invalid_type", "output.versions")
    seen_ids: set[str] = set()
    parsed: list[Row] = []
    for idx, item in enumerate(raw):
        path = f"output.versions[{idx}]"
        entry = check_keys(
            item,
            required=_VERSION_REQ,
            allowed=_VERSION_ALLOWED,
            prefix=path,
            fail_fn=fail_fn,
        )
        vid = req_id(entry["version_id"], f"{path}.version_id", fail_fn)
        if vid in seen_ids:
            fail_fn("duplicate_key", f"{path}.version_id")
        seen_ids.add(vid)
        kind = entry["kind"]
        if not isinstance(kind, str) or kind not in _VERSION_KINDS:
            fail_fn("invalid_value", f"{path}.kind")
        status = entry["status"]
        if not isinstance(status, str) or status not in _VERSION_STATUSES:
            fail_fn("invalid_value", f"{path}.status")
        raw_att = entry.get("attempt_no")
        att_no = (
            None
            if raw_att is None
            else req_int(raw_att, f"{path}.attempt_no", fail_fn, minimum=1)
        )
        parsed.append(
            freeze_row(
                {
                    "version_id": vid,
                    "kind": kind,
                    "status": status,
                    "output_digest": opt_sha(
                        entry.get("output_digest"),
                        f"{path}.output_digest",
                        fail_fn,
                    ),
                    "error_code": opt_reason(
                        entry.get("error_code"), f"{path}.error_code", fail_fn
                    ),
                    "attempt_no": att_no,
                }
            )
        )
    return tuple(parsed)


def _parse_missing_reasons(raw: Any, fail_fn: FailFn) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not _is_seq(raw):
        fail_fn("invalid_type", "output.missing_evidence_reasons")
    out: list[str] = []
    for idx, item in enumerate(raw):
        reason = opt_reason(
            item, f"output.missing_evidence_reasons[{idx}]", fail_fn
        )
        if reason is None:
            fail_fn(
                "invalid_format", f"output.missing_evidence_reasons[{idx}]"
            )
        out.append(reason)
    return tuple(out)


def _parse_candidate_entry(
    idx: int,
    item: Any,
    seen_cids: set[str],
    fail_fn: FailFn,
) -> tuple[bool, str | None, str | None]:
    path = f"output.candidates[{idx}]"
    entry = check_keys(
        item,
        required=_CANDIDATE_REQ,
        allowed=_CANDIDATE_ALLOWED,
        prefix=path,
        fail_fn=fail_fn,
    )
    cid = req_id(entry["candidate_id"], f"{path}.candidate_id", fail_fn)
    if cid in seen_cids:
        fail_fn("duplicate_key", f"{path}.candidate_id")
    seen_cids.add(cid)
    elig = entry["eligible"]
    if not isinstance(elig, bool):
        fail_fn("invalid_type", f"{path}.eligible")
    dig = opt_sha(entry["output_digest"], f"{path}.output_digest", fail_fn)
    cand_src = entry.get("source")
    if cand_src is not None and (
        not isinstance(cand_src, str) or cand_src not in SOURCES
    ):
        fail_fn("invalid_value", f"{path}.source")
    if entry.get("rank") is not None:
        req_int(entry["rank"], f"{path}.rank", fail_fn, minimum=0)
    return elig, dig, cand_src


def check_candidates(
    raw: Any,
    *,
    selected_digest: str | None,
    source: str,
    fail_fn: FailFn,
) -> None:
    """Reject ambiguous conflicting forks among eligible candidate outputs."""
    if raw is None:
        return
    if not _is_seq(raw):
        fail_fn("invalid_type", "output.candidates")
    eligible_digests: set[str | None] = set()
    eligible_sources: set[str] = set()
    seen_cids: set[str] = set()
    for idx, item in enumerate(raw):
        elig, dig, cand_src = _parse_candidate_entry(
            idx, item, seen_cids, fail_fn
        )
        if elig:
            eligible_digests.add(dig)
            if cand_src is not None:
                eligible_sources.add(cand_src)
    if len(eligible_digests) > 1 or len(eligible_sources) > 1:
        fail_fn("ambiguous_fork_selection", "output.candidates")
    if not eligible_digests and source != "none":
        fail_fn("no_eligible_candidate", "output.candidates")
    if len(eligible_digests) == 1 and (
        next(iter(eligible_digests)) != selected_digest
    ):
        fail_fn("ambiguous_fork_selection", "output.selected_output_digest")
    if len(eligible_sources) == 1 and next(iter(eligible_sources)) != source:
        fail_fn("ambiguous_fork_selection", "output.source")


def validate_source_consistency(
    spec: SourceConsistencySpec,
    fail_fn: FailFn,
) -> Literal["unit_output", "draft", "none"]:
    """Enforce consistency between source, unit_status, and fallback."""
    if spec.source_raw == "draft":
        if spec.status_raw == "succeeded":
            fail_fn("invalid_selection_state", "output.source")
        if spec.sub_src is None:
            fail_fn("missing_field", "output.substitution_source_unit_id")
        if spec.sub_reason is None:
            fail_fn("missing_field", "output.substitution_reason")
        if spec.sel_dig is None:
            fail_fn("missing_field", "output.selected_output_digest")
        return "draft"
    if spec.sub_src is not None or spec.sub_reason is not None:
        fail_fn(
            "invalid_selection_state", "output.substitution_source_unit_id"
        )
    if spec.source_raw == "unit_output":
        if spec.status_raw != "succeeded" or spec.sel_dig is None:
            fail_fn("invalid_selection_state", "output.source")
        return "unit_output"
    if spec.sel_dig is not None:
        fail_fn("invalid_selection_state", "output.selected_output_digest")
    return "none"


def parse_selection_artifacts(
    raw: Mapping[str, Any], fail_fn: FailFn
) -> SelectedArtifacts:
    """Parse optional cost, version, and provenance fields for a selection."""
    return SelectedArtifacts(
        cost=SelectionCost(
            selection_rule=opt_reason(
                raw.get("selection_rule"), "output.selection_rule", fail_fn
            ),
            attempt_count=req_int(
                raw.get("attempt_count", 1),
                "output.attempt_count",
                fail_fn,
                minimum=1,
            ),
            failure_cost=_parse_failure_cost(raw.get("failure_cost"), fail_fn),
            error_code=opt_reason(
                raw.get("error_code"), "output.error_code", fail_fn
            ),
            rejection_reason=opt_reason(
                raw.get("rejection_reason"), "output.rejection_reason", fail_fn
            ),
        ),
        provenance=SelectionProvenance(
            prior_output_digest=opt_sha(
                raw.get("prior_output_digest"),
                "output.prior_output_digest",
                fail_fn,
            ),
            versions=_parse_versions(raw.get("versions"), fail_fn),
            material_digest=opt_sha(
                raw.get("material_digest"), "output.material_digest", fail_fn
            ),
            material_ref=opt_id(
                raw.get("material_ref"), "output.material_ref", fail_fn
            ),
            checkpoint_ref=opt_id(
                raw.get("checkpoint_ref"), "output.checkpoint_ref", fail_fn
            ),
            missing_evidence_reasons=_parse_missing_reasons(
                raw.get("missing_evidence_reasons"), fail_fn
            ),
        ),
    )


def parse_stage_meta(
    stage: Row, fail_fn: FailFn
) -> tuple[tuple[str, str, str, str], dict[str, Any]]:
    """Validate stage metadata passed to ``Recorder.expect_units``."""
    raw = check_keys(
        stage,
        required=_STAGE_REQ,
        allowed=_STAGE_ALLOWED,
        prefix="stage",
        fail_fn=fail_fn,
    )
    scope = scope_tuple(raw, "stage", fail_fn)
    stage_id = req_id(raw["stage_id"], "stage.stage_id", fail_fn)
    stage_key = req_id(raw["stage_key"], "stage.stage_key", fail_fn)
    entry_seq = req_int(
        raw.get("stage_entry_seq", 1),
        "stage.stage_entry_seq",
        fail_fn,
        minimum=1,
    )
    raw_order = raw.get("stage_order")
    stage_order = (
        None
        if raw_order is None
        else req_int(raw_order, "stage.stage_order", fail_fn, minimum=0)
    )
    up_src = raw.get("upstream_input_source")
    if up_src is not None and (
        not isinstance(up_src, str) or up_src not in _UPSTREAM_SOURCES
    ):
        fail_fn("invalid_value", "stage.upstream_input_source")
    meta = {
        "experiment_id": scope[0] or None,
        "cell_id": scope[1] or None,
        "run_id": scope[2] or None,
        "stage_id": stage_id,
        "stage_key": stage_key,
        "stage_order": stage_order,
        "stage_entry_seq": entry_seq,
        "prior_stage_id": opt_id(
            raw.get("prior_stage_id"), "stage.prior_stage_id", fail_fn
        ),
        "reentry_reason": opt_reason(
            raw.get("reentry_reason"), "stage.reentry_reason", fail_fn
        ),
        "upstream_input_source": up_src,
        "stage_input_digest": opt_sha(
            raw.get("stage_input_digest"), "stage.stage_input_digest", fail_fn
        ),
    }
    return (*scope, stage_id), meta


def parse_unit_specs(
    units: Rows,
    *,
    scope: tuple[str, str, str],
    run_owners: Mapping[tuple[str, str, str, str], str],
    fail_fn: FailFn,
) -> list[dict[str, Any]]:
    """Validate and deterministically sort unit specifications by index."""
    if not _is_seq(units):
        fail_fn("invalid_type", "units")
    seen_ids: set[str] = set()
    seen_indices: set[int] = set()
    parsed: list[dict[str, Any]] = []
    for idx, raw_unit in enumerate(units):
        path = f"units[{idx}]"
        entry = check_keys(
            raw_unit,
            required=_UNIT_SPEC_REQ,
            allowed=_UNIT_SPEC_ALLOWED,
            prefix=path,
            fail_fn=fail_fn,
        )
        uid = req_id(entry["work_unit_id"], f"{path}.work_unit_id", fail_fn)
        uindex = req_int(
            entry["unit_index"], f"{path}.unit_index", fail_fn, minimum=0
        )
        if uid in seen_ids or (*scope, uid) in run_owners:
            fail_fn("duplicate_key", f"{path}.work_unit_id")
        if uindex in seen_indices:
            fail_fn("duplicate_key", f"{path}.unit_index")
        seen_ids.add(uid)
        seen_indices.add(uindex)
        parsed.append(
            {
                "work_unit_id": uid,
                "unit_index": uindex,
                "role_key": opt_id(
                    entry.get("role_key"), f"{path}.role_key", fail_fn
                ),
                "unit_label": opt_reason(
                    entry.get("unit_label"), f"{path}.unit_label", fail_fn
                ),
                "expected_source_unit_id": opt_id(
                    entry.get("expected_source_unit_id"),
                    f"{path}.expected_source_unit_id",
                    fail_fn,
                ),
                "input_digest": opt_sha(
                    entry.get("input_digest"), f"{path}.input_digest", fail_fn
                ),
            }
        )
    parsed.sort(key=lambda item: int(item["unit_index"]))
    return parsed
