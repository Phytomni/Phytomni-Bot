# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Effective change scope evaluation across units, re-entries, and hops.

Evaluates whole-chain and single-stage effective coverage, enforces strict
non-interchangeability of all six unit statuses, validates continued units,
and detects partial swaps, re-entry misses, unauthorized non-target stage
changes, and implicit coupling violations.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final

from mcp_server_phytomni.contracts.bot_run_config import Row, Rows, freeze_row

from . import recording as rec
from ._intervention_catalog import NON_COUPLABLE_KINDS, scan_score_blind
from ._intervention_provenance import (
    CONTINUED_ALLOWED,
    CONTINUED_REQ,
    EXECUTED_STATUSES,
    OBSERVATION_STATUSES,
    index_bindings,
    match_binding,
    verify_provenance_chain,
)
from .recording import fail, word_set

__all__ = [
    "OBSERVATION_STATUSES",
    "EffectiveChangeScope",
    "evaluate_effective_change_scope",
    "verify_provenance_chain",
]

_STATUS_REASON: Final[dict[str, str]] = {
    "unreachable": "unit_unreachable",
    "skipped": "unit_skipped",
    "missing": "unit_missing",
    "failed": "unit_failed",
    "substituted": "unit_substituted",
}
_EVAL_ALLOWED: Final[frozenset[str]] = word_set(
    "expected_units observations continued_units downstream_stage_key"
)


class EffectiveChangeScope(Mapping[str, Any]):
    """Frozen effective-change-scope verdict supporting Mapping & attrs."""

    __slots__ = ("_row",)

    def __init__(self, payload: Mapping[str, Any]) -> None:
        self._row: Row = freeze_row(payload)

    def __getitem__(self, key: str) -> Any:
        return self._row[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._row)

    def __len__(self) -> int:
        return len(self._row)

    def to_row(self) -> Row:
        """Return the deeply frozen Row representation."""
        return self._row

    @property
    def unit_only(self) -> bool:
        """Return True when only a proper subset of stage units swapped."""
        return bool(self._row["unit_only"])

    @property
    def stage_complete(self) -> bool:
        """Return True iff all target units & re-entries cleanly swapped."""
        return bool(self._row["stage_complete"])

    @property
    def whole_chain_complete(self) -> bool:
        """Return True iff a whole-chain intervention covered every stage."""
        return bool(self._row["whole_chain_complete"])

    @property
    def reentry_complete(self) -> bool:
        """Return True iff no stage re-entry missed the target swap."""
        return bool(self._row["reentry_complete"])

    @property
    def provenance_verified(self) -> bool:
        """Return True iff every observation verified all 5 provenance hops."""
        return bool(self._row["provenance_verified"])

    @property
    def unauthorized_stage_changes(self) -> Rows:
        """Return frozen records of unrequested non-target stage drift."""
        return self._row["unauthorized_stage_changes"]

    @property
    def confounded(self) -> bool:
        """Return True iff unauthorized stage change or coupling occurred."""
        return bool(self._row["confounded"])

    @property
    def attributable(self) -> bool:
        """Return True iff effective change scope is clean and verified."""
        return bool(self._row["attributable"])

    @property
    def swapped_unit_count(self) -> int:
        """Return verified succeeded units matching target configuration."""
        return int(self._row["swapped_unit_count"])

    @property
    def status_counts(self) -> Row:
        """Return exact counts for all six non-interchangeable statuses."""
        return self._row["status_counts"]

    @property
    def reasons(self) -> tuple[str, ...]:
        """Return sorted unique canonical diagnostic reason codes."""
        return tuple(self._row["reasons"])


@dataclass(slots=True)
class _ScopeFindings:
    """Collected diagnostic breaks, unauthorized changes, and reason codes."""

    provenance_breaks: list[Row] = field(default_factory=list)
    unauthorized: list[Row] = field(default_factory=list)
    coupling: list[Row] = field(default_factory=list)
    reentry_missed: list[Row] = field(default_factory=list)
    reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class _ScopeCoverage:
    """Unit status counts and target coverage trackers."""

    status_counts: dict[str, int] = field(
        default_factory=lambda: dict.fromkeys(OBSERVATION_STATUSES, 0)
    )
    swapped_keys: set[tuple[str, int]] = field(default_factory=set)
    seen_target_units: set[tuple[str, int]] = field(default_factory=set)
    target_entries_ok: dict[tuple[str, int], bool] = field(
        default_factory=dict
    )
    continued_keys: set[tuple[str, int]] = field(default_factory=set)
    counts: list[int] = field(default_factory=lambda: [0, 0])


def _parse_expected_units(
    raw_expected: Any, default_stages: tuple[str, ...]
) -> dict[str, tuple[int, ...]]:
    if raw_expected is None:
        return {s_key: (1,) for s_key in default_stages}
    if not isinstance(raw_expected, Mapping):
        fail("invalid_type", "observations.expected_units")
    out: dict[str, tuple[int, ...]] = {}
    for raw_k, raw_vals in raw_expected.items():
        s_key = rec.require_token(raw_k, "id", "observations.expected_units")
        if not rec.is_sequence(raw_vals):
            fail("invalid_type", f"observations.expected_units.{s_key}")
        indices = tuple(
            rec.require_int(
                v, f"observations.expected_units.{s_key}[{i}]", minimum=0
            )
            for i, v in enumerate(raw_vals)
        )
        out[s_key] = tuple(dict.fromkeys(indices))
    return out


def _check_non_target_drift(verdict: Row, findings: _ScopeFindings) -> None:
    status = str(verdict["unit_status"])
    obs_m, exp_m = (
        verdict["observed_bound_model"],
        verdict["expected_bound_model"],
    )
    obs_d = verdict["observed_deployment_version"]
    exp_d = verdict["expected_deployment_version"]
    model_drift = exp_m is not None and obs_m is not None and obs_m != exp_m
    dep_drift = exp_d is not None and obs_d is not None and obs_d != exp_d
    if status in EXECUTED_STATUSES and (model_drift or dep_drift):
        findings.unauthorized.append(
            freeze_row(
                {
                    "stage_key": verdict["stage_key"],
                    "stage_entry_seq": verdict["stage_entry_seq"],
                    "unit_index": verdict["unit_index"],
                    "expected_bound_model": exp_m,
                    "observed_bound_model": obs_m,
                    "expected_deployment_version": exp_d,
                    "observed_deployment_version": obs_d,
                }
            )
        )
        findings.reasons.append("unauthorized_stage_change")
    elif str(verdict["component_kind"]) in NON_COUPLABLE_KINDS and any(
        "coupling" in b for b in verdict["breaks"]
    ):
        findings.reasons.append("implicit_coupling_violation")


def _record_target_outcome(
    verdict: Row,
    findings: _ScopeFindings,
    cov: _ScopeCoverage,
) -> None:
    s_key = str(verdict["stage_key"])
    u_idx = int(verdict["unit_index"])
    entry_seq = int(verdict["stage_entry_seq"])
    obs_m, exp_m = (
        verdict["observed_bound_model"],
        verdict["expected_bound_model"],
    )
    obs_d = verdict["observed_deployment_version"]
    exp_d = verdict["expected_deployment_version"]
    model_miss = exp_m is not None and obs_m is not None and obs_m != exp_m
    dep_miss = exp_d is not None and obs_d is not None and obs_d != exp_d
    if model_miss or dep_miss:
        if entry_seq > 1:
            findings.reentry_missed.append(
                freeze_row(
                    {
                        "stage_key": s_key,
                        "stage_id": verdict["stage_id"],
                        "stage_entry_seq": entry_seq,
                        "expected_bound_model": exp_m,
                        "observed_bound_model": obs_m,
                        "expected_deployment_version": exp_d,
                        "observed_deployment_version": obs_d,
                    }
                )
            )
            findings.reasons.append("reentry_swap_missed")
        elif bool(verdict["targeted"]):
            findings.reasons.append("target_model_not_swapped")
        cov.target_entries_ok[(s_key, entry_seq)] = False
        return
    if not bool(verdict["verified"]):
        cov.target_entries_ok[(s_key, entry_seq)] = False
        return
    cov.swapped_keys.add((s_key, u_idx))
    cov.target_entries_ok.setdefault((s_key, entry_seq), True)


def _apply_verdict(
    verdict: Row,
    findings: _ScopeFindings,
    cov: _ScopeCoverage,
    *,
    downstream_stage: str | None = None,
) -> None:
    status = str(verdict["unit_status"])
    s_key = str(verdict["stage_key"])
    u_idx = int(verdict["unit_index"])
    entry_seq = int(verdict["stage_entry_seq"])
    breaks = tuple(verdict["breaks"])

    if breaks:
        findings.provenance_breaks.append(verdict)
        findings.reasons.extend(breaks)
        if any("coupling" in b for b in breaks):
            findings.coupling.append(verdict)
            findings.reasons.append("implicit_coupling_violation")

    is_ds_stage = downstream_stage is not None and s_key == downstream_stage
    if not bool(verdict["targeted"]):
        _check_non_target_drift(verdict, findings)
        if not is_ds_stage:
            return
    if (s_key, u_idx) in cov.continued_keys:
        fail("continuation_overlap_forbidden", "observations.observations")

    cov.status_counts[status] += 1
    cov.seen_target_units.add((s_key, u_idx))
    cov.counts[1] += 1
    if status != "succeeded":
        findings.reasons.append(_STATUS_REASON[status])
        cov.target_entries_ok[(s_key, entry_seq)] = False
        return
    _record_target_outcome(verdict, findings, cov)


def _validate_scope_continued_item(
    item: Any,
    idx: int,
    by_pair: Mapping[tuple[str, str], Row],
    by_stage: Mapping[str, list[Row]],
) -> tuple[str, int, str]:
    p = f"observations.continued_units[{idx}]"
    if not isinstance(item, Mapping):
        fail("invalid_type", p)
    rec.validate_option_keys(
        item, required=CONTINUED_REQ, allowed=CONTINUED_ALLOWED, prefix=p
    )
    s_key = rec.require_token(item["stage_key"], "id", f"{p}.stage_key")
    u_idx = rec.require_int(item["unit_index"], f"{p}.unit_index", minimum=0)
    if not rec.require_bool(item["verified"], f"{p}.verified"):
        fail("unverified_continuation_unit", f"{p}.verified")
    if item["unit_status"] != "succeeded":
        fail("invalid_continuation_status", f"{p}.unit_status")
    run_id = rec.require_token(
        item["source_run_id"], "id", f"{p}.source_run_id"
    )
    rec.require_token(item["work_unit_id"], "id", f"{p}.work_unit_id")
    rec.require_token(item["checkpoint_ref"], "id", f"{p}.checkpoint_ref")
    rec.require_token(item["output_digest"], "sha256", f"{p}.output_digest")
    rec.require_token(
        item["provenance_digest"], "sha256", f"{p}.provenance_digest"
    )
    raw_role = item.get("role")
    if raw_role is not None:
        role = rec.require_token(raw_role, "id", f"{p}.role")
        binding = by_pair.get((s_key, role))
        if binding is None:
            fail("unknown_role", f"{p}.role")
    else:
        binding = match_binding(item, by_pair, by_stage) or next(
            (
                b
                for b in by_stage.get(s_key, ())
                if not bool(b.get("optional_branch"))
            ),
            None,
        )
        if binding is None:
            fail("unknown_stage", f"{p}.stage_key")
    u_model = rec.require_token(item["bound_model"], "id", f"{p}.bound_model")
    exp_m = binding.get("expected_bound_model")
    if exp_m is not None and u_model != exp_m:
        fail("continuation_config_mismatch", f"{p}.bound_model")
    return s_key, u_idx, run_id


def _apply_continued(
    raw_continued: Sequence[Any],
    by_pair: Mapping[tuple[str, str], Row],
    by_stage: Mapping[str, list[Row]],
    cov: _ScopeCoverage,
) -> None:
    seen_run: str | None = None
    for idx, item in enumerate(raw_continued):
        s_key, u_idx, run_id = _validate_scope_continued_item(
            item, idx, by_pair, by_stage
        )
        if seen_run is None:
            seen_run = run_id
        elif run_id != seen_run:
            fail(
                "cross_run_continuation_forbidden",
                f"observations.continued_units[{idx}].source_run_id",
            )
        key = (s_key, u_idx)
        if key in cov.continued_keys:
            fail("duplicate_key", f"observations.continued_units[{idx}]")
        cov.continued_keys.add(key)
        cov.status_counts["succeeded"] += 1
        cov.seen_target_units.add(key)
        cov.swapped_keys.add(key)
        cov.counts[0] += 1


def _tally_expected(
    expected_map: Mapping[str, tuple[int, ...]],
    findings: _ScopeFindings,
    cov: _ScopeCoverage,
) -> tuple[int, int]:
    expected_pairs = {
        (s_key, u_idx)
        for s_key, indices in expected_map.items()
        for u_idx in indices
    }
    missing = expected_pairs - cov.seen_target_units
    if missing:
        cov.status_counts["missing"] += len(missing)
        findings.reasons.append("unit_missing")
    expected_total = len(expected_pairs)
    swapped_total = len(cov.swapped_keys & expected_pairs)
    if 0 < swapped_total < expected_total:
        findings.reasons.append("partial_unit_coverage")
    return expected_total, swapped_total


def _finalize_scope(
    first: Row,
    expected_map: Mapping[str, tuple[int, ...]],
    required_stages: tuple[str, ...],
    state: tuple[_ScopeFindings, _ScopeCoverage, str | None],
) -> EffectiveChangeScope:
    findings, cov, downstream_stage = state
    scope_kind = str(first["scope_kind"])
    omitted_wc = (
        downstream_stage is None
        and scope_kind == "whole_chain"
        and any(not expected_map.get(sk) for sk in required_stages)
    )
    if omitted_wc:
        findings.reasons.append("whole_chain_stage_omitted")
    expected_total, swapped_total = _tally_expected(
        expected_map, findings, cov
    )
    confounded = bool(findings.unauthorized) or bool(findings.coupling)
    stage_complete = (
        0 < expected_total == swapped_total
        and all(
            cov.status_counts[k] == 0
            for k in (
                "unreachable",
                "skipped",
                "missing",
                "failed",
                "substituted",
            )
        )
        and not findings.provenance_breaks
        and not findings.reentry_missed
        and all(cov.target_entries_ok.values())
        and not confounded
        and not omitted_wc
    )
    attributable = (
        stage_complete and not findings.provenance_breaks and not confounded
    )
    return EffectiveChangeScope(
        {
            "scope_kind": scope_kind,
            "design_role": str(first["design_role"]),
            "matrix_position": str(first["matrix_position"]),
            "is_single_factor": bool(first["is_single_factor"]),
            "is_diagonal": bool(first["is_diagonal"]),
            "unit_only": 0 < swapped_total < expected_total
            and not stage_complete,
            "stage_complete": stage_complete,
            "whole_chain_complete": (
                downstream_stage is None
                and scope_kind == "whole_chain"
                and not omitted_wc
                and stage_complete
            ),
            "reentry_complete": not findings.reentry_missed
            and all(
                ok for (_, seq), ok in cov.target_entries_ok.items() if seq > 1
            ),
            "reentry_missed_entries": tuple(findings.reentry_missed),
            "provenance_verified": not findings.provenance_breaks,
            "provenance_breaks": tuple(findings.provenance_breaks),
            "unauthorized_stage_changes": tuple(findings.unauthorized),
            "coupling_violations": tuple(findings.coupling),
            "confounded": confounded,
            "attributable": attributable,
            "single_factor_attributable": attributable
            and bool(first["is_single_factor"]),
            "expected_unit_count": expected_total,
            "swapped_unit_count": swapped_total,
            "continued_unit_count": cov.counts[0],
            "new_unit_count": cov.counts[1],
            "status_counts": cov.status_counts,
            "reasons": tuple(sorted(set(findings.reasons))),
        }
    )


def evaluate_effective_change_scope(
    bindings: Rows, observations: Row
) -> EffectiveChangeScope:
    """Evaluate effective change scope across units, re-entries, and hops."""
    if not isinstance(observations, Mapping):
        fail("invalid_type", "observations")
    scan_score_blind(observations, "observations")
    obj = rec.thaw_strict_json(observations, "observations")
    rec.encode_canonical_json(obj, "observations")
    rec.validate_option_keys(
        obj,
        required=frozenset(),
        allowed=_EVAL_ALLOWED,
        prefix="observations",
    )
    first, by_pair, by_stage = index_bindings(bindings)
    ds_stage = rec.opt_token(
        obj.get("downstream_stage_key"),
        "id",
        "observations.downstream_stage_key",
    )
    required_stages = tuple(
        dict.fromkeys(
            str(b["stage_key"])
            for b in bindings
            if bool(b["targeted"]) and not bool(b["optional_branch"])
        )
    )
    default_stages = (ds_stage,) if ds_stage is not None else required_stages
    expected_map = _parse_expected_units(
        obj.get("expected_units"), default_stages
    )
    raw_obs = obj.get("observations", ())
    if not rec.is_sequence(raw_obs):
        fail("invalid_type", "observations.observations")
    raw_cont = obj.get("continued_units", ())
    if not rec.is_sequence(raw_cont):
        fail("invalid_type", "observations.continued_units")
    findings, cov = _ScopeFindings(), _ScopeCoverage()
    _apply_continued(raw_cont, by_pair, by_stage, cov)
    for item in raw_obs:
        _apply_verdict(
            verify_provenance_chain(item, bindings),
            findings,
            cov,
            downstream_stage=ds_stage,
        )
    return _finalize_scope(
        first, expected_map, required_stages, (findings, cov, ds_stage)
    )
