# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Frozen stage-unit expectations and deterministic output selection.

Supports ``Recorder.expect_units`` and ``Recorder.select_output`` with strict
closed-key validation, bool-as-int rejection, immutable stage/unit version
preservation, draft-substitution rationale and cost tracking, and fail-closed
ambiguous fork rejection.
"""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Literal

from mcp_server_phytomni.contracts.bot_run_config import (
    Row,
    Rows,
    freeze_row,
    thaw_row,
)

from ._recording_unit_parsers import (
    OUTPUT_ALLOWED,
    OUTPUT_REQ,
    SOURCE_TO_STATUS,
    SOURCES,
    UNIT_REF_ALLOWED,
    UNIT_REF_REQ,
    UNIT_STATUSES,
    FailFn,
    SelectedArtifacts,
    SourceConsistencySpec,
    canonical_bytes_safe,
    canonical_hash_safe,
    check_candidates,
    check_keys,
    opt_id,
    opt_reason,
    opt_sha,
    parse_selection_artifacts,
    parse_stage_meta,
    parse_unit_specs,
    req_id,
    req_int,
    scope_tuple,
    validate_source_consistency,
)

__all__ = [
    "ReviewSelectionSummary",
    "SelectedUnitOutput",
    "UnitExpectationRegistry",
]


@dataclass(frozen=True, slots=True)
class OutputDigests:
    """Immutable digest and substitution pointers for one unit selection."""

    selected_output_digest: str | None
    actual_output_digest: str | None
    substitution_source_unit_id: str | None
    substitution_reason: str | None


@dataclass(frozen=True, slots=True)
class SelectedUnitOutput:
    """Immutable selection record for one frozen work unit."""

    work_unit_id: str
    unit_index: int
    unit_status: str
    source: Literal["unit_output", "draft", "none"]
    selected_output_status: Literal[
        "unit_output", "draft_substituted", "none", "conflict", "unknown"
    ]
    digests: OutputDigests
    artifacts: SelectedArtifacts

    @property
    def selected_output_digest(self) -> str | None:
        """Return the delivered output digest, if any."""
        return self.digests.selected_output_digest

    @property
    def actual_output_digest(self) -> str | None:
        """Return the raw attempt output digest before substitution."""
        return self.digests.actual_output_digest

    @property
    def substitution_source_unit_id(self) -> str | None:
        """Return the upstream unit ID used for draft substitution."""
        return self.digests.substitution_source_unit_id

    @property
    def substitution_reason(self) -> str | None:
        """Return the sanitized fallback basis when substituted."""
        return self.digests.substitution_reason

    @property
    def selection_rule(self) -> str | None:
        """Return the frozen delivery rule name applied to this unit."""
        return self.artifacts.cost.selection_rule

    @property
    def attempt_count(self) -> int:
        """Return total recorded attempts for this unit."""
        return self.artifacts.cost.attempt_count

    @property
    def failure_cost(self) -> Row:
        """Return sanitized failure and retry cost counters for this unit."""
        return self.artifacts.cost.failure_cost

    @property
    def error_code(self) -> str | None:
        """Return the sanitized failure code when this unit failed."""
        return self.artifacts.cost.error_code

    @property
    def prior_output_digest(self) -> str | None:
        """Return the preserved prior-version digest, if any."""
        return self.artifacts.provenance.prior_output_digest

    @property
    def rejection_reason(self) -> str | None:
        """Return the sanitized rejection reason when applicable."""
        return self.artifacts.cost.rejection_reason

    @property
    def versions(self) -> Rows:
        """Return preserved version entries for this unit."""
        return self.artifacts.provenance.versions

    def to_row(self) -> Row:
        """Return a deeply frozen dict snapshot of this selection."""
        dig = self.digests
        return freeze_row(
            {
                "work_unit_id": self.work_unit_id,
                "unit_index": self.unit_index,
                "unit_status": self.unit_status,
                "source": self.source,
                "selected_output_status": self.selected_output_status,
                "selected_output_digest": dig.selected_output_digest,
                "actual_output_digest": dig.actual_output_digest,
                "substitution_source_unit_id": (
                    dig.substitution_source_unit_id
                ),
                "substitution_reason": dig.substitution_reason,
                **self.artifacts.to_fields(),
            }
        )


@dataclass(frozen=True, slots=True)
class ReviewSelectionSummary:
    """Frozen Review summary of chapter ordering, fallback, and reentry."""

    order: tuple[int, ...]
    revision_failed: tuple[int, ...]
    selected: Mapping[int, SelectedUnitOutput]
    summary_stage_ids: tuple[str, ...]
    revise_stage_id: str | None
    stage_unit_exports: Rows


def _not_started_export(uid: str, uindex: int) -> Row:
    return freeze_row(
        {
            "work_unit_id": uid,
            "unit_index": uindex,
            "unit_status": "not_started",
            "source": "none",
            "selected_output_status": "none",
            "selected_output_digest": None,
            "actual_output_digest": None,
            "substitution_source_unit_id": None,
            "substitution_reason": None,
            "selection_rule": None,
            "attempt_count": 0,
            "failure_cost": {},
            "error_code": None,
            "prior_output_digest": None,
            "rejection_reason": None,
            "versions": [],
            "material_digest": None,
            "material_ref": None,
            "checkpoint_ref": None,
            "missing_evidence_reasons": [],
        }
    )


@dataclass(slots=True)
class _StageStore:
    stages: dict[tuple[str, str, str, str], Row] = field(default_factory=dict)
    order: list[tuple[str, str, str, str]] = field(default_factory=list)
    entries: dict[tuple[str, str, str, str, int], str] = field(
        default_factory=dict
    )


@dataclass(slots=True)
class _UnitStore:
    owners: dict[tuple[str, str, str, str], str] = field(default_factory=dict)
    expected: dict[tuple[str, str, str, str], Rows] = field(
        default_factory=dict
    )
    meta: dict[tuple[str, str, str, str, str], Row] = field(
        default_factory=dict
    )
    selected: dict[tuple[str, str, str, str, str], SelectedUnitOutput] = field(
        default_factory=dict
    )
    sub_sources: dict[tuple[str, str, str, str], str] = field(
        default_factory=dict
    )


class UnitExpectationRegistry:
    """Strict registry for frozen stage units and output selections."""

    def __init__(self, *, fail_fn: FailFn) -> None:
        self._fail = fail_fn
        self._lock = threading.RLock()
        self._st = _StageStore()
        self._ut = _UnitStore()

    def _resolve_scope(
        self,
        scope: tuple[str, str, str] | None,
        *,
        allow_empty: bool = False,
    ) -> tuple[str, str, str] | None:
        if scope is not None:
            return scope
        unique_scopes = list(
            dict.fromkeys(skey[:3] for skey in self._st.order)
        )
        if not unique_scopes:
            return None if allow_empty else ("", "", "")
        if len(unique_scopes) > 1:
            self._fail("ambiguous_scope", "scope")
        return unique_scopes[0]

    def stage_key_for(
        self, stage_id: str, *, scope: tuple[str, str, str] = ("", "", "")
    ) -> str | None:
        """Return the registered ``stage_key`` for ``stage_id``, if any."""
        with self._lock:
            stage = self._st.stages.get((*scope, stage_id))
            return None if stage is None else str(stage["stage_key"])

    def _validate_prior_stage(
        self, scope: tuple[str, str, str], meta: Row
    ) -> None:
        prior_id = meta["prior_stage_id"]
        if prior_id is None:
            return
        prior_row = self._st.stages.get((*scope, prior_id))
        if prior_row is None:
            self._fail("unknown_stage", "stage.prior_stage_id")
        if str(prior_row["stage_key"]) != str(meta["stage_key"]):
            self._fail("parent_mismatch", "stage.prior_stage_id")
        if int(prior_row["stage_entry_seq"]) >= int(meta["stage_entry_seq"]):
            self._fail("invalid_value", "stage.prior_stage_id")

    def expect_units(self, stage: Row, units: Rows) -> Row:
        """Freeze a stage's expected units in deterministic index order."""
        skey, meta = parse_stage_meta(stage, self._fail)
        scope = skey[:3]
        with self._lock:
            if skey in self._st.stages:
                self._fail("key_conflict", "stage.stage_id")
            entry_key = (
                *scope,
                str(meta["stage_key"]),
                int(meta["stage_entry_seq"]),
            )
            if entry_key in self._st.entries:
                self._fail("key_conflict", "stage.stage_entry_seq")
            self._validate_prior_stage(scope, meta)

            ordered_units = parse_unit_specs(
                units,
                scope=scope,
                run_owners=self._ut.owners,
                fail_fn=self._fail,
            )
            frozen_stage = freeze_row(
                {
                    **meta,
                    "expected_unit_ids": tuple(
                        str(u["work_unit_id"]) for u in ordered_units
                    ),
                    "expected_units_ref": canonical_hash_safe(
                        ordered_units, "stage.expected_units_ref", self._fail
                    ),
                }
            )
            frozen_units = tuple(freeze_row(u) for u in ordered_units)
            self._st.stages[skey] = frozen_stage
            self._st.order.append(skey)
            self._st.entries[entry_key] = str(meta["stage_id"])
            self._ut.expected[skey] = frozen_units
            for frozen_u in frozen_units:
                uid = str(frozen_u["work_unit_id"])
                self._ut.owners[(*scope, uid)] = str(meta["stage_id"])
                self._ut.meta[(*skey, uid)] = frozen_u
            return frozen_stage

    def _check_substitution_acyclic(
        self,
        scope: tuple[str, str, str],
        unit_id: str,
        source_unit_id: str,
    ) -> None:
        if source_unit_id == unit_id:
            self._fail(
                "substitution_cycle", "output.substitution_source_unit_id"
            )
        cursor: str | None = source_unit_id
        visited = {unit_id}
        while cursor is not None:
            if cursor in visited:
                self._fail(
                    "substitution_cycle", "output.substitution_source_unit_id"
                )
            visited.add(cursor)
            cursor = self._ut.sub_sources.get((*scope, cursor))

    def _validate_selection_payload(
        self,
        *,
        scope: tuple[str, str, str],
        unit_id: str,
        unit_index: int,
        output: Row,
    ) -> SelectedUnitOutput:
        raw = check_keys(
            output,
            required=OUTPUT_REQ,
            allowed=OUTPUT_ALLOWED,
            prefix="output",
            fail_fn=self._fail,
        )
        source_raw = raw["source"]
        if not isinstance(source_raw, str) or source_raw not in SOURCES:
            self._fail("invalid_value", "output.source")
        status_raw = raw["unit_status"]
        if not isinstance(status_raw, str) or status_raw not in UNIT_STATUSES:
            self._fail("invalid_value", "output.unit_status")
        sel_dig = opt_sha(
            raw.get("selected_output_digest"),
            "output.selected_output_digest",
            self._fail,
        )
        act_dig = opt_sha(
            raw.get("actual_output_digest"),
            "output.actual_output_digest",
            self._fail,
        )
        sub_src = opt_id(
            raw.get("substitution_source_unit_id"),
            "output.substitution_source_unit_id",
            self._fail,
        )
        sub_reason = opt_reason(
            raw.get("substitution_reason"),
            "output.substitution_reason",
            self._fail,
        )
        source_lit = validate_source_consistency(
            SourceConsistencySpec(
                source_raw=source_raw,
                status_raw=status_raw,
                sel_dig=sel_dig,
                sub_src=sub_src,
                sub_reason=sub_reason,
            ),
            self._fail,
        )
        if sub_src is not None:
            self._check_substitution_acyclic(scope, unit_id, sub_src)
        check_candidates(
            raw.get("candidates"),
            selected_digest=sel_dig,
            source=source_lit,
            fail_fn=self._fail,
        )
        return SelectedUnitOutput(
            work_unit_id=unit_id,
            unit_index=unit_index,
            unit_status=status_raw,
            source=source_lit,
            selected_output_status=SOURCE_TO_STATUS[source_lit],
            digests=OutputDigests(
                selected_output_digest=sel_dig,
                actual_output_digest=act_dig,
                substitution_source_unit_id=sub_src,
                substitution_reason=sub_reason,
            ),
            artifacts=parse_selection_artifacts(raw, self._fail),
        )

    def select_output(self, unit: Row, output: Row) -> SelectedUnitOutput:
        """Record deterministic output selection for an expected work unit."""
        raw_u = check_keys(
            unit,
            required=UNIT_REF_REQ,
            allowed=UNIT_REF_ALLOWED,
            prefix="unit",
            fail_fn=self._fail,
        )
        scope = scope_tuple(raw_u, "unit", self._fail)
        stage_id = req_id(raw_u["stage_id"], "unit.stage_id", self._fail)
        unit_id = req_id(
            raw_u["work_unit_id"], "unit.work_unit_id", self._fail
        )
        skey = (*scope, stage_id)
        with self._lock:
            stage_row = self._st.stages.get(skey)
            if stage_row is None:
                self._fail("unknown_stage", "unit.stage_id")
            if (
                raw_u.get("stage_key") is not None
                and raw_u["stage_key"] != stage_row["stage_key"]
            ):
                self._fail("parent_mismatch", "unit.stage_key")
            ukey = (*skey, unit_id)
            meta = self._ut.meta.get(ukey)
            if meta is None:
                self._fail("unexpected_unit", "unit.work_unit_id")
            unit_index = int(meta["unit_index"])
            if raw_u.get("unit_index") is not None:
                supplied_idx = req_int(
                    raw_u["unit_index"],
                    "unit.unit_index",
                    self._fail,
                    minimum=0,
                )
                if supplied_idx != unit_index:
                    self._fail("parent_mismatch", "unit.unit_index")

            selection = self._validate_selection_payload(
                scope=scope,
                unit_id=unit_id,
                unit_index=unit_index,
                output=output,
            )
            existing = self._ut.selected.get(ukey)
            if existing is not None:
                if canonical_bytes_safe(
                    thaw_row(existing.to_row()), "output", self._fail
                ) != canonical_bytes_safe(
                    thaw_row(selection.to_row()), "output", self._fail
                ):
                    self._fail(
                        "conflicting_output_selection", "unit.work_unit_id"
                    )
                return existing
            self._ut.selected[ukey] = selection
            if selection.substitution_source_unit_id is not None:
                self._ut.sub_sources[(*scope, unit_id)] = (
                    selection.substitution_source_unit_id
                )
            return selection

    def expected_units(
        self,
        stage_id: str,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Rows:
        """Return frozen expected units for ``stage_id`` sorted by index."""
        valid_id = req_id(stage_id, "stage_id", self._fail)
        with self._lock:
            resolved = self._resolve_scope(scope)
            assert resolved is not None
            skey = (*resolved, valid_id)
            if skey not in self._ut.expected:
                self._fail("unknown_stage", "stage_id")
            return self._ut.expected[skey]

    def selected_outputs(
        self,
        stage_id: str,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Mapping[int, Row]:
        """Return selected output rows keyed by frozen ``unit_index``."""
        valid_id = req_id(stage_id, "stage_id", self._fail)
        with self._lock:
            resolved = self._resolve_scope(scope)
            assert resolved is not None
            skey = (*resolved, valid_id)
            if skey not in self._ut.expected:
                self._fail("unknown_stage", "stage_id")
            out: dict[int, Row] = {}
            for unit in self._ut.expected[skey]:
                uid = str(unit["work_unit_id"])
                sel = self._ut.selected.get((*skey, uid))
                if sel is not None:
                    out[int(unit["unit_index"])] = sel.to_row()
            return MappingProxyType(out)

    def stage_unit_exports(
        self,
        stage_id: str,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Rows:
        """Export every expected unit in frozen order, including unfinished."""
        valid_id = req_id(stage_id, "stage_id", self._fail)
        with self._lock:
            resolved = self._resolve_scope(scope)
            assert resolved is not None
            skey = (*resolved, valid_id)
            if skey not in self._ut.expected:
                self._fail("unknown_stage", "stage_id")
            exported: list[Row] = []
            for unit in self._ut.expected[skey]:
                uid = str(unit["work_unit_id"])
                uindex = int(unit["unit_index"])
                sel = self._ut.selected.get((*skey, uid))
                exported.append(
                    sel.to_row()
                    if sel is not None
                    else _not_started_export(uid, uindex)
                )
            return tuple(exported)

    def stage_instances(
        self,
        stage_key: str | None = None,
        *,
        scope: tuple[str, str, str] | None = None,
    ) -> Rows:
        """Return frozen stage expectations in entry order."""
        if stage_key is not None:
            req_id(stage_key, "stage_key", self._fail)
        with self._lock:
            resolved = self._resolve_scope(scope, allow_empty=True)
            if resolved is None:
                return ()
            matched = [
                self._st.stages[skey]
                for skey in self._st.order
                if skey[:3] == resolved
                and (
                    stage_key is None
                    or str(self._st.stages[skey]["stage_key"]) == stage_key
                )
            ]
            matched.sort(
                key=lambda row: (
                    int(row["stage_entry_seq"]),
                    str(row["stage_id"]),
                )
            )
            return tuple(matched)

    def _collect_stage_selections(
        self, skey: tuple[str, str, str, str], expected: Rows
    ) -> tuple[dict[int, SelectedUnitOutput], tuple[int, ...]]:
        selected_map: dict[int, SelectedUnitOutput] = {}
        failed_indices: list[int] = []
        for unit in expected:
            uindex = int(unit["unit_index"])
            sel = self._ut.selected.get((*skey, str(unit["work_unit_id"])))
            if sel is not None:
                selected_map[uindex] = sel
                if sel.unit_status != "succeeded":
                    failed_indices.append(uindex)
            else:
                failed_indices.append(uindex)
        return selected_map, tuple(failed_indices)

    def review_selection_summary(
        self,
        *,
        revise_stage_id: str | None = None,
        scope: tuple[str, str, str] | None = None,
    ) -> ReviewSelectionSummary:
        """Build a frozen Review summary of order, drafts, and reentry."""
        with self._lock:
            resolved = self._resolve_scope(scope, allow_empty=True)
            if resolved is None:
                return ReviewSelectionSummary(
                    order=(),
                    revision_failed=(),
                    selected=MappingProxyType({}),
                    summary_stage_ids=(),
                    revise_stage_id=None,
                    stage_unit_exports=(),
                )
            summary_ids = tuple(
                str(st["stage_id"])
                for st in self.stage_instances("summary", scope=resolved)
            )
            if revise_stage_id is None:
                revise_stages = self.stage_instances("revise", scope=resolved)
                target_id = (
                    str(revise_stages[-1]["stage_id"])
                    if revise_stages
                    else None
                )
            else:
                target_id = req_id(
                    revise_stage_id, "revise_stage_id", self._fail
                )
            if target_id is None:
                return ReviewSelectionSummary(
                    order=(),
                    revision_failed=(),
                    selected=MappingProxyType({}),
                    summary_stage_ids=summary_ids,
                    revise_stage_id=None,
                    stage_unit_exports=(),
                )
            expected = self.expected_units(target_id, scope=resolved)
            selected_map, failed = self._collect_stage_selections(
                (*resolved, target_id), expected
            )
            return ReviewSelectionSummary(
                order=tuple(int(u["unit_index"]) for u in expected),
                revision_failed=failed,
                selected=MappingProxyType(selected_map),
                summary_stage_ids=summary_ids,
                revise_stage_id=target_id,
                stage_unit_exports=self.stage_unit_exports(
                    target_id, scope=resolved
                ),
            )
