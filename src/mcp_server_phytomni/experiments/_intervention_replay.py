# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Controlled stage replay execution and downstream causal propagation.

Implements ``async replay_stage(section, context)`` over parsed cross-sections
with derived replay identity, independent replay budget enforcement, segregated
local/downstream artifact storage, and downstream causal propagation checks.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from mcp_server_phytomni.contracts.bot_run_config import Row, Rows, freeze_row

from . import _scope_ops as scope_ops
from . import recording as rec
from ._intervention_replay_parsers import (
    REPLAY_KINDS,
    SECTION_KINDS,
    ParsedSection,
    parse_replay_section,
)
from ._intervention_scope import (
    OBSERVATION_STATUSES,
    EffectiveChangeScope,
    evaluate_effective_change_scope,
)
from .recording import RunContext, fail
from .scope import cell_scope

__all__ = [
    "REPLAY_KINDS",
    "SECTION_KINDS",
    "StageReplayResult",
    "replay_stage",
]


class StageReplayResult(Mapping[str, Any]):
    """Frozen stage/downstream replay verdict supporting Mapping & attrs."""

    __slots__ = ("_row", "_scope")

    def __init__(
        self, payload: Mapping[str, Any], scope: EffectiveChangeScope
    ) -> None:
        self._row: Row = freeze_row(payload)
        self._scope: EffectiveChangeScope = scope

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
    def section_kind(self) -> Literal["baseline", "candidate", "independent"]:
        """Return cross-section source stratum."""
        return self._row["section_kind"]

    @property
    def derived_run_id(self) -> str:
        """Return derived replay run ID distinct from source run ID."""
        return str(self._row["derived_run_id"])

    @property
    def derived_cell_id(self) -> str:
        """Return derived replay cell ID distinct from source cell ID."""
        return str(self._row["derived_cell_id"])

    @property
    def run_role(self) -> Literal["stage_replay", "downstream_replay"]:
        """Return contract run_role for this derived replay."""
        return self._row["run_role"]

    @property
    def unit_only(self) -> bool:
        """Return True when only a proper subset of stage units swapped."""
        return bool(self._row["unit_only"])

    @property
    def stage_complete(self) -> bool:
        """Return True iff target stage completed cleanly across all units."""
        return bool(self._row["stage_complete"])

    @property
    def new_units(self) -> int:
        """Return count of newly executed units in this replay."""
        return int(self._row["new_units"])

    @property
    def continued_units(self) -> int:
        """Return count of verified same-source continued units."""
        return int(self._row["continued_units"])

    @property
    def total_units(self) -> int:
        """Return total expected units in the replayed stage."""
        return int(self._row["total_units"])

    @property
    def local_observed(self) -> bool:
        """Return True iff local stage output was observed and verified."""
        return bool(self._row["local_observed"])

    @property
    def propagated(self) -> bool:
        """Return True iff new upstream output causally propagated."""
        return bool(self._row["propagated"])

    @property
    def propagation_status(self) -> str:
        """Return canonical downstream causal propagation status."""
        return str(self._row["propagation_status"])

    @property
    def adds_independent_sample(self) -> bool:
        """Return False; derived replays never add independent samples."""
        return bool(self._row["adds_independent_sample"])

    @property
    def independent_sample_delta(self) -> int:
        """Return 0; derived replays never increment sample count."""
        return int(self._row["independent_sample_delta"])

    @property
    def effective_scope(self) -> EffectiveChangeScope:
        """Return the embedded ``EffectiveChangeScope`` verdict."""
        return self._scope


@dataclass(frozen=True, slots=True)
class _ReplayIds:
    """Derived replay identifiers guaranteed distinct from source run."""

    replay_id: str
    derived_run_id: str
    derived_cell_id: str
    derived_stream_id: str
    run_role: Literal["stage_replay", "downstream_replay"]


@dataclass(frozen=True, slots=True)
class _PropVerdict:
    """Downstream causal propagation outcome and separated artifacts."""

    local_observed: bool
    propagated: bool
    propagation_status: str
    provenance_verified: bool
    local_artifacts: Rows
    downstream_artifacts: Rows
    reasons: tuple[str, ...]


def _mint_replay_ids(parsed: ParsedSection, context: RunContext) -> _ReplayIds:
    coords = parsed.coords
    src_run = str(parsed.payload.source_chain["source_run_id"])
    seq = context.recorder.replay_store.next_replay_seq(
        src_run, coords.section_id, stage_key=coords.target_stage_key
    )
    short = rec.hash_canonical_json(
        {
            "source_run_id": src_run,
            "section_id": coords.section_id,
            "replay_kind": coords.replay_kind,
            "target_stage_key": coords.target_stage_key,
            "target_indices": list(parsed.units.target_indices),
            "seq": seq,
        },
        "replay.derived_id",
    )[:20]
    run_role: Literal["stage_replay", "downstream_replay"] = (
        "stage_replay"
        if coords.replay_kind == "local_replay"
        else "downstream_replay"
    )
    return _ReplayIds(
        replay_id=f"replay-{short}-{seq}",
        derived_run_id=f"rpl-{short}-{seq}",
        derived_cell_id=rec.derive_scoped_id(
            "rcell", coords.cell_id, f"-{short[:12]}-{seq}"
        ),
        derived_stream_id=rec.derive_scoped_id(
            "rstream", coords.cell_id, f"-{short[:12]}-{seq}"
        ),
        run_role=run_role,
    )


def _check_artifact_propagation(
    art: Row, old_d: str, new_d: str, rules_d: str
) -> tuple[str, str] | None:
    obs_in = art.get("observed_downstream_input_digest")
    checks: tuple[tuple[bool, tuple[str, str]], ...] = (
        (
            art["unit_status"] != "succeeded",
            ("downstream_failed", "downstream_execution_failed"),
        ),
        (
            obs_in == old_d and old_d != new_d,
            ("stale_upstream_input", "downstream_read_stale_upstream_input"),
        ),
        (
            obs_in != new_d,
            ("upstream_input_mismatch", "downstream_input_digest_mismatch"),
        ),
        (
            art.get("downstream_reexecuted") is not True,
            ("not_reexecuted", "downstream_not_reexecuted"),
        ),
        (
            art.get("observed_downstream_rules_digest") != rules_d,
            ("rules_drift", "downstream_rules_mismatch"),
        ),
        (
            art.get("downstream_output_digest") is None,
            ("missing_downstream_output", "missing_downstream_output"),
        ),
    )
    return next((verdict for failed, verdict in checks if failed), None)


def _check_scope_propagation(
    scope: EffectiveChangeScope,
) -> tuple[str, str] | None:
    checks: tuple[tuple[bool, tuple[str, str]], ...] = (
        (
            scope.confounded,
            ("downstream_confounded", "downstream_confounded"),
        ),
        (
            not scope.provenance_verified,
            ("provenance_unverified", "provenance_unverified"),
        ),
        (
            not scope.reentry_complete,
            ("downstream_reentry_missed", "reentry_swap_missed"),
        ),
        (
            "target_model_not_swapped" in scope.reasons,
            ("downstream_confounded", "downstream_model_mismatch"),
        ),
    )
    return next((verdict for failed, verdict in checks if failed), None)


def _evaluate_downstream_propagation(
    ds_spec: Row, artifacts: Sequence[Row], scope: EffectiveChangeScope
) -> tuple[bool, bool, str, tuple[str, ...]]:
    if not bool(ds_spec["local_output_observed"]):
        return False, False, "local_not_observed", ("local_output_unobserved",)
    old_d = str(ds_spec["old_upstream_output_digest"])
    new_d = str(ds_spec["new_upstream_output_digest"])
    rules_d = str(ds_spec["frozen_downstream_rules_digest"])
    failure: tuple[str, str] | None = None
    if bool(ds_spec["require_distinct_upstream"]) and new_d == old_d:
        failure = ("upstream_output_unchanged", "upstream_output_unchanged")
    elif not artifacts:
        failure = ("downstream_failed", "downstream_not_executed")
    else:
        for art in artifacts:
            failure = _check_artifact_propagation(art, old_d, new_d, rules_d)
            if failure is not None:
                break
        if failure is None:
            failure = _check_scope_propagation(scope)
    if failure is not None:
        return True, False, failure[0], (failure[1],)
    return True, True, "propagated", ()


def _validate_executor_provenance(
    prov_raw: Any,
    *,
    target_stage: str,
    unit_meta: tuple[int, str],
    status: str,
) -> Row:
    u_idx, work_unit_id = unit_meta
    if prov_raw is None:
        return freeze_row(
            {
                "stage_key": target_stage,
                "unit_index": u_idx,
                "work_unit_id": work_unit_id,
                "unit_status": status,
            }
        )
    if not isinstance(prov_raw, Mapping):
        fail("invalid_type", "executor.provenance")
    mismatch = (
        prov_raw.get("stage_key") != target_stage
        or prov_raw.get("unit_index") != u_idx
        or prov_raw.get("work_unit_id") != work_unit_id
        or prov_raw.get("unit_status") != status
    )
    if mismatch:
        fail("provenance_subject_mismatch", "executor.provenance")
    return freeze_row(prov_raw)


def _extract_unit_result(
    raw: Any,
    *,
    context: RunContext,
    target_stage: str,
    unit_meta: tuple[int, str],
) -> tuple[Row, Row, int, float]:
    u_idx, work_unit_id = unit_meta
    if not isinstance(raw, Mapping):
        fail("invalid_type", "executor.result")
    if (
        raw.get("observation_mode", context.observation_mode)
        != context.observation_mode
    ):
        fail("forbidden_override", "executor.observation_mode")
    raw_add = raw.get("adds_independent_sample")
    if raw_add is not None and rec.require_bool(
        raw_add, "executor.adds_independent_sample"
    ):
        fail("replay_cannot_add_sample", "executor.result")
    status = str(raw.get("unit_status", "succeeded"))
    if status not in OBSERVATION_STATUSES:
        fail("invalid_value", "executor.unit_status")
    tool_calls = rec.require_int(
        raw.get("tool_calls", 0), "executor.tool_calls", minimum=0
    )
    raw_cost = raw.get("cost_usd", 0.0)
    cost_usd = scope_ops.require_finite_number(raw_cost, "executor.cost_usd")
    if cost_usd < 0.0:
        fail("invalid_value", "executor.cost_usd")
    prov_obs = _validate_executor_provenance(
        raw.get("provenance"),
        target_stage=target_stage,
        unit_meta=unit_meta,
        status=status,
    )
    art = freeze_row(
        {
            "unit_index": u_idx,
            "work_unit_id": work_unit_id,
            "stage_key": target_stage,
            "unit_status": status,
            "output_digest": rec.opt_token(
                raw.get("output_digest"), "sha256", "executor.output_digest"
            ),
            "bound_model": rec.opt_token(
                raw.get("bound_model"), "id", "executor.bound_model"
            ),
            "tool_calls": tool_calls,
            "cost_usd": cost_usd,
            "observed_downstream_input_digest": rec.opt_token(
                raw.get("observed_downstream_input_digest"),
                "sha256",
                "executor.observed_downstream_input_digest",
            ),
            "observed_downstream_rules_digest": rec.opt_token(
                raw.get("observed_downstream_rules_digest"),
                "sha256",
                "executor.observed_downstream_rules_digest",
            ),
            "downstream_reexecuted": raw.get("downstream_reexecuted"),
            "downstream_output_digest": rec.opt_token(
                raw.get("downstream_output_digest"),
                "sha256",
                "executor.downstream_output_digest",
            ),
        }
    )
    return art, prov_obs, tool_calls, cost_usd


def _build_unit_payload(
    parsed: ParsedSection, ids: _ReplayIds, in_row: Row
) -> Row:
    coords, units, pl = parsed.coords, parsed.units, parsed.payload
    return freeze_row(
        {
            "replay_id": ids.replay_id,
            "replay_kind": coords.replay_kind,
            "run_role": ids.run_role,
            "derived_run_id": ids.derived_run_id,
            "derived_cell_id": ids.derived_cell_id,
            "source_run_id": pl.source_chain["source_run_id"],
            "section_id": coords.section_id,
            "section_kind": coords.section_kind,
            "section_digest": coords.section_digest,
            "cell_id": coords.cell_id,
            "target_stage_key": coords.target_stage_key,
            "unit_index": int(in_row["unit_index"]),
            "work_unit_id": in_row["work_unit_id"],
            "role": in_row["role"],
            "input_digest": in_row["input_digest"],
            "ordered_inputs": units.ordered_inputs,
            "bindings": pl.bindings,
            "downstream_spec": pl.downstream_spec,
        }
    )


async def _run_one_unit(
    parsed: ParsedSection,
    exec_ctx: rec.CellExec,
    ids: _ReplayIds,
    in_row: Row,
    context: RunContext,
) -> tuple[Row, Row, Row]:
    store, budget = context.recorder.replay_store, parsed.budget
    store.reserve_replay_unit(
        budget.budget_id,
        budget.caps,
        stage_key=parsed.coords.target_stage_key,
    )
    with cell_scope(
        context,
        cell=exec_ctx.cell,
        stage_input_digest=parsed.coords.section_digest,
        intervention_bindings=parsed.payload.bindings,
    ):
        raw = await context.executor(
            _build_unit_payload(parsed, ids, in_row), context
        )
    art, prov_obs, tools, cost = _extract_unit_result(
        raw,
        context=context,
        target_stage=parsed.coords.target_stage_key,
        unit_meta=(int(in_row["unit_index"]), str(in_row["work_unit_id"])),
    )
    snap = store.debit_replay_tools(
        budget.budget_id, budget.caps, tool_calls=tools, cost_usd=cost
    )
    return art, prov_obs, snap


async def _execute_replay_units(
    parsed: ParsedSection,
    exec_ctx: rec.CellExec,
    ids: _ReplayIds,
    context: RunContext,
) -> tuple[list[Row], list[Row], Row]:
    store, budget = context.recorder.replay_store, parsed.budget
    budget_snap = store.budget_snapshot(budget.budget_id, budget.caps)
    artifacts: list[Row] = []
    unit_obs: list[Row] = []
    by_idx = {int(i["unit_index"]): i for i in parsed.units.ordered_inputs}
    for u_idx in parsed.units.target_indices:
        art, prov_obs, budget_snap = await _run_one_unit(
            parsed, exec_ctx, ids, by_idx[u_idx], context
        )
        artifacts.append(art)
        unit_obs.append(prov_obs)
    return artifacts, unit_obs, budget_snap


def _build_prop_verdict(
    parsed: ParsedSection,
    artifacts: Sequence[Row],
    scope: EffectiveChangeScope,
) -> _PropVerdict:
    if parsed.coords.replay_kind == "downstream_replay":
        assert parsed.payload.downstream_spec is not None
        loc_obs, prop, status, reasons = _evaluate_downstream_propagation(
            parsed.payload.downstream_spec, artifacts, scope
        )
        return _PropVerdict(
            local_observed=loc_obs,
            propagated=prop,
            propagation_status=status,
            provenance_verified=scope.provenance_verified,
            local_artifacts=(),
            downstream_artifacts=tuple(artifacts),
            reasons=reasons,
        )
    loc_obs = (
        bool(artifacts)
        and all(a["output_digest"] is not None for a in artifacts)
    ) or (not artifacts and bool(parsed.units.continued_units))
    return _PropVerdict(
        local_observed=loc_obs,
        propagated=False,
        propagation_status="not_applicable_local",
        provenance_verified=scope.provenance_verified,
        local_artifacts=tuple(artifacts),
        downstream_artifacts=(),
        reasons=(),
    )


async def replay_stage(section: Row, context: RunContext) -> StageReplayResult:
    """Replay a stage or downstream section under derived identity & budget."""
    parsed, exec_ctx = parse_replay_section(section, context)
    coords, units, pl = parsed.coords, parsed.units, parsed.payload
    context.recorder.replay_store.check_writable(coords.target_stage_key)
    ids = _mint_replay_ids(parsed, context)
    artifacts, unit_obs, budget_snap = await _execute_replay_units(
        parsed, exec_ctx, ids, context
    )
    eval_payload: dict[str, Any] = {
        "expected_units": {coords.target_stage_key: units.expected_indices},
        "observations": (*unit_obs, *pl.reentry_obs, *pl.non_target_obs),
        "continued_units": units.continued_units,
    }
    if coords.replay_kind == "downstream_replay":
        eval_payload["downstream_stage_key"] = coords.target_stage_key
    scope = evaluate_effective_change_scope(
        pl.bindings, freeze_row(eval_payload)
    )
    verdict = _build_prop_verdict(parsed, artifacts, scope)
    record_payload: dict[str, Any] = {
        "replay_id": ids.replay_id,
        "replay_kind": coords.replay_kind,
        "section_id": coords.section_id,
        "section_kind": coords.section_kind,
        "section_digest": coords.section_digest,
        "cell_id": coords.cell_id,
        "derived_run_id": ids.derived_run_id,
        "derived_cell_id": ids.derived_cell_id,
        "derived_stream_id": ids.derived_stream_id,
        "source_run_id": str(pl.source_chain["source_run_id"]),
        "source_cell_id": pl.source_chain["source_cell_id"],
        "run_role": ids.run_role,
        "target_stage_key": coords.target_stage_key,
        "unit_only": scope.unit_only,
        "stage_complete": scope.stage_complete,
        "new_units": len(artifacts),
        "continued_units": len(units.continued_units),
        "total_units": len(units.expected_indices),
        "local_observed": verdict.local_observed,
        "propagated": verdict.propagated,
        "propagation_status": verdict.propagation_status,
        "adds_independent_sample": False,
        "independent_sample_delta": 0,
        "artifact_bucket": coords.replay_kind,
        "local_artifacts": verdict.local_artifacts,
        "downstream_artifacts": verdict.downstream_artifacts,
        "replay_budget": budget_snap,
        "effective_scope": scope.to_row(),
        "provenance_verified": verdict.provenance_verified,
        "reasons": tuple(sorted(set((*scope.reasons, *verdict.reasons)))),
    }
    context.recorder.replay_store.record_replay(freeze_row(record_payload))
    return StageReplayResult(record_payload, scope)
