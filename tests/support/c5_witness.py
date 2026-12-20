# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic helpers, pack builders, and fault wrappers for witness tests."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from mcp_server_phytomni.contracts.bot_run_config import (
    SCHEMA_VERSION,
    Pack,
    Row,
    freeze_row,
)
from mcp_server_phytomni.contracts.run_batch import validate_batch
from mcp_server_phytomni.contracts.run_digests import (
    effective_config_digest,
    run_receipt_digest,
    stage_section_digest,
)
from mcp_server_phytomni.experiments import (
    CellVerification,
    Dispatcher,
    ExecutionFailedError,
    ExperimentError,
    InMemoryWitnessCustodian,
    Recorder,
    SealOptions,
    budget_summary,
    configure_budget,
    dispatch,
    extract_exporter_reference,
    open_workspace,
    reconcile_pack_with_witness,
    seal_batch,
)
from tests.support.c5_budget import (
    LATER_TS_1,
    REQ_SHA_A,
    REQ_SHA_B,
    make_attempt,
    make_policy,
    setup_authority,
)
from tests.support.c5_cases import (
    SYNTH_CONTRACT_MANIFEST_SHA256,
    SYNTH_OBSERVATION_ID,
    SYNTH_PLAN_DIGEST,
    SYNTH_PRODUCER_SHA,
    load_sealed_pack,
)
from tests.support.c5_workspace import EXP_ID, NOW_TS

__all__ = [
    "BATCH_ID",
    "CUTOFF_TS",
    "EXPORTED_TS",
    "PRODUCER_ID",
    "SECRET_WITNESS_CANARY",
    "ActiveCellSpec",
    "FaultyWitnessObserver",
    "PackBuildSpec",
    "build_omission_pack",
    "configure_policies",
    "make_async_ok",
    "make_cutoff",
    "make_dispatch_attempt",
    "make_stream_key",
    "make_witness_plan",
    "run_omission_dispatches",
    "run_unknown_cell_scenario",
    "sample_direct_dispatch",
]

BATCH_ID = "batch-wit-1"
PRODUCER_ID = "bot-dispatch-1"
CUTOFF_TS = "2026-12-19T12:30:00.000Z"
EXPORTED_TS = "2026-12-19T12:31:00.000Z"
SECRET_WITNESS_CANARY = "SECRET_WITNESS_INTERNAL_TOKEN_5519"
_PROJECTION_DIGEST = "2" * 64
_GOAL_DIGEST = "4" * 64
_INPUT_DIGEST = "5" * 64
_OUT_DIGEST = "6" * 64


class ActiveCellSpec(NamedTuple):
    """Parameters for building one synthetic C5 cell in a test pack."""

    cell_id: str
    scenario_id: str
    stream_id: str
    dispatch_id: str
    succeeded: bool
    include_stream: bool
    unknown: bool = False
    call_id: str = "call-1"


class PackBuildSpec(NamedTuple):
    """Parameters for ``build_omission_pack``."""

    witness_ref: str
    witness_manifest_sha256: str
    omit_s1: bool = False
    dispatch_ids: tuple[str, str] = ("d1", "d2")
    unknown_cell: tuple[str, str, str] | None = None
    zero_only_cell: tuple[str, str] | None = None


def make_witness_plan(
    cell_ids: Sequence[str] = ("cell-1", "cell-2", "cell-zero"),
) -> Row:
    """Build a frozen C5 workspace plan covering ``cell_ids``."""
    cells = [
        {
            "cell_id": cid,
            "scenario_id": f"sc-{idx + 1}",
            "replicate_id": "rep-1",
            "arm_id": "arm-a",
        }
        for idx, cid in enumerate(cell_ids)
    ]
    return freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": EXP_ID,
            "plan_digest": SYNTH_PLAN_DIGEST,
            "projection_digest": _PROJECTION_DIGEST,
            "batch_id": BATCH_ID,
            "executor_repo": "bot",
            "scope_mode": "formal",
            "assigned_cells": cells,
        }
    )


def make_stream_key(
    stream_id: str,
    cell_id: str = "cell-1",
    *,
    metering_boundary: str = "direct_http",
    producer_id: str = PRODUCER_ID,
    **overrides: Any,
) -> Row:
    """Build a frozen stream registration key for ``register_stream``."""
    return freeze_row(
        {
            "experiment_id": EXP_ID,
            "batch_id": BATCH_ID,
            "cell_id": cell_id,
            "producer_id": producer_id,
            "stream_id": stream_id,
            "metering_boundary": metering_boundary,
            **overrides,
        }
    )


def make_dispatch_attempt(
    call_id: str,
    *,
    cell_id: str = "cell-1",
    stream_id: str = "s1",
    metering_boundary: str = "direct_http",
    **overrides: Any,
) -> Row:
    """Build a frozen attempt payload accepted by ``dispatch``."""
    base = dict(make_attempt(call_id, cell_id=cell_id))
    base.update(
        batch_id=BATCH_ID,
        producer_id=PRODUCER_ID,
        stream_id=stream_id,
        metering_boundary=metering_boundary,
        **overrides,
    )
    return freeze_row(base)


def make_cutoff(**overrides: Any) -> Row:
    """Build a frozen cutoff request for ``close_boundary``."""
    return freeze_row(
        {
            "experiment_id": EXP_ID,
            "batch_id": BATCH_ID,
            "observation_id": SYNTH_OBSERVATION_ID,
            "cutoff_ts": CUTOFF_TS,
            **overrides,
        }
    )


def sample_direct_dispatch(**overrides: Any) -> Row:
    """Build one complete frozen dispatch record for direct witness tests."""
    return freeze_row(
        {
            "experiment_id": EXP_ID,
            "batch_id": BATCH_ID,
            "cell_id": "cell-1",
            "turn_id": "turn-1",
            "turn_seq": 1,
            "producer_id": PRODUCER_ID,
            "stream_id": "s1",
            "call_id": "call-dup",
            "attempt_no": 1,
            "dispatch_id": "disp-dup-1",
            "permit_id": "perm-dup-1",
            "generation": 1,
            "halt_version": 0,
            "holder_ref": "holder-1",
            "process_identity": "proc-1",
            "metering_boundary": "direct_http",
            "call_category": "retrieval",
            "counts_against_tool_budget": True,
            "dispatch_confirmation": "confirmed_sent",
            "outcome": "succeeded",
            "settlement_state": "settled_consumed",
            "request_digest": REQ_SHA_B,
            "recorded_ts": NOW_TS,
            "settled_ts": LATER_TS_1,
            **overrides,
        }
    )


class FaultyWitnessObserver:
    """Wrapper injecting observer faults on an independent witness."""

    def __init__(
        self,
        inner: InMemoryWitnessCustodian,
        *,
        fail_verify: Exception | None = None,
        fail_pre_send: Exception | None = None,
        fail_post_send: Exception | None = None,
    ) -> None:
        self._inner = inner
        self._fail_verify = fail_verify
        self._fail_pre = fail_pre_send
        self._fail_post = fail_post_send

    def verify_stream_registered(self, key: Row) -> Row:
        """Fail on verify when configured, else delegate to inner."""
        if self._fail_verify is not None:
            raise self._fail_verify
        return self._inner.verify_stream_registered(key)

    def record_send_intent(self, intent: Row) -> Row:
        """Fail before send when configured, else delegate to inner."""
        if self._fail_pre is not None:
            self._inner.mark_observer_fault(str(intent["cell_id"]))
            raise self._fail_pre
        return self._inner.record_send_intent(intent)

    def record_send_outcome(self, outcome: Row) -> Row:
        """Fail after send when configured, else delegate to inner."""
        if self._fail_post is not None:
            self._inner.mark_observer_fault()
            raise self._fail_post
        return self._inner.record_send_outcome(outcome)

    def mark_observer_fault(self, cell_id: str | None = None) -> None:
        """Record an observer fault on the inner custodian."""
        self._inner.mark_observer_fault(cell_id)


def _usage_row(*, charged: int, pending: int = 0) -> dict[str, Any]:
    return {
        "tool_attempts_charged": charged,
        "tool_attempts_pending": pending,
        "model_calls": 0,
        "prompt_tokens": None,
        "completion_tokens": None,
        "cost_usd": None,
        "duration_ms": 10,
        "has_unknown_usage": True,
    }


def _rerank_na() -> dict[str, Any]:
    return {
        "applicable": False,
        "policy": None,
        "raw_status": None,
        "effective": None,
        "degraded_reason": None,
    }


def _cell_status(
    spec: ActiveCellSpec,
) -> tuple[str, str, str | None, str | None]:
    st_val = (
        "succeeded"
        if spec.succeeded
        else ("unknown" if spec.unknown else "failed")
    )
    prog = "awaiting_reconciliation" if spec.unknown else "terminal"
    term = None if spec.unknown else st_val
    stop_r = (
        None
        if spec.succeeded
        else ("send_timeout_unknown" if spec.unknown else "upstream_503")
    )
    return st_val, prog, term, stop_r


def _build_scenario_turn(
    spec: ActiveCellSpec, usage: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    _st_val, prog, term, stop_r = _cell_status(spec)
    base = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXP_ID,
        "cell_id": spec.cell_id,
    }
    bp = {
        "turn_tool_cap": 2,
        "scenario_tool_cap": 3,
        "max_turns": 3,
        "unit": "actual_outbound_attempt",
    }
    sc = {
        **base,
        "scenario_id": spec.scenario_id,
        "question_id": f"q-{spec.scenario_id}",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "input_source_stratum": "independent",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "initial_goal_id": f"goal-{spec.scenario_id}",
        "initial_goal_digest": _GOAL_DIGEST,
        "script_digest": None,
        "budget_policy": bp,
        "progress_state": prog,
        "terminal_status": term,
        "stop_or_unrun_reason": stop_r,
        "usage": usage,
        "budget_violation": False,
        "shared_evidence_refs": [],
    }
    turn = {
        **base,
        "turn_id": f"turn-{spec.cell_id}",
        "turn_seq": 1,
        "prior_turn_id": None,
        "goal_id": f"goal-{spec.scenario_id}",
        "prior_goal_id": None,
        "script_node_id": None,
        "history_digest": hashlib.sha256(b"[]").hexdigest(),
        "input_digest": _INPUT_DIGEST,
        "supplement_count": 0,
        "latest_input_digest": _INPUT_DIGEST,
        "entry_mode": "direct_agent",
        "candidate_set_digest": None,
        "candidate_count": None,
        "c8_intent_ref": None,
        "selected_agent": "knowledge",
        "params_valid": True,
        "dispatched": True,
        "no_run_reason": None,
        "turn_budget_cap": 2,
        "turn_usage": usage,
        "delivered_run_id": f"run-{spec.cell_id}",
        "delivered_output_revision": 1 if spec.succeeded else None,
        "delivered_output_digest": _OUT_DIGEST if spec.succeeded else None,
    }
    return sc, turn


def _build_stage_unit(
    spec: ActiveCellSpec,
) -> tuple[dict[str, Any], dict[str, Any]]:
    st_val = _cell_status(spec)[0]
    cid = spec.cell_id
    common = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXP_ID,
        "cell_id": cid,
        "turn_id": f"turn-{cid}",
        "turn_seq": 1,
        "business_attempt_no": 1,
        "run_id": f"run-{cid}",
        "stage_id": f"stage-{cid}",
        "stage_order": 0,
        "stage_entry_seq": 1,
    }
    stage = {
        **common,
        "stage_key": "retrieve",
        "upstream_input_source": "initial_turn",
        "upstream_section_digest": stage_section_digest(
            "initial_turn", (_INPUT_DIGEST,)
        ),
        "prompt_templates": None,
        "prompt_digest": None,
        "tool_permissions": ["retrieval"],
        "network_access": "none",
        "network_allowlist_digest": None,
        "retry_policy": {"max_attempts": 1, "backoff": "none"},
        "cache_policy": "isolated-v1",
        "dedup_policy": "isolated-v1",
        "cache_identity": f"cache-{cid}",
        "dedup_identity": f"dedup-{cid}",
        "retrieval_policy": None,
        "internal_rerank_policy": None,
        "external_rerank_policy": None,
        "non_target_service_config_digest": None,
        "stage_input_digest": _INPUT_DIGEST,
        "stage_output_digest": _OUT_DIGEST if spec.succeeded else None,
        "evidence_digest": None,
        "evidence_access_digest": None,
        "expected_unit_ids": [f"unit-{cid}"],
        "expected_units_ref": None,
        "stage_status": st_val,
        "aggregation_status": (
            "complete"
            if spec.succeeded
            else ("unknown" if spec.unknown else "failed")
        ),
        "missing_evidence_reasons": [],
    }
    unit = {
        **common,
        "work_unit_id": f"unit-{cid}",
        "unit_index": 0,
        "unit_status": st_val,
        "selected_output_status": "unit_output" if spec.succeeded else "none",
        "substitution_source_unit_id": None,
        "substitution_reason": None,
        "material_digest": _OUT_DIGEST if spec.succeeded else None,
        "material_ref": f"mat-{cid}" if spec.succeeded else None,
        "checkpoint_ref": f"ckpt-{cid}" if spec.succeeded else None,
        "missing_evidence_reasons": [],
    }
    return stage, unit


def _build_attempt_event(
    spec: ActiveCellSpec, usage: dict[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not spec.include_stream:
        return [], []
    st_val, _prog, _term, stop_r = _cell_status(spec)
    cid = spec.cell_id
    attempt = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXP_ID,
        "cell_id": cid,
        "turn_id": f"turn-{cid}",
        "turn_seq": 1,
        "business_attempt_no": 1,
        "run_id": f"run-{cid}",
        "stage_id": f"stage-{cid}",
        "stage_order": 0,
        "stage_entry_seq": 1,
        "work_unit_id": f"unit-{cid}",
        "unit_index": 0,
        "role_key": "retriever",
        "call_id": spec.call_id,
        "attempt_no": 1,
        "dispatch_id": spec.dispatch_id,
        "parent_call_id": None,
        "call_category": "retrieval",
        "counts_against_tool_budget": True,
        "dispatch_confirmation": (
            "send_unknown" if spec.unknown else "confirmed_sent"
        ),
        "request_digest": REQ_SHA_A if cid == "cell-1" else REQ_SHA_B,
        "response_digest": _OUT_DIGEST if spec.succeeded else None,
        "requested_model": None,
        "bound_model": None,
        "reported_model": None,
        "deployment_verified_version": None,
        "deployment_evidence_digest": None,
        "model_fallback_reason": None,
        "seed_sent": None,
        "seed_verification": "not_applicable",
        "retrieval_mode": "hybrid",
        "retrieval_scope_digest": None,
        "internal_rerank": _rerank_na(),
        "external_rerank": _rerank_na(),
        "generation_params": None,
        "policy_deviation_codes": [],
        "service_version": None,
        "data_snapshot_version": None,
        "usage": usage,
        "started_ts": NOW_TS,
        "finished_ts": LATER_TS_1,
        "outcome": st_val,
        "error_code": stop_r,
        "missing_evidence_reasons": [],
    }
    ev = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXP_ID,
        "cell_id": cid,
        "subject_kind": "attempt",
        "subject_id": spec.dispatch_id,
        "run_id": f"run-{cid}",
        "role_key": "retriever",
        "producer_id": PRODUCER_ID,
        "stream_id": spec.stream_id,
        "seq": 1,
        "event_id": f"evt-{cid}-1",
        "event_ts": NOW_TS,
        "recorded_ts": LATER_TS_1,
        "causal_refs": [],
        "event_type": (
            "budget_reserved" if spec.unknown else "dispatch_confirmed"
        ),
        "reason_code": stop_r,
        "dispatch_id": spec.dispatch_id,
        "supplement_seq": None,
        "updated_input_digest": None,
        "cache_source_scope": None,
        "count_delta": None,
        "evidence_ref": None,
    }
    return [attempt], [ev]


def _build_run_row(
    spec: ActiveCellSpec,
    budget_policy: Mapping[str, Any],
    usage: Mapping[str, Any],
    children: tuple[dict[str, Any], ...],
) -> dict[str, Any]:
    st_val, prog, _term, _stop = _cell_status(spec)
    run_id = f"run-{spec.cell_id}"
    run: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXP_ID,
        "cell_id": spec.cell_id,
        "turn_id": f"turn-{spec.cell_id}",
        "turn_seq": 1,
        "run_id": run_id,
        "run_role": "primary",
        "business_attempt_no": 1,
        "prior_run_id": None,
        "bot_run_id": f"bot-{run_id}",
        "submission_id": None,
        "origin": "standalone",
        "requested_config": "cfg-wit-v1",
        "workflow_profile": "knowledge-v1",
        "workflow_version": "wf-1",
        "evidence_mode": "matched_retrieval_autonomous",
        "budget_policy": dict(budget_policy),
        "randomness_protocol": "natural_random",
        "seed_requested": None,
        "observation_mode": "synthetic",
        "progress_state": prog,
        "run_status": st_val,
        "output_ref": f"out-{run_id}" if spec.succeeded else None,
        "output_revision": 1 if spec.succeeded else None,
        "output_digest": _OUT_DIGEST if spec.succeeded else None,
        "usage": dict(usage),
        "missing_evidence_reasons": [],
        "non_attributable_reasons": [],
        "input_digest": _INPUT_DIGEST,
    }
    run["effective_config_digest"] = effective_config_digest(run, children)
    run["run_receipt_digest"] = run_receipt_digest(run, children)
    return run


def _append_active_cell(rec: Recorder, spec: ActiveCellSpec) -> None:
    usage = _usage_row(
        charged=int(spec.include_stream and not spec.unknown),
        pending=int(spec.include_stream and spec.unknown),
    )
    sc, turn = _build_scenario_turn(spec, usage)
    stage, unit = _build_stage_unit(spec)
    attempts, events = _build_attempt_event(spec, usage)
    run = _build_run_row(
        spec, sc["budget_policy"], usage, (stage, unit, *attempts, *events)
    )
    facts: list[tuple[str, Mapping[str, Any]]] = [
        ("scenarios", sc),
        ("turns", turn),
        ("runs", run),
        ("stages", stage),
        ("work_units", unit),
        *[("attempts", a) for a in attempts],
        *[("events", e) for e in events],
    ]
    streams = (
        ((spec.cell_id, PRODUCER_ID, spec.stream_id),)
        if spec.include_stream
        else ()
    )
    rec.append_all(facts, streams=streams)


def _append_zero_cell(rec: Recorder, cell_id: str, stream_id: str) -> None:
    sc = {
        "schema_version": SCHEMA_VERSION,
        "experiment_id": EXP_ID,
        "cell_id": cell_id,
        "scenario_id": "sc-zero",
        "question_id": "q-zero",
        "replicate_id": "rep-1",
        "arm_id": "arm-a",
        "input_source_stratum": "independent",
        "execution_mode": "controlled_experiment",
        "entry_mode": "direct_agent",
        "initial_goal_id": "goal-zero",
        "initial_goal_digest": _GOAL_DIGEST,
        "script_digest": None,
        "budget_policy": {
            "turn_tool_cap": 0,
            "scenario_tool_cap": 0,
            "max_turns": 1,
            "unit": "actual_outbound_attempt",
        },
        "progress_state": "not_run",
        "terminal_status": None,
        "stop_or_unrun_reason": "zero_budget_no_send",
        "usage": _usage_row(charged=0),
        "budget_violation": False,
        "shared_evidence_refs": [],
    }
    rec.append_all(
        (("scenarios", sc),), streams=((cell_id, PRODUCER_ID, stream_id),)
    )


def build_omission_pack(dest: Path, spec: PackBuildSpec) -> Pack:
    """Seal a self-consistent C5 pack with optional failed-stream omission."""
    rec = Recorder()
    if spec.zero_only_cell is not None:
        z_cid, z_sid = spec.zero_only_cell
        _append_zero_cell(rec, z_cid, z_sid)
        assigned_ids = [z_cid]
    elif spec.unknown_cell is not None:
        u_cid, u_sid, u_did = spec.unknown_cell
        _append_active_cell(
            rec,
            ActiveCellSpec(
                u_cid, "sc-unk", u_sid, u_did, False, True, True, "call-unk"
            ),
        )
        assigned_ids = [u_cid]
    else:
        _append_active_cell(
            rec,
            ActiveCellSpec(
                "cell-1",
                "sc-1",
                "s1",
                spec.dispatch_ids[0],
                False,
                not spec.omit_s1,
                False,
                "call-1",
            ),
        )
        _append_active_cell(
            rec,
            ActiveCellSpec(
                "cell-2",
                "sc-2",
                "s2",
                spec.dispatch_ids[1],
                True,
                True,
                False,
                "call-2",
            ),
        )
        _append_zero_cell(rec, "cell-zero", "s-zero")
        assigned_ids = ["cell-1", "cell-2", "cell-zero"]

    snap = rec.snapshot(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        plan_digest=SYNTH_PLAN_DIGEST,
        projection_digest=_PROJECTION_DIGEST,
        assigned_cell_ids=assigned_ids,
    )
    opts: SealOptions = {
        "witness_ref": spec.witness_ref,
        "witness_manifest_sha256": spec.witness_manifest_sha256,
        "contract_manifest_sha256": SYNTH_CONTRACT_MANIFEST_SHA256,
        "producer_commit": SYNTH_PRODUCER_SHA,
        "observation_id": SYNTH_OBSERVATION_ID,
        "cutoff_ts": CUTOFF_TS,
        "exported_ts": EXPORTED_TS,
    }
    seal_batch(snap, dest, **opts)
    pack, raw_files, _manifest_bytes = load_sealed_pack(dest)
    assigned_rows = tuple(freeze_row({"cell_id": cid}) for cid in assigned_ids)
    validate_batch(pack, assigned_rows, raw_files=raw_files)
    return pack


def configure_policies(ws: Any, cell_ids: Sequence[str]) -> None:
    """Configure uniform dual-budget policies on ``ws`` for ``cell_ids``."""
    for cid in cell_ids:
        cap = 0 if cid == "cell-zero" else 2
        sc_cap = 0 if cid == "cell-zero" else 3
        configure_budget(
            ws,
            make_policy(
                cell_id=cid, turn_tool_cap=cap, scenario_tool_cap=sc_cap
            ),
        )


def make_async_ok(value: str = "ok") -> Callable[[], Awaitable[str]]:
    """Return an async send callable that resolves to ``value``."""

    async def _send() -> str:
        return value

    return _send


async def run_omission_dispatches(
    ws_dir: Path, witness: InMemoryWitnessCustodian
) -> None:
    """Run failed d1 on s1 and succeeded d2 on s2, leaving cell-zero idle."""
    plan = make_witness_plan(("cell-1", "cell-2", "cell-zero"))
    _reg, grant, scope = setup_authority()
    with open_workspace(ws_dir, plan, authority=(grant, scope)) as ws:
        configure_policies(ws, ("cell-1", "cell-2", "cell-zero"))
        dispatcher = Dispatcher(workspace=ws, witness=witness)

        async def _send_fail() -> str:
            raise ExecutionFailedError(
                "upstream_503", dispatch_confirmation="confirmed_sent"
            )

        with pytest.raises(ExecutionFailedError) as fail_exc:
            await asyncio.wait_for(
                dispatcher.dispatch(
                    make_dispatch_attempt(
                        "call-1", cell_id="cell-1", stream_id="s1"
                    ),
                    _send_fail,
                ),
                timeout=5.0,
            )
        assert fail_exc.value.error_code == "upstream_503"
        assert fail_exc.value.dispatch_confirmation == "confirmed_sent"

        out = await asyncio.wait_for(
            dispatcher.dispatch(
                make_dispatch_attempt(
                    "call-2",
                    cell_id="cell-2",
                    stream_id="s2",
                    request_digest=REQ_SHA_B,
                ),
                make_async_ok("ok-2"),
            ),
            timeout=5.0,
        )
        assert out == "ok-2"


async def run_unknown_cell_scenario(root: Path) -> CellVerification:
    """Run one timeout-unknown cell and return its witness cell verdict."""
    unk_plan = make_witness_plan(("cell-unknown",))
    _reg, grant, scope = setup_authority()
    unk_witness = InMemoryWitnessCustodian(
        experiment_id=EXP_ID,
        batch_id=BATCH_ID,
        witness_ref="wit-batch-unk",
        assigned_cell_ids=("cell-unknown",),
        initial_streams=(make_stream_key("s-unk", "cell-unknown"),),
    )
    with open_workspace(
        root / "ws-unk", unk_plan, authority=(grant, scope)
    ) as ws_unk:
        configure_budget(ws_unk, make_policy(cell_id="cell-unknown"))

        async def _send_timeout() -> str:
            raise TimeoutError(f"upstream hung {SECRET_WITNESS_CANARY}")

        with pytest.raises(ExperimentError) as unk_exc:
            await asyncio.wait_for(
                dispatch(
                    make_dispatch_attempt(
                        "call-unk", cell_id="cell-unknown", stream_id="s-unk"
                    ),
                    _send_timeout,
                    workspace=ws_unk,
                    witness=unk_witness,
                ),
                timeout=5.0,
            )
        assert (unk_exc.value.code, unk_exc.value.path) == (
            "send_timeout_unknown",
            "dispatch.send",
        )
        assert SECRET_WITNESS_CANARY not in str(unk_exc.value)
        assert budget_summary(ws_unk, "cell-unknown")["cell_halted"] is True

    unk_receipt = unk_witness.close_boundary(make_cutoff())
    unk_ref = extract_exporter_reference(unk_receipt)
    unk_pack = build_omission_pack(
        root / "pack-unk",
        PackBuildSpec(
            witness_ref=str(unk_ref["witness_ref"]),
            witness_manifest_sha256=str(unk_ref["witness_manifest_sha256"]),
            unknown_cell=("cell-unknown", "s-unk", "d-unk"),
        ),
    )
    return reconcile_pack_with_witness(unk_pack, unk_receipt).cells[
        "cell-unknown"
    ]
