# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Synthetic Bot-side C5 pilot fixtures, clock, and independent witness."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    SCHEMA_VERSION,
    Pack,
    Row,
    freeze_row,
    parse_jsonl_records,
    parse_record,
    thaw_row,
)
from mcp_server_phytomni.contracts.canonical_json import (
    canonical_json_bytes,
    canonical_sha256,
)
from mcp_server_phytomni.contracts.run_digests import assigned_cell_set_digest
from mcp_server_phytomni.experiments.export import build_pack
from mcp_server_phytomni.experiments.recording import RunContext

__all__ = [
    "SECRET_PROMPT_CANARY",
    "SYNTH_CONTRACT_MANIFEST_SHA256",
    "SYNTH_DEF_SHA",
    "SYNTH_OBSERVATION_ID",
    "SYNTH_PLAN_DIGEST",
    "SYNTH_PLAN_SHA",
    "SYNTH_PRODUCER_SHA",
    "SYNTH_READER_SHA",
    "FixedClock",
    "InMemoryWitnessSink",
    "PilotExecutorStub",
    "PilotSummary",
    "build_projection_bundle",
    "expected_synth_shas",
    "load_sealed_pack",
    "make_allowed_profiles",
    "make_alternate_projection_pair",
    "make_bad_outcome_cases",
    "make_budget_policy",
    "make_minimal_profiles",
    "make_not_run_scenario",
    "make_prompt_resolver",
    "make_single_turn_projection",
    "make_tampered_projection_docs",
    "make_trust_rejection_cases",
    "make_unconfirmed_overrides",
]

SECRET_PROMPT_CANARY = "SECRET_PROMPT_CANARY_8842"
SYNTH_DEF_SHA = "a" * 40
SYNTH_PLAN_SHA = "b" * 40
SYNTH_PRODUCER_SHA = "c" * 40
SYNTH_READER_SHA = "d" * 40
SYNTH_CONTRACT_MANIFEST_SHA256 = "e" * 64
SYNTH_PLAN_DIGEST = "1" * 64
SYNTH_OBSERVATION_ID = "obs-pilot-001"
_START_UTC = datetime(2026, 12, 19, 10, 0, 0, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class PilotSummary:
    """Compact summary of a single-turn C5 pilot batch execution."""

    cells: int
    failed: int
    modes: frozenset[str]
    observed_runs: int
    files: int
    prompt_leaks: int


class FixedClock:
    """Deterministic UTC millisecond clock advancing by one second per tick."""

    def __init__(self, start: datetime = _START_UTC) -> None:
        self._current = start

    def __call__(self) -> str:
        ts = self._current.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        self._current += timedelta(seconds=1)
        return ts

    def current(self) -> str:
        """Return the next timestamp without advancing the clock."""
        return self._current.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class InMemoryWitnessSink:
    """Independent sending-boundary witness writing outside the C5 batch."""

    def __init__(
        self,
        witness_dir: Path,
        *,
        witness_ref: str = "wit-pilot-batch-1",
    ) -> None:
        self._witness_dir = witness_dir
        self._witness_ref = witness_ref
        self._streams: dict[tuple[str, str, str], int] = {}
        self._dispatches: list[Row] = []

    @property
    def dispatches(self) -> tuple[Row, ...]:
        """Return immutable observed dispatch facts."""
        return tuple(self._dispatches)

    @property
    def streams(self) -> tuple[Row, ...]:
        """Return sorted immutable stream directory rows."""
        return tuple(
            freeze_row(
                {
                    "cell_id": cid,
                    "producer_id": pid,
                    "stream_id": sid,
                    "last_seq": last_seq,
                }
            )
            for (cid, pid, sid), last_seq in sorted(self._streams.items())
        )

    def register_stream(self, stream: Row) -> None:
        """Register or advance a stream watermark at the witness boundary."""
        key = (
            str(stream["cell_id"]),
            str(stream["producer_id"]),
            str(stream["stream_id"]),
        )
        seq = int(stream["last_seq"])
        prev = self._streams.get(key, 0)
        self._streams[key] = max(prev, seq)

    def record_dispatch(self, dispatch: Row) -> None:
        """Record one outbound send attempt at the independent boundary."""
        self._dispatches.append(freeze_row(dispatch))

    def close_boundary(self, cutoff: Row) -> Row:
        """Persist streams, sends, and witness manifest outside C5 delivery."""
        self._witness_dir.mkdir(parents=True, exist_ok=True)
        stream_rows = [thaw_row(row) for row in self.streams]
        streams_bytes = canonical_json_bytes(stream_rows) + b"\n"
        (self._witness_dir / "streams.json").write_bytes(streams_bytes)

        sends_lines = [
            canonical_json_bytes(thaw_row(row)) + b"\n"
            for row in self._dispatches
        ]
        (self._witness_dir / "sends.jsonl").write_bytes(b"".join(sends_lines))

        witness_doc = {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": str(cutoff["experiment_id"]),
            "batch_id": str(cutoff["batch_id"]),
            "witness_ref": self._witness_ref,
            "observed_dispatches": sorted(
                str(row["dispatch_id"]) for row in self._dispatches
            ),
            "stream_directory": stream_rows,
        }
        witness_bytes = canonical_json_bytes(witness_doc) + b"\n"
        (self._witness_dir / "witness.json").write_bytes(witness_bytes)
        witness_sha = hashlib.sha256(witness_bytes).hexdigest()
        return freeze_row(
            {
                "witness_ref": self._witness_ref,
                "witness_manifest_sha256": witness_sha,
            }
        )


class PilotExecutorStub:
    """Deterministic async Chat stub where arm-alpha passes and beta fails."""

    def __init__(
        self,
        *,
        fail_arms: Sequence[str] = ("arm-beta",),
        raise_arms: Sequence[str] = (),
        injected_observation_mode: str | None = None,
        result_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        self._fail_arms = frozenset(fail_arms)
        self._raise_arms = frozenset(raise_arms)
        self._injected_observation_mode = injected_observation_mode
        self._overrides = (
            {k: dict(v) for k, v in result_overrides.items()}
            if result_overrides is not None
            else {}
        )
        self.dispatches = 0
        self.received_inputs: list[Row] = []

    def dispatched_cell_ids(self) -> tuple[str, ...]:
        """Return the ordered cell IDs actually dispatched to this stub."""
        return tuple(str(item["cell_id"]) for item in self.received_inputs)

    async def __call__(self, cell_input: Row, _context: RunContext) -> Row:
        self.dispatches += 1
        self.received_inputs.append(cell_input)
        arm_id = str(cell_input["arm_id"])
        if arm_id in self._raise_arms:
            raise RuntimeError(f"synthetic crash {SECRET_PROMPT_CANARY}")
        if arm_id in self._overrides:
            return freeze_row(self._overrides[arm_id])

        failed = arm_id in self._fail_arms
        bound = cell_input["profile"].get("bound_model")
        base_result: dict[str, Any] = {
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "confirmed_sent",
            "reported_model": f"{bound}-2026" if bound else None,
            "seed_verification": "verified",
            "usage": {
                "tool_attempts_charged": 0,
                "tool_attempts_pending": 0,
                "model_calls": 1,
                "prompt_tokens": 96,
                "completion_tokens": 0 if failed else 32,
                "cost_usd": 0.5,
                "duration_ms": 120,
                "has_unknown_usage": False,
            },
        }
        if self._injected_observation_mode is not None:
            base_result["observation_mode"] = self._injected_observation_mode

        if failed:
            base_result["outcome"] = "failed"
            base_result["error_code"] = "synth_backend_503"
            return freeze_row(base_result)

        out_digest = canonical_sha256(
            {
                "cell_id": cell_input["cell_id"],
                "input_digest": cell_input["input_digest"],
                "bound_model": bound,
            }
        )
        base_result["outcome"] = "succeeded"
        base_result["output_digest"] = out_digest
        base_result["response_digest"] = out_digest
        return freeze_row(base_result)


def expected_synth_shas() -> dict[str, str]:
    """Return the pinned 4-SHA map matching ``make_single_turn_projection``."""
    return {
        "def_sha": SYNTH_DEF_SHA,
        "plan_sha": SYNTH_PLAN_SHA,
        "producer_sha": SYNTH_PRODUCER_SHA,
        "reader_sha": SYNTH_READER_SHA,
    }


def make_budget_policy(
    *,
    turn_tool_cap: int = 0,
    scenario_tool_cap: int = 0,
    max_turns: int = 1,
) -> dict[str, Any]:
    """Return a valid ``BudgetPolicyV1`` mapping."""
    return {
        "turn_tool_cap": turn_tool_cap,
        "scenario_tool_cap": scenario_tool_cap,
        "max_turns": max_turns,
        "unit": "actual_outbound_attempt",
    }


def make_prompt_resolver() -> Callable[[Row], str]:
    """Return a synthetic prompt resolver carrying the prompt-leak canary."""

    def _resolve(req: Row) -> str:
        return (
            f"Synthetic plant-science query {req['question_id']} "
            f"[{SECRET_PROMPT_CANARY}]"
        )

    return _resolve


def make_allowed_profiles() -> Row:
    """Return a finite server-side profile catalog for the two pilot arms."""
    tpl_sha = canonical_sha256({"template": "chat-direct-v1-prompt"})
    common_gen: dict[str, Any] = {
        "max_tokens": 256,
        "response_format_type": "text",
        "temperature": 0.0,
        "top_p": 1.0,
        "n": 1,
        "frequency_penalty": None,
        "presence_penalty": None,
        "reasoning_effort": None,
        "missing_evidence_reasons": [],
    }
    return freeze_row(
        {
            "cfg-chat-a-v1": {
                "workflow_profile": "chat-direct-v1",
                "workflow_version": "wf-1.0",
                "model_profile": "synth-model-a",
                "requested_model": "synth-model-a",
                "bound_model": "model-alpha",
                "deployment_verified_version": "dep-alpha-v1",
                "deployment_evidence_digest": canonical_sha256(
                    {"dep": "dep-alpha-v1"}
                ),
                "stage_key": "generate",
                "role_key": "generator",
                "selected_agent": "chat",
                "tool_permissions": ["chat_generate"],
                "retry_policy": {"max_attempts": 1, "backoff": "none"},
                "prompt_templates": [
                    {"template_id": "tpl-chat-v1", "sha256": tpl_sha}
                ],
                "generation_params": common_gen,
            },
            "cfg-chat-b-v1": {
                "workflow_profile": "chat-direct-v1",
                "workflow_version": "wf-1.0",
                "model_profile": "synth-model-b",
                "requested_model": "synth-model-b",
                "bound_model": "model-beta",
                "deployment_verified_version": "dep-beta-v1",
                "deployment_evidence_digest": canonical_sha256(
                    {"dep": "dep-beta-v1"}
                ),
                "stage_key": "generate",
                "role_key": "generator",
                "selected_agent": "chat",
                "tool_permissions": ["chat_generate"],
                "retry_policy": {"max_attempts": 1, "backoff": "none"},
                "prompt_templates": [
                    {"template_id": "tpl-chat-v1", "sha256": tpl_sha}
                ],
                "generation_params": common_gen,
            },
        }
    )


def make_minimal_profiles() -> Row:
    """Return minimal profiles omitting or nulling optional evidence fields."""
    return freeze_row(
        {
            "cfg-chat-a-v1": {
                "workflow_profile": "chat-direct-v1",
                "model_profile": "synth-model-a",
            },
            "cfg-chat-b-v1": {
                "workflow_profile": "chat-direct-v1",
                "workflow_version": None,
                "model_profile": "synth-model-b",
                "requested_model": None,
                "bound_model": None,
                "prompt_templates": None,
                "tool_permissions": None,
                "retry_policy": None,
                "generation_params": None,
                "selected_agent": None,
            },
        }
    )


def build_projection_bundle(
    projection_body: Mapping[str, Any],
    *,
    observation_id: str = SYNTH_OBSERVATION_ID,
    authority_generation: int = 1,
    revoked: bool = False,
) -> tuple[bytes, Row, Row]:
    """Seal ``projection_body`` with real digests and matching binding."""
    body = thaw_row(projection_body)
    body.pop("projection_digest", None)
    cells = body.get("assigned_cells", [])
    if isinstance(cells, list) and all(
        isinstance(cell, dict) and isinstance(cell.get("cell_id"), str)
        for cell in cells
    ):
        cell_ids = [cell["cell_id"] for cell in cells]
        if len(cell_ids) == len(set(cell_ids)):
            body["assigned_cell_set_digest"] = assigned_cell_set_digest(
                cell_ids
            )
    proj_digest = canonical_sha256(body)
    body["projection_digest"] = proj_digest
    proj_bytes = canonical_json_bytes(body)

    binding = freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "projection_protocol_version": body["projection_protocol_version"],
            "experiment_id": body["experiment_id"],
            "executor_repo": body["executor_repo"],
            "batch_id": body["batch_id"],
            "observation_id": observation_id,
            "plan_digest": body["plan_digest"],
            "projection_digest": proj_digest,
        }
    )
    trust = freeze_row(
        {
            "schema_version": SCHEMA_VERSION,
            "experiment_id": body["experiment_id"],
            "executor_repo": body["executor_repo"],
            "batch_id": body["batch_id"],
            "observation_id": observation_id,
            "authority_generation": authority_generation,
            "holder_ref": "holder-synth-bot-01",
            "def_sha": SYNTH_DEF_SHA,
            "plan_sha": SYNTH_PLAN_SHA,
            "producer_sha": SYNTH_PRODUCER_SHA,
            "reader_sha": SYNTH_READER_SHA,
            "contract_version": 1,
            "projection_protocol_version": body["projection_protocol_version"],
            "plan_digest": body["plan_digest"],
            "projection_digest": proj_digest,
            "allowed_scope": "offline_synthetic",
            "valid_from_ts": "2026-12-19T00:00:00.000Z",
            "valid_until_ts": "2026-12-26T00:00:00.000Z",
            "revoked": revoked,
        }
    )
    return proj_bytes, binding, trust


def make_single_turn_projection(
    *,
    batch_id: str = "batch-1",
    plan_digest: str = SYNTH_PLAN_DIGEST,
    script_rules: Mapping[str, Any] | None = None,
    entry_mode: str = "direct_agent",
    budget_policy: Mapping[str, Any] | None = None,
) -> tuple[bytes, Row, Row]:
    """Build a valid single-turn 2-arm Chat ``c5-plan-v1`` bundle."""
    bp = (
        make_budget_policy()
        if budget_policy is None
        else thaw_row(budget_policy)
    )
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "projection_protocol_version": "c5-plan-v1",
        "experiment_id": "exp-c5-pilot-001",
        "plan_digest": plan_digest,
        "executor_repo": "bot",
        "batch_id": batch_id,
        "assigned_cells": [
            {
                "cell_id": "cell-pilot-a-r1",
                "scenario_id": "sc-chat-pilot-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-alpha",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 101,
            },
            {
                "cell_id": "cell-pilot-b-r1",
                "scenario_id": "sc-chat-pilot-001",
                "replicate_id": "rep-1",
                "arm_id": "arm-beta",
                "cohort_tier": "core",
                "sampling_rule_id": None,
                "seed_requested": 101,
            },
        ],
        "arms": [
            {
                "arm_id": "arm-alpha",
                "requested_config": "cfg-chat-a-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "synth-model-a",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": entry_mode,
                "randomness_protocol": "seed_controlled",
            },
            {
                "arm_id": "arm-beta",
                "requested_config": "cfg-chat-b-v1",
                "workflow_profile": "chat-direct-v1",
                "model_profile": "synth-model-b",
                "intervention_scope": "full_workflow",
                "stage_key": None,
                "evidence_mode": "none",
                "execution_mode": "controlled_experiment",
                "entry_mode": entry_mode,
                "randomness_protocol": "seed_controlled",
            },
        ],
        "scenarios": [
            {
                "scenario_id": "sc-chat-pilot-001",
                "question_id": "q-c5-pilot-001",
                "input_source_stratum": "independent",
                "initial_goal_id": "goal-chat-pilot-001",
                "initial_goal_digest": "3" * 64,
                "material_refs": [],
                "script_digest": None,
                "script_rules": (
                    None if script_rules is None else thaw_row(script_rules)
                ),
                "budget_policy": bp,
            }
        ],
        "retry_and_output_rules": {
            "allow_unplanned_rerun": False,
            "canonical_output_role": "final_answer",
            "max_business_attempts": 1,
        },
        "stopping_rules": {
            "halt_on_drift": True,
            "halt_on_budget_unknown": True,
            "max_consecutive_infra_failures": 2,
        },
    }
    return build_projection_bundle(body)


def make_alternate_projection_pair() -> tuple[bytes, Row]:
    """Build another self-consistent (projection, binding) pair for swaps."""
    proj_bytes, binding, _ = make_single_turn_projection(
        plan_digest="9" * 64,
        batch_id="batch-1",
    )
    return proj_bytes, binding


def make_not_run_scenario(
    *, extra: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """Return a valid ``not_run`` scenario row with optional extra keys."""
    row: dict[str, Any] = {
        "arm_id": "arm-a",
        "budget_policy": make_budget_policy(),
        "cell_id": "cell-01",
        "entry_mode": "direct_agent",
        "execution_mode": "controlled_experiment",
        "experiment_id": "exp-01",
        "initial_goal_digest": "1" * 64,
        "initial_goal_id": "goal-1",
        "input_source_stratum": "none",
        "progress_state": "not_run",
        "question_id": "q-01",
        "replicate_id": "rep-1",
        "scenario_id": "sc-01",
        "schema_version": SCHEMA_VERSION,
        "script_digest": None,
        "stop_or_unrun_reason": "planned_skip",
        "terminal_status": None,
        "usage": {
            "tool_attempts_charged": 0,
            "tool_attempts_pending": 0,
            "model_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "cost_usd": 0.0,
            "duration_ms": 0,
            "has_unknown_usage": False,
        },
        "budget_violation": False,
        "shared_evidence_refs": [],
    }
    if extra:
        row.update(extra)
    return row


def make_unconfirmed_overrides() -> dict[str, dict[str, Any]]:
    """Return overrides covering reserved_unconfirmed and send_unknown."""
    return {
        "arm-alpha": {
            "call_category": "model",
            "counts_against_tool_budget": False,
            "dispatch_confirmation": "reserved_unconfirmed",
            "outcome": "unconfirmed",
        },
        "arm-beta": {
            "call_category": "tool",
            "counts_against_tool_budget": True,
            "dispatch_confirmation": "send_unknown",
            "outcome": "unknown",
            "usage": {
                "tool_attempts_charged": 1,
                "tool_attempts_pending": 1,
                "model_calls": 0,
                "prompt_tokens": None,
                "completion_tokens": None,
                "cost_usd": None,
                "duration_ms": None,
                "has_unknown_usage": True,
            },
        },
    }


def make_bad_outcome_cases() -> tuple[tuple[dict[str, Any], str], ...]:
    """Return invalid executor results testing strict typing & rollback."""
    return (
        ({"counts_against_tool_budget": "yes"}, "invalid_type"),
        (
            {"call_category": "model", "counts_against_tool_budget": True},
            "invalid_value",
        ),
        ({"usage": ["bad"]}, "invalid_type"),
        ({"outcome": "succeeded", "output_text": "\ud800"}, "invalid_format"),
        (
            {
                "outcome": "succeeded",
                "usage": {
                    "tool_attempts_charged": -1,
                    "tool_attempts_pending": 0,
                    "model_calls": 1,
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "cost_usd": 0.0,
                    "duration_ms": 1,
                    "has_unknown_usage": False,
                },
            },
            "invalid_format",
        ),
    )


def make_trust_rejection_cases(
    trust: Row,
) -> tuple[tuple[Row, dict[str, Any], str], ...]:
    """Return trust-lock, registry-precedence, window, and SHA negatives."""
    shas = expected_synth_shas()
    base = thaw_row(trust)
    rev = freeze_row({**base, "revoked": True})
    newer = freeze_row({**base, "authority_generation": 2})
    conf = freeze_row({**base, "holder_ref": "holder-other-02"})
    return (
        (rev, {}, "revoked_trust_lock"),
        (trust, {"trust_registry": (rev,)}, "revoked_trust_lock"),
        (trust, {"trust_registry": (trust, rev)}, "revoked_trust_lock"),
        (rev, {"trust_registry": (conf, newer)}, "trust_lock_conflict"),
        (trust, {"trust_registry": (trust, conf)}, "trust_lock_conflict"),
        (trust, {"trust_registry": (rev, newer)}, "revoked_trust_lock"),
        (rev, {"trust_registry": (newer,)}, "revoked_trust_lock"),
        (trust, {"trust_registry": (newer,)}, "stale_authority_generation"),
        (trust, {"min_authority_generation": 2}, "stale_authority_generation"),
        (trust, {"revoked_generations": {1}}, "revoked_trust_lock"),
        (
            trust,
            {"now_ts": "2026-12-18T23:59:59.999Z"},
            "trust_lock_not_yet_valid",
        ),
        (trust, {"now_ts": "2026-12-26T00:00:00.001Z"}, "trust_lock_expired"),
        (
            trust,
            {"expected_shas": {**shas, "producer_sha": "f" * 40}},
            "commit_sha_mismatch",
        ),
        (
            trust,
            {"expected_shas": {**shas, "def_sha": "0" * 40}},
            "commit_sha_mismatch",
        ),
        (
            freeze_row({**base, "producer_sha": "a" * 39}),
            {},
            "invalid_commit_sha",
        ),
        (
            freeze_row({**base, "producer_sha": "A" * 40}),
            {},
            "invalid_commit_sha",
        ),
        (
            freeze_row({**base, "authority_generation": True}),
            {},
            "invalid_type",
        ),
        (trust, {"expected_shas": {}}, "empty_collection"),
    )


def make_tampered_projection_docs(
    base: Mapping[str, Any],
) -> list[tuple[dict[str, Any], str]]:
    """Return tampered projection dicts paired with expected error codes."""
    docs: list[tuple[dict[str, Any], str]] = [
        (dict(base, observation_mode="observed"), "forbidden_override"),
        (dict(base, executor_repo="manuscript"), "invalid_executor"),
        (dict(base, schema_version=True), "invalid_schema_version"),
    ]
    mutations: tuple[tuple[Callable[[dict[str, Any]], None], str], ...] = (
        (
            lambda d: d["arms"][0].__setitem__("base_url", "https://evil.ex"),
            "forbidden_override",
        ),
        (
            lambda d: d["arms"][0].__setitem__(
                "requested_config", "cfg-rogue-v9"
            ),
            "unknown_profile",
        ),
        (
            lambda d: d["arms"][0].__setitem__(
                "workflow_profile", "rogue-wf-v9"
            ),
            "unknown_profile",
        ),
        (
            lambda d: d["arms"][0].__setitem__(
                "model_profile", "rogue-model-v9"
            ),
            "unknown_profile",
        ),
        (
            lambda d: d["assigned_cells"][0].__setitem__(
                "seed_requested", True
            ),
            "invalid_type",
        ),
        (
            lambda d: d["scenarios"][0].__setitem__(
                "script_rules",
                {SECRET_PROMPT_CANARY: {"Gold": SECRET_PROMPT_CANARY}},
            ),
            "forbidden_projection_key",
        ),
    )
    for mutate, code in mutations:
        mut = thaw_row(base)
        mutate(mut)
        docs.append((mut, code))
    return docs


def load_sealed_pack(batch_dir: Path) -> tuple[Pack, dict[str, bytes], bytes]:
    """Read and parse all eight sealed files from ``batch_dir``."""
    manifest_bytes = (batch_dir / "manifest.json").read_bytes()
    manifest = parse_record("manifest", manifest_bytes)
    raw_files: dict[str, bytes] = {}
    tables: dict[str, tuple[Row, ...]] = {}
    for filename in JSONL_FILENAMES:
        kind = filename.removesuffix(".jsonl")
        raw = (batch_dir / filename).read_bytes()
        raw_files[filename] = raw
        tables[kind] = parse_jsonl_records(kind, raw)
    return build_pack(manifest, tables), raw_files, manifest_bytes
