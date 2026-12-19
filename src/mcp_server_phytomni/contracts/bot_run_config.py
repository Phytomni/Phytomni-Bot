# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""C5 bot-run-config v1 machine schema and strict record parsing.

This module is Bot's single authority for the ``bot-run-config`` v1
record models covering the batch manifest and seven JSONL record types.
``RunPackSchema`` serves as the single schema-export root without
introducing a ninth transport file.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from types import MappingProxyType
from typing import Annotated, Any, Final, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from .canonical_json import CanonicalJsonError, load_strict_json_bytes

__all__ = [
    "COMMIT_SHA_PATTERN",
    "CONTRACT_NAME",
    "ID_PATTERN",
    "JSONL_FILENAMES",
    "REASON_CODE_PATTERN",
    "RECORD_KINDS",
    "SCHEMA_VERSION",
    "SHA256_PATTERN",
    "TIMESTAMP_PATTERN",
    "AttemptRecordV1",
    "BatchManifestV1",
    "BudgetPolicyV1",
    "EventRecordV1",
    "FileEntryV1",
    "GenerationParamsV1",
    "Pack",
    "PromptTemplateRefV1",
    "RerankStateV1",
    "ResourceUsageV1",
    "RetryPolicyV1",
    "Row",
    "Rows",
    "RunConfigContractError",
    "RunPackSchema",
    "RunRecordV1",
    "ScenarioRecordV1",
    "StageRecordV1",
    "StreamWatermarkV1",
    "TurnRecordV1",
    "WorkUnitRecordV1",
    "freeze_row",
    "parse_jsonl_records",
    "parse_pack",
    "parse_record",
    "thaw_row",
    "validate_pack_schema",
]

SCHEMA_VERSION: Final[int] = 1
CONTRACT_NAME: Final[str] = "bot-run-config"
JSONL_FILENAMES: Final[tuple[str, ...]] = (
    "scenarios.jsonl",
    "turns.jsonl",
    "runs.jsonl",
    "stages.jsonl",
    "work_units.jsonl",
    "attempts.jsonl",
    "events.jsonl",
)
RECORD_KINDS: Final[tuple[str, ...]] = (
    "manifest",
    "scenarios",
    "turns",
    "runs",
    "stages",
    "work_units",
    "attempts",
    "events",
)
ID_PATTERN: Final[str] = r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
REASON_CODE_PATTERN: Final[str] = r"^[A-Za-z0-9._:-]{1,64}$"
SHA256_PATTERN: Final[str] = r"^[a-f0-9]{64}$"
COMMIT_SHA_PATTERN: Final[str] = r"^[a-f0-9]{40}$"
TIMESTAMP_PATTERN: Final[str] = (
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$"
)


def _check_utc_timestamp(value: str) -> str:
    """Validate that a pattern-matched UTC timestamp is a real calendar."""
    datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    return value


def _reject_bool_literal(value: Any) -> Any:
    """Reject Python bool values masquerading as integer literals."""
    if isinstance(value, bool):
        raise ValueError("bool is not a valid integer literal")
    return value


Row = Mapping[str, Any]
Rows = tuple[Row, ...]

_SchemaVersion = Annotated[Literal[1], BeforeValidator(_reject_bool_literal)]
_Id = Annotated[str, Field(pattern=ID_PATTERN)]
_ReasonCode = Annotated[str, Field(pattern=REASON_CODE_PATTERN)]
_Sha256 = Annotated[str, Field(pattern=SHA256_PATTERN)]
_CommitSha = Annotated[str, Field(pattern=COMMIT_SHA_PATTERN)]
_Ts = Annotated[
    str, Field(pattern=TIMESTAMP_PATTERN), AfterValidator(_check_utc_timestamp)
]
_NonNegInt = Annotated[int, Field(ge=0)]
_PosInt = Annotated[int, Field(ge=1)]
_NonNegFloat = Annotated[float, Field(ge=0.0)]

_FilePath = Literal[
    "scenarios.jsonl",
    "turns.jsonl",
    "runs.jsonl",
    "stages.jsonl",
    "work_units.jsonl",
    "attempts.jsonl",
    "events.jsonl",
]
_EntryMode = Literal["direct_agent", "expert_auto"]
_EvidenceMode = Literal[
    "none", "fixed_evidence", "matched_retrieval_autonomous"
]
_RerankPolicy = Literal["on", "off", "auto", "unknown"]
_RerankRawStatus = Literal[
    "applied",
    "explicit_off",
    "degraded_off",
    "unmet_unavailable",
    "skipped_empty",
    "unknown",
]
_TerminalStatus = Literal[
    "succeeded", "failed", "cancelled", "timed_out", "unknown"
]
_RunRole = Literal[
    "primary", "retry", "stage_replay", "downstream_replay", "derived_eval"
]
_UpstreamSource = Literal[
    "live_parent",
    "frozen_baseline",
    "frozen_candidate",
    "frozen_independent",
    "initial_turn",
]
_StageStatus = Literal[
    "not_reached",
    "skipped",
    "in_progress",
    "paused",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "unknown",
]
_AggregationStatus = Literal[
    "not_applicable", "complete", "partial", "substituted", "failed", "unknown"
]
_UnitStatus = Literal[
    "not_started",
    "in_progress",
    "paused",
    "succeeded",
    "failed",
    "cancelled",
    "timed_out",
    "unknown",
]
_CallCategory = Literal[
    "model",
    "retrieval",
    "external_rerank",
    "nl2sql",
    "database",
    "tool",
    "relay_gateway",
]
_DispatchConfirmation = Literal[
    "reserved_unconfirmed", "confirmed_sent", "proved_unsent", "send_unknown"
]
_AttemptOutcome = Literal[
    "succeeded", "failed", "cancelled", "timed_out", "unknown", "unconfirmed"
]
_EventType = Literal[
    "cache_hit",
    "dedup_hit",
    "budget_reserved",
    "dispatch_confirmed",
    "budget_settled",
    "budget_released",
    "rerank_degraded",
    "approval_supplement",
    "paused",
    "resumed",
    "handover",
    "stopped",
    "drift_detected",
    "correction_note",
]
_CacheScope = Literal[
    "same_cell", "cross_arm", "cross_replicate", "external_run", "unknown"
]

_SAFE_PATH_TOKEN_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_RERANK_EXACT_EFFECTIVE: Final[dict[str, str]] = {
    "applied": "enabled",
    "explicit_off": "disabled",
    "unknown": "unknown",
}
_RUN_SCOPED_SUBJECTS = frozenset({"run", "stage", "work_unit", "attempt"})
_NON_TOOL_CATEGORIES = frozenset({"model", "relay_gateway"})
_DISPATCH_EVENT_TYPES = frozenset(
    {
        "budget_reserved",
        "dispatch_confirmed",
        "budget_settled",
        "budget_released",
    }
)


def freeze_row(value: Any) -> Any:
    """Recursively freeze mappings and sequences into immutable snapshots."""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(key): freeze_row(item) for key, item in value.items()}
        )
    if isinstance(value, (list, tuple)):
        return tuple(freeze_row(item) for item in value)
    return value


def thaw_row(value: Any) -> Any:
    """Recursively convert frozen rows into plain JSON-friendly containers."""
    if isinstance(value, Mapping):
        return {str(key): thaw_row(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [thaw_row(item) for item in value]
    return value


class RunConfigContractError(ValueError):
    """Contract violation carrying only a stable code and a safe field path."""

    def __init__(self, code: str, path: str) -> None:
        super().__init__(f"{code} at {path}")
        self.code = code
        self.path = path


@dataclass(frozen=True, slots=True)
class _PackUpperLayers:
    """Upper-layer records shared by a decoded C5 batch pack."""

    manifest: Row
    scenarios: Rows
    turns: Rows
    runs: Rows


@dataclass(frozen=True, slots=True)
class Pack(_PackUpperLayers):
    """Immutable decoded C5 batch pack: manifest and seven record tables."""

    stages: Rows
    work_units: Rows
    attempts: Rows
    events: Rows


class _Strict(BaseModel):
    """Strict base model rejecting extras, coercions, and non-finite floats."""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class _CellScoped(_Strict):
    """Common schema and cell identity shared by all seven JSONL records."""

    schema_version: _SchemaVersion
    experiment_id: _Id
    cell_id: _Id


class _StageScoped(_CellScoped):
    """Common parent chain shared by stage, work-unit, and attempt records."""

    turn_id: _Id
    turn_seq: _PosInt
    run_id: _Id
    business_attempt_no: _PosInt
    stage_id: _Id
    stage_order: _NonNegInt
    stage_entry_seq: _PosInt


class FileEntryV1(_Strict):
    """Integrity entry for one JSONL table listed in the batch manifest."""

    path: _FilePath
    row_count: _NonNegInt
    byte_length: _NonNegInt
    sha256: _Sha256

    @model_validator(mode="after")
    def _check_file_entry(self) -> FileEntryV1:
        if (self.row_count == 0) != (self.byte_length == 0):
            raise ValueError("empty row_count must match zero byte_length")
        return self


class StreamWatermarkV1(_Strict):
    """Final event sequence watermark for one cell-scoped producer stream."""

    cell_id: _Id
    producer_id: _Id
    stream_id: _Id
    last_seq: _NonNegInt


class BudgetPolicyV1(_Strict):
    """Frozen per-turn, per-scenario, and max-turn budget limits."""

    turn_tool_cap: _NonNegInt
    scenario_tool_cap: _NonNegInt
    max_turns: _PosInt
    unit: Literal["actual_outbound_attempt"]


class RetryPolicyV1(_Strict):
    """Frozen retry bound and named backoff strategy."""

    max_attempts: _PosInt
    backoff: _Id


class GenerationParamsV1(_Strict):
    """Effective generation parameters (seed is tracked outside this model)."""

    temperature: float | None
    top_p: float | None
    frequency_penalty: float | None
    presence_penalty: float | None
    n: _PosInt | None
    max_tokens: _PosInt | None
    reasoning_effort: _ReasonCode | None
    response_format_type: Literal["text", "json_object", "json_schema"] | None
    missing_evidence_reasons: list[_ReasonCode]


class RerankStateV1(_Strict):
    """Observed policy, raw status, and effective result for a rerank layer."""

    applicable: bool
    policy: _RerankPolicy | None
    raw_status: _RerankRawStatus | None
    effective: Literal["enabled", "disabled", "unknown"] | None
    degraded_reason: _ReasonCode | None

    @model_validator(mode="after")
    def _check_rerank_state(self) -> RerankStateV1:
        raw = self.raw_status
        if not self.applicable:
            if any(
                v is not None
                for v in (
                    self.policy,
                    raw,
                    self.effective,
                    self.degraded_reason,
                )
            ):
                raise ValueError("inapplicable rerank fields must be null")
            return self
        if self.policy is None or raw is None or self.effective is None:
            raise ValueError("applicable rerank fields must be present")
        expected = _RERANK_EXACT_EFFECTIVE.get(raw)
        if expected is not None and self.effective != expected:
            raise ValueError("rerank effective contradicts raw_status")
        if raw == "skipped_empty" and self.effective == "enabled":
            raise ValueError("skipped_empty cannot be effective enabled")
        if raw in ("degraded_off", "unmet_unavailable") and (
            self.degraded_reason is None or self.effective == "enabled"
        ):
            raise ValueError("degraded rerank requires reason and non-enabled")
        return self


class ResourceUsageV1(_Strict):
    """Resource and outbound-attempt accounting without folding unknowns."""

    tool_attempts_charged: _NonNegInt
    tool_attempts_pending: _NonNegInt
    model_calls: _NonNegInt
    prompt_tokens: _NonNegInt | None
    completion_tokens: _NonNegInt | None
    cost_usd: _NonNegFloat | None
    duration_ms: _NonNegInt | None
    has_unknown_usage: bool


class PromptTemplateRefV1(_Strict):
    """Ordered prompt template identifier and raw-byte digest."""

    template_id: _Id
    sha256: _Sha256


class BatchManifestV1(_Strict):
    """Immutable batch-revision manifest sealing all seven JSONL files."""

    schema_version: _SchemaVersion
    contract_name: Literal["bot-run-config"]
    contract_manifest_sha256: _Sha256
    producer_commit: _CommitSha
    experiment_id: _Id
    executor_repo: Literal["bot"]
    plan_digest: _Sha256
    projection_digest: _Sha256
    observation_id: _Id
    batch_id: _Id
    batch_revision: _PosInt
    prior_manifest_sha256: _Sha256 | None
    prior_observation_manifest_sha256: _Sha256 | None
    revision_reason: _ReasonCode | None
    revision_evidence_refs: list[_Id]
    changed_cell_ids: list[_Id]
    cutoff_ts: _Ts
    exported_ts: _Ts
    witness_ref: _Id
    witness_manifest_sha256: _Sha256
    stream_watermarks: list[StreamWatermarkV1]
    assigned_cell_set_digest: _Sha256
    assigned_cell_count: _NonNegInt
    files: list[FileEntryV1]

    @model_validator(mode="after")
    def _check_manifest(self) -> BatchManifestV1:
        prior = (
            self.prior_manifest_sha256,
            self.revision_reason,
            self.revision_evidence_refs,
            self.changed_cell_ids,
        )
        if self.batch_revision == 1 and any(prior):
            raise ValueError("initial revision must omit prior metadata")
        if self.batch_revision > 1 and not all(prior):
            raise ValueError("subsequent revision requires prior metadata")
        by_path = {entry.path: entry for entry in self.files}
        if len(self.files) != len(JSONL_FILENAMES) or set(by_path) != set(
            JSONL_FILENAMES
        ):
            raise ValueError("manifest files must list all 7 jsonl tables")
        if by_path["scenarios.jsonl"].row_count != self.assigned_cell_count:
            raise ValueError("scenarios row_count must match assigned cells")
        return self


class ScenarioRecordV1(_CellScoped):
    """One assigned planned cell record, including explicit not_run rows."""

    scenario_id: _Id
    question_id: _Id
    replicate_id: _Id
    arm_id: _Id
    input_source_stratum: Literal[
        "baseline", "candidate", "independent", "none"
    ]
    execution_mode: Literal["product_baseline", "controlled_experiment"]
    entry_mode: _EntryMode
    initial_goal_id: _Id
    initial_goal_digest: _Sha256
    script_digest: _Sha256 | None
    budget_policy: BudgetPolicyV1
    progress_state: Literal[
        "not_run",
        "in_progress",
        "paused",
        "awaiting_reconciliation",
        "terminal",
    ]
    terminal_status: _TerminalStatus | None
    stop_or_unrun_reason: _ReasonCode | None
    usage: ResourceUsageV1
    budget_violation: bool
    shared_evidence_refs: list[_Id]

    @model_validator(mode="after")
    def _check_scenario(self) -> ScenarioRecordV1:
        is_terminal = self.progress_state == "terminal"
        if is_terminal != (self.terminal_status is not None):
            raise ValueError("terminal_status must match terminal state")
        if self.progress_state == "not_run":
            if self.stop_or_unrun_reason is None or self.budget_violation:
                raise ValueError("not_run requires reason and no violation")
            usage = self.usage
            if (
                usage.tool_attempts_charged
                or usage.tool_attempts_pending
                or usage.model_calls
            ):
                raise ValueError("not_run requires zero usage")
        return self


class TurnRecordV1(_CellScoped):
    """One business turn inside a scenario cell."""

    turn_id: _Id
    turn_seq: _PosInt
    prior_turn_id: _Id | None
    goal_id: _Id
    prior_goal_id: _Id | None
    script_node_id: _Id | None
    history_digest: _Sha256
    input_digest: _Sha256
    supplement_count: _NonNegInt
    latest_input_digest: _Sha256
    entry_mode: _EntryMode
    candidate_set_digest: _Sha256 | None
    candidate_count: _NonNegInt | None
    c8_intent_ref: _ReasonCode | None
    selected_agent: _Id | None
    params_valid: bool | None
    dispatched: bool
    no_run_reason: _ReasonCode | None
    turn_budget_cap: _NonNegInt
    turn_usage: ResourceUsageV1
    delivered_run_id: _Id | None
    delivered_output_revision: _PosInt | None
    delivered_output_digest: _Sha256 | None

    @model_validator(mode="after")
    def _check_turn(self) -> TurnRecordV1:
        if (self.turn_seq == 1) != (self.prior_turn_id is None):
            raise ValueError("prior_turn_id must be null iff turn_seq is 1")
        if (
            self.supplement_count == 0
            and self.latest_input_digest != self.input_digest
        ):
            raise ValueError("latest_input_digest must match input_digest")
        if self.entry_mode == "expert_auto" and (
            self.candidate_set_digest is None or self.candidate_count is None
        ):
            raise ValueError("expert_auto requires candidate metadata")
        if not self.dispatched:
            if self.no_run_reason is None:
                raise ValueError("undispatched turn requires no_run_reason")
            if self.delivered_run_id is not None:
                raise ValueError("undispatched turn cannot bind a run")
        return self


class RunRecordV1(_CellScoped):
    """One experimental run inside a turn with three frozen digests."""

    turn_id: _Id
    turn_seq: _PosInt
    run_id: _Id
    run_role: _RunRole
    business_attempt_no: _PosInt
    prior_run_id: _Id | None
    bot_run_id: _Id | None
    origin: Literal["standalone", "web"]
    submission_id: _Id | None
    requested_config: _Id
    workflow_profile: _Id | None
    workflow_version: _Id | None
    evidence_mode: _EvidenceMode | None
    budget_policy: BudgetPolicyV1
    randomness_protocol: Literal["seed_controlled", "natural_random"]
    seed_requested: int | None
    observation_mode: Literal["observed", "synthetic", "unknown"]
    progress_state: Literal[
        "in_progress", "paused", "awaiting_reconciliation", "terminal"
    ]
    run_status: _TerminalStatus
    output_ref: _Id | None
    output_revision: _PosInt | None
    output_digest: _Sha256 | None
    usage: ResourceUsageV1
    missing_evidence_reasons: list[_ReasonCode]
    non_attributable_reasons: list[_ReasonCode]
    input_digest: _Sha256
    effective_config_digest: _Sha256
    run_receipt_digest: _Sha256

    @model_validator(mode="after")
    def _check_run(self) -> RunRecordV1:
        if self.origin == "standalone" and self.submission_id is not None:
            raise ValueError("standalone run must not set submission_id")
        if (
            self.randomness_protocol == "natural_random"
            and self.seed_requested is not None
        ):
            raise ValueError("natural_random must not set seed_requested")
        if self.progress_state != "terminal" and self.run_status != "unknown":
            raise ValueError("non-terminal run must report run_status unknown")
        if self.run_role == "retry" and (
            self.prior_run_id is None or self.business_attempt_no < 2
        ):
            raise ValueError("retry requires prior_run_id and attempt >= 2")
        return self


class StageRecordV1(_StageScoped):
    """One logical stage entry within a run."""

    stage_key: _Id
    upstream_input_source: _UpstreamSource
    upstream_section_digest: _Sha256 | None
    stage_input_digest: _Sha256 | None
    stage_output_digest: _Sha256 | None
    evidence_digest: _Sha256 | None
    evidence_access_digest: _Sha256 | None
    prompt_templates: list[PromptTemplateRefV1] | None
    prompt_digest: _Sha256 | None
    tool_permissions: list[_Id] | None
    network_access: Literal["none", "allowlisted", "open", "unknown"]
    network_allowlist_digest: _Sha256 | None
    retry_policy: RetryPolicyV1 | None
    cache_policy: _Id | None
    dedup_policy: _Id | None
    cache_identity: _Id | None
    dedup_identity: _Id | None
    retrieval_policy: _Id | None
    internal_rerank_policy: _RerankPolicy | None
    external_rerank_policy: _RerankPolicy | None
    non_target_service_config_digest: _Sha256 | None
    expected_unit_ids: list[_Id]
    expected_units_ref: _Sha256 | None
    stage_status: _StageStatus
    aggregation_status: _AggregationStatus
    missing_evidence_reasons: list[_ReasonCode]

    @field_validator("tool_permissions")
    @classmethod
    def _check_tool_permissions(
        cls, value: list[str] | None
    ) -> list[str] | None:
        if value is not None and value != sorted(set(value)):
            raise ValueError("tool_permissions must be unique and sorted")
        return value

    @model_validator(mode="after")
    def _check_stage(self) -> StageRecordV1:
        if (
            self.stage_status == "not_reached"
            and self.stage_output_digest is not None
        ):
            raise ValueError("not_reached stage must omit stage_output_digest")
        return self


class WorkUnitRecordV1(_StageScoped):
    """One indexed work unit within a stage instance."""

    work_unit_id: _Id
    unit_index: _NonNegInt
    unit_status: _UnitStatus
    selected_output_status: Literal[
        "unit_output", "draft_substituted", "none", "conflict", "unknown"
    ]
    substitution_source_unit_id: _Id | None
    substitution_reason: _ReasonCode | None
    material_digest: _Sha256 | None
    material_ref: _Id | None
    checkpoint_ref: _Id | None
    missing_evidence_reasons: list[_ReasonCode]

    @model_validator(mode="after")
    def _check_work_unit(self) -> WorkUnitRecordV1:
        if self.selected_output_status == "draft_substituted":
            if (
                self.substitution_source_unit_id is None
                or self.substitution_reason is None
            ):
                raise ValueError(
                    "draft_substituted requires substitution source and reason"
                )
        elif (
            self.substitution_source_unit_id is not None
            or self.substitution_reason is not None
        ):
            raise ValueError("substitution metadata only valid if substituted")
        return self


class AttemptRecordV1(_StageScoped):
    """One tracked outbound attempt inside a work unit."""

    work_unit_id: _Id
    unit_index: _NonNegInt
    role_key: _Id
    call_id: _Id
    attempt_no: _PosInt
    dispatch_id: _Id
    parent_call_id: _Id | None
    call_category: _CallCategory
    counts_against_tool_budget: bool
    dispatch_confirmation: _DispatchConfirmation
    request_digest: _Sha256 | None
    response_digest: _Sha256 | None
    requested_model: _Id | None
    bound_model: _Id | None
    reported_model: _Id | None
    deployment_verified_version: _Id | None
    deployment_evidence_digest: _Sha256 | None
    model_fallback_reason: _ReasonCode | None
    seed_sent: int | None
    seed_verification: Literal[
        "not_applicable", "verified", "echo_only", "unverified", "unsupported"
    ]
    retrieval_mode: Literal[
        "none", "fixed", "lexical", "semantic", "hybrid", "unknown"
    ]
    retrieval_scope_digest: _Sha256 | None
    internal_rerank: RerankStateV1
    external_rerank: RerankStateV1
    service_version: _Id | None
    data_snapshot_version: _Id | None
    generation_params: GenerationParamsV1 | None
    policy_deviation_codes: list[_ReasonCode]
    usage: ResourceUsageV1
    started_ts: _Ts
    finished_ts: _Ts | None
    outcome: _AttemptOutcome
    error_code: _ReasonCode | None
    missing_evidence_reasons: list[_ReasonCode]

    @model_validator(mode="after")
    def _check_attempt(self) -> AttemptRecordV1:
        if self.dispatch_confirmation in (
            "reserved_unconfirmed",
            "send_unknown",
        ) and self.outcome not in ("unconfirmed", "unknown"):
            raise ValueError("unconfirmed send cannot claim terminal outcome")
        if (
            self.call_category in _NON_TOOL_CATEGORIES
            and self.counts_against_tool_budget
        ):
            raise ValueError("model/relay_gateway cannot count on tool budget")
        has_tool_usage = (
            self.usage.tool_attempts_charged != 0
            or self.usage.tool_attempts_pending != 0
        )
        if not self.counts_against_tool_budget and has_tool_usage:
            raise ValueError("non-budgeted attempt must have zero tool usage")
        if self.dispatch_confirmation == "proved_unsent" and (
            self.outcome == "succeeded" or has_tool_usage
        ):
            raise ValueError("proved_unsent cannot succeed or charge budget")
        if self.seed_sent is None and self.seed_verification in (
            "verified",
            "echo_only",
        ):
            raise ValueError("null seed_sent cannot be verified or echo_only")
        return self


class EventRecordV1(_CellScoped):
    """One immutable causal event within a cell-scoped stream."""

    subject_kind: Literal[
        "scenario", "turn", "run", "stage", "work_unit", "attempt"
    ]
    subject_id: _Id
    run_id: _Id | None
    role_key: _Id | None
    producer_id: _Id
    stream_id: _Id
    seq: _PosInt
    event_id: _Id
    event_ts: _Ts
    recorded_ts: _Ts | None
    causal_refs: list[_Id]
    event_type: _EventType
    reason_code: _ReasonCode | None
    dispatch_id: _Id | None
    supplement_seq: _PosInt | None
    updated_input_digest: _Sha256 | None
    cache_source_scope: _CacheScope | None
    count_delta: int | None
    evidence_ref: _Id | None

    @model_validator(mode="after")
    def _check_event(self) -> EventRecordV1:
        if self.subject_kind == "scenario" and (
            self.subject_id != self.cell_id or self.run_id is not None
        ):
            raise ValueError("scenario event requires cell_id and null run_id")
        if self.subject_kind == "turn" and self.run_id is not None:
            raise ValueError("turn event must have null run_id")
        if self.subject_kind in _RUN_SCOPED_SUBJECTS and self.run_id is None:
            raise ValueError("run-scoped event requires run_id")
        if self.subject_kind == "run" and self.subject_id != self.run_id:
            raise ValueError("run event subject_id must equal run_id")
        if self.event_type in _DISPATCH_EVENT_TYPES and (
            self.dispatch_id is None
        ):
            raise ValueError("dispatch/budget event requires dispatch_id")
        if self.event_type == "approval_supplement" and (
            self.supplement_seq is None or self.updated_input_digest is None
        ):
            raise ValueError("approval_supplement requires seq and digest")
        if self.event_type in ("cache_hit", "dedup_hit") and (
            self.cache_source_scope is None or self.role_key is None
        ):
            raise ValueError("cache/dedup hit requires scope and role_key")
        return self


class RunPackSchema(_Strict):
    """Schema root indexing the manifest and all seven JSONL record types."""

    manifest: BatchManifestV1
    scenarios: list[ScenarioRecordV1]
    turns: list[TurnRecordV1]
    runs: list[RunRecordV1]
    stages: list[StageRecordV1]
    work_units: list[WorkUnitRecordV1]
    attempts: list[AttemptRecordV1]
    events: list[EventRecordV1]


_RECORD_MODELS: Final[dict[str, type[BaseModel]]] = {
    "manifest": BatchManifestV1,
    "scenarios": ScenarioRecordV1,
    "turns": TurnRecordV1,
    "runs": RunRecordV1,
    "stages": StageRecordV1,
    "work_units": WorkUnitRecordV1,
    "attempts": AttemptRecordV1,
    "events": EventRecordV1,
}
_JSONL_KINDS: Final[frozenset[str]] = frozenset(RECORD_KINDS[1:])


def _format_loc(loc: Sequence[int | str]) -> str:
    """Format a validation error location as a safe dotted/indexed path."""
    parts: list[str] = []
    for item in loc:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            token = str(item)
            if not _SAFE_PATH_TOKEN_RE.fullmatch(token):
                token = "<key>"
            parts.append(token)
    return ".".join(parts)


def _load_json_object(data: bytes, path: str) -> dict[str, Any]:
    """Decode strict UTF-8 JSON bytes and require a top-level JSON object."""
    if not isinstance(data, bytes) or not data.strip():
        raise RunConfigContractError("invalid_format", path)
    try:
        parsed = load_strict_json_bytes(data)
    except CanonicalJsonError:
        raise RunConfigContractError("invalid_format", path) from None
    if not isinstance(parsed, dict):
        raise RunConfigContractError("invalid_format", path)
    return parsed


def parse_record(kind: str, data: bytes, *, index: int | None = None) -> Row:
    """Strictly parse and validate one JSON record into a frozen ``Row``."""
    model_cls = _RECORD_MODELS.get(kind)
    if model_cls is None:
        raise RunConfigContractError("invalid_format", "kind")
    if index is not None and (
        isinstance(index, bool) or not isinstance(index, int) or index < 0
    ):
        raise RunConfigContractError("invalid_format", kind)
    prefix: tuple[int | str, ...] = (
        (kind, index) if index is not None else (kind,)
    )
    prefix_path = _format_loc(prefix)
    if (
        isinstance(data, bytes)
        and kind != "manifest"
        and (b"\n" in data or b"\r" in data)
    ):
        raise RunConfigContractError("invalid_format", prefix_path)
    parsed = _load_json_object(data, prefix_path)
    try:
        model = model_cls.model_validate(parsed)
    except ValidationError as exc:
        err_loc = exc.errors()[0]["loc"]
        path = _format_loc((*prefix, *err_loc))
        raise RunConfigContractError("invalid_format", path) from None
    return freeze_row(model.model_dump(mode="python"))


def parse_jsonl_records(kind: str, data: bytes) -> Rows:
    """Strictly parse LF-delimited JSONL bytes for one non-manifest kind."""
    if kind not in _JSONL_KINDS:
        raise RunConfigContractError("invalid_format", "kind")
    if not isinstance(data, bytes):
        raise RunConfigContractError("invalid_format", kind)
    if not data:
        return ()
    if data.startswith(b"\xef\xbb\xbf"):
        raise RunConfigContractError("invalid_format", f"{kind}[0]")
    if not data.endswith(b"\n"):
        raise RunConfigContractError("invalid_format", kind)
    raw_lines = data[:-1].split(b"\n")
    return tuple(
        parse_record(kind, line, index=idx)
        for idx, line in enumerate(raw_lines)
    )


def validate_pack_schema(obj: Mapping[str, Any]) -> Pack:
    """Validate a decoded 8-part pack mapping against ``RunPackSchema``."""
    if not isinstance(obj, Mapping):
        raise RunConfigContractError("invalid_format", "pack")
    try:
        model = RunPackSchema.model_validate(obj)
    except ValidationError as exc:
        err_loc = exc.errors()[0]["loc"]
        path = _format_loc(err_loc) or "pack"
        raise RunConfigContractError("invalid_format", path) from None
    dumped = model.model_dump(mode="python")
    return Pack(
        manifest=freeze_row(dumped["manifest"]),
        scenarios=freeze_row(dumped["scenarios"]),
        turns=freeze_row(dumped["turns"]),
        runs=freeze_row(dumped["runs"]),
        stages=freeze_row(dumped["stages"]),
        work_units=freeze_row(dumped["work_units"]),
        attempts=freeze_row(dumped["attempts"]),
        events=freeze_row(dumped["events"]),
    )


def parse_pack(data: bytes) -> Pack:
    """Strictly parse and validate a JSON-encoded 8-part pack into ``Pack``."""
    return validate_pack_schema(_load_json_object(data, "pack"))
