# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable models and constants for ``three_repo_enforced`` execution."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, NamedTuple, TypedDict

from ...storage.path_policy import AGENT_DATA_ROOT, StartKey
from ._incidents_classify import ContainmentOptions
from .platform import Proof as PlatformProof
from .records import Tx

THREE_REPO_APP_OBS_MOUNT: Final[str] = "phytomni:/agent_data/"
THREE_REPO_SHARED_SENTINEL_PREFIXES: Final[tuple[str, ...]] = (
    f"{AGENT_DATA_ROOT}/GenomeAgent2_config/",
    f"{AGENT_DATA_ROOT}/scripts/",
)
THREE_REPO_MIN_STOP_RESERVE_SECONDS: Final[int] = 60
THREE_REPO_MAX_ATTEMPT_BUDGET: Final[int] = 4


class ThreeRepoRuntimeError(ValueError):
    """Fail-closed runtime error for three-repo enforced execution."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class ThreeRepoWorkspaceLayout(NamedTuple):
    """Logical exclusive per-start workspace layout under shared PVC."""

    bucket_name: str
    start_digest: str
    start_segment: str
    root_key: str
    work_key: str
    in_key: str
    out_key: str
    meta_key: str
    task_yaml_key: str
    model_yaml_key: str
    working_dir_obs_path: str
    input_dir_obs_path: str
    output_dir_obs_path: str


class StagedWorkspaceInput(NamedTuple):
    """Immutable record of one verified input staged under ``work/in/``."""

    source_key: str
    source_obs_path: str
    staged_key: str
    staged_obs_path: str
    sha256: str
    size_bytes: int
    filename: str


class SharedTreeSnapshot(NamedTuple):
    """SHA-256 inventory of shared mutable runtime trees."""

    prefixes: tuple[str, ...]
    manifest_digest: str
    object_digests: tuple[tuple[str, str], ...]
    captured_at: int


class SentinelContainmentContext(NamedTuple):
    """Optional ledger context to persist an A05 hold on shared-tree drift."""

    tx: Tx
    proof: PlatformProof
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    now: int | None = None
    options: ContainmentOptions | None = None


class SharedTreeDriftReport(NamedTuple):
    """Comparison outcome between pre-start and post-exit shared trees."""

    intact: bool
    before_digest: str
    after_digest: str
    added_keys: tuple[str, ...]
    removed_keys: tuple[str, ...]
    modified_keys: tuple[str, ...]
    a05_breach_triggered: bool
    reuse_blocked: bool
    hold_id: str | None = None


class TaskInstanceRecord(NamedTuple):
    """Normalized Pod instance record from EIHealth ``ShowTaskInstances``."""

    pod_name: str
    pod_uid: str
    phase: str


class BackfillWatchOptions(TypedDict, total=False):
    """Optional backfill budget and ExitObligation ledger state."""

    expected_pod_uid: str | None
    attempts_used: int
    max_attempts: int
    tx: Tx | None
    dispatch_key: str | None
    platform_job_id: str | None
    owner_id: str | None
    parent_id: str | None
    child_id: str | None


class DeliveryKeyFields(TypedDict):
    """Required keyword fields for building a never-reused delivery key."""

    owner_id: str
    run_id: str
    group_id: str
    revision: int
    sha256_hex: str
    filename: str


class BackfillWatchOutcome(NamedTuple):
    """Result of inspecting task instances for CCE automatic backfill."""

    backfill_detected: bool
    terminated: bool
    observed_pod_uids: tuple[str, ...]
    running_count: int
    attempts_consumed: int
    attempts_remaining: int
    workspace_quarantined: bool
    exit_obligation_held: bool
    reason: str


class ObjectReadSample(NamedTuple):
    """Single OBS object read carrying bytes, size, and server timestamp."""

    content: bytes
    last_modified_epoch: int
    size_bytes: int


class FreezeArtifactRequest(NamedTuple):
    """Inputs governing post-exit dual-read SHA-256 freeze to delivery."""

    source_key: str
    owner_id: str
    run_id: str
    group_id: str
    revision: int
    filename: str
    parent_deadline_epoch: int
    pod_exited: bool
    running_instances: int = 0
    workspace_quarantined: bool = False
    allow_late_supplement: bool = False


class FrozenDeliveryArtifact(NamedTuple):
    """Verified immutable artifact frozen to a never-reused delivery key."""

    source_key: str
    delivery_key: str
    sha256: str
    size_bytes: int
    last_modified_epoch: int
    verified_dual_read: bool
    within_parent_deadline: bool
    written: bool


class VerifiedPriorArtifact(NamedTuple):
    """Immutable delivered artifact eligible to seed a fresh-start run."""

    delivery_key: str
    obs_path: str
    sha256: str
    description: str
    source_start_digest: str


class FreshStartContinuationRequest(NamedTuple):
    """Inputs for ``fresh_start_artifact_seeded`` continuation planning."""

    prior_start: StartKey
    next_start: StartKey
    bucket_name: str
    goal_description: str
    handoff_summary: str
    prior_artifacts: tuple[VerifiedPriorArtifact, ...]
    extra_data_list: Mapping[str, str] = MappingProxyType({})
    json_output_format: str = ""
    tool_usages: str = ""


class FreshStartContinuationPlan(NamedTuple):
    """Immutable continuation plan carrying fresh StartKey and task YAML."""

    strategy: str
    prior_start_digest: str
    next_start: StartKey
    next_layout: ThreeRepoWorkspaceLayout
    seeded_data_list: dict[str, str]
    handoff_context: str
    task_yaml: str
    staged_inputs: tuple[StagedWorkspaceInput, ...] = ()
