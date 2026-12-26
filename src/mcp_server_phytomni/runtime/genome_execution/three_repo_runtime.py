# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Three-repo enforced GenomeAgent execution runtime helpers.

Implements the empirically verified controls for ``three_repo_enforced``:
logical exclusive per-start workspaces with nested ``work/out``, shared-tree
SHA-256 tamper sentinels, ``ShowTaskInstances`` backfill termination and
``ExitObligation`` locking, never-reused delivery keys with post-exit dual-read
SHA-256 freeze, ``fresh_start_artifact_seeded`` continuation, and teardown
revocation of per-run ephemeral Relay tokens.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Final, Unpack

import yaml

from ...contracts.canonical_json import canonical_sha256
from ...contracts.genome_execution import (
    CONTRACT_GENERATION,
    THREE_REPO_CONTINUATION_STRATEGY,
)
from ...storage.path_policy import (
    AGENT_DATA_ROOT,
    USER_DATA_ROOT,
    StartKey,
    safe_path_segment,
)
from ._three_repo_models import (
    THREE_REPO_APP_OBS_MOUNT,
    THREE_REPO_MAX_ATTEMPT_BUDGET,
    THREE_REPO_MIN_STOP_RESERVE_SECONDS,
    THREE_REPO_SHARED_SENTINEL_PREFIXES,
    BackfillWatchOptions,
    BackfillWatchOutcome,
    DeliveryKeyFields,
    FreezeArtifactRequest,
    FreshStartContinuationPlan,
    FreshStartContinuationRequest,
    FrozenDeliveryArtifact,
    ObjectReadSample,
    SentinelContainmentContext,
    SharedTreeDriftReport,
    SharedTreeSnapshot,
    StagedWorkspaceInput,
    TaskInstanceRecord,
    ThreeRepoRuntimeError,
    ThreeRepoWorkspaceLayout,
    VerifiedPriorArtifact,
)
from ._three_repo_staging import (
    PriorArtifactStageOptions,
    build_staged_input_key,
    sanitize_staged_input_filename,
    stage_or_plan_prior_artifact,
    stage_three_repo_data_list,
    stage_three_repo_input_bytes,
    validate_three_repo_data_list_paths,
)
from .exit_obligations import (
    record_accepted_instance,
    request_cancel_obligations,
)
from .incidents import contain
from .records import Event
from .supervision import start_key_digest

__all__ = [
    "THREE_REPO_APP_OBS_MOUNT",
    "THREE_REPO_CONTINUATION_STRATEGY",
    "THREE_REPO_MAX_ATTEMPT_BUDGET",
    "THREE_REPO_MIN_STOP_RESERVE_SECONDS",
    "THREE_REPO_SHARED_SENTINEL_PREFIXES",
    "BackfillWatchOptions",
    "BackfillWatchOutcome",
    "DeliveryKeyFields",
    "FreezeArtifactRequest",
    "FreshStartContinuationPlan",
    "FreshStartContinuationRequest",
    "FrozenDeliveryArtifact",
    "ObjectReadSample",
    "SentinelContainmentContext",
    "SharedTreeDriftReport",
    "SharedTreeSnapshot",
    "StagedWorkspaceInput",
    "TaskInstanceRecord",
    "ThreeRepoRuntimeError",
    "ThreeRepoWorkspaceLayout",
    "VerifiedPriorArtifact",
    "build_delivery_object_key",
    "build_fresh_start_artifact_seeded_continuation",
    "build_staged_input_key",
    "build_three_repo_workspace_layout",
    "capture_shared_tree_snapshot",
    "freeze_artifact_post_exit",
    "inspect_task_instances_for_backfill",
    "normalize_abs_posix_path",
    "parse_task_instances_payload",
    "precreate_three_repo_workspace_markers",
    "revoke_run_relay_token_on_exit",
    "sanitize_staged_input_filename",
    "stage_three_repo_data_list",
    "stage_three_repo_input_bytes",
    "validate_three_repo_data_list_paths",
    "validate_three_repo_metadata_destination",
    "validate_three_repo_paths",
    "verify_shared_tree_integrity",
    "watch_task_instances_backfill",
]

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_SAFE_SEG_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._-]{0,179}$"
)
_THREE_REPO_WORK_OBS_RE: Final[re.Pattern[str]] = re.compile(
    r"^/obs/(?P<bucket>[A-Za-z0-9][A-Za-z0-9._-]*)/agent_data/user_data/"
    r"(?P<uid>[A-Za-z0-9][A-Za-z0-9._-]*)/ge_runs/"
    r"(?P<run>[A-Za-z0-9][A-Za-z0-9._-]*)/"
    r"(?P<child>[A-Za-z0-9][A-Za-z0-9._-]*)/"
    r"(?P<start>[A-Za-z0-9][A-Za-z0-9._-]*)/work$"
)
_THREE_REPO_META_KEY_RE: Final[re.Pattern[str]] = re.compile(
    r"^agent_data/user_data/[A-Za-z0-9][A-Za-z0-9._-]*/ge_runs/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*/"
    r"[A-Za-z0-9][A-Za-z0-9._-]*/meta(?:/[A-Za-z0-9._-]+)*$"
)
_FORBIDDEN_SHARED_PARTS: Final[frozenset[str]] = frozenset(
    {"genomeagent2_config", "scripts", "shared"}
)
_ACTIVE_POD_PHASES: Final[frozenset[str]] = frozenset(
    {"pending", "running", "unknown", ""}
)


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_safe_segment(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_SEG_RE.fullmatch(value):
        raise ThreeRepoRuntimeError(
            f"invalid_{label}", f"{label} must be a safe path segment"
        )
    if value in {".", ".."} or value.lower() in _FORBIDDEN_SHARED_PARTS:
        raise ThreeRepoRuntimeError(
            f"invalid_{label}", f"{label} targets a forbidden segment"
        )
    return value


def normalize_abs_posix_path(raw: object, label: str) -> str:
    """Validate and normalize an absolute POSIX path without traversal."""
    if not isinstance(raw, str):
        raise ThreeRepoRuntimeError(
            f"invalid_{label}", f"{label} must be a POSIX path string"
        )
    cleaned = raw.strip()
    has_ctrl = any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    if (
        not cleaned
        or "\\" in cleaned
        or has_ctrl
        or not cleaned.startswith("/")
    ):
        raise ThreeRepoRuntimeError(
            f"invalid_{label}", f"{label} must be an absolute POSIX path"
        )
    if ".." in [part for part in cleaned.split("/") if part]:
        raise ThreeRepoRuntimeError(
            f"invalid_{label}", f"{label} cannot contain '..' segments"
        )
    return posixpath.normpath(cleaned)


def _normalize_abs_posix(raw: object, label: str) -> str:
    normalized = normalize_abs_posix_path(raw, label)
    lowered_parts = {part.lower() for part in normalized.split("/") if part}
    if lowered_parts & _FORBIDDEN_SHARED_PARTS:
        raise ThreeRepoRuntimeError(
            f"forbidden_{label}",
            f"{label} cannot reference shared runtime trees",
        )
    return normalized


def build_three_repo_workspace_layout(
    start: StartKey, bucket_name: str = "phytomni"
) -> ThreeRepoWorkspaceLayout:
    """Build logical exclusive per-start workspace with nested ``work/out``.

    Live ``genomeagent/config_contract.py`` raises ``ValueError`` unless
    ``output_dir`` resolves inside ``working_dir``. Both directories live
    under ``agent_data/user_data/<uid>/ge_runs/<run>/<child>/<start>/work``.
    """
    if not isinstance(start, StartKey):
        raise ThreeRepoRuntimeError(
            "invalid_start_key", "StartKey instance is required"
        )
    bucket = safe_path_segment(bucket_name, "phytomni")
    owner = _require_safe_segment(start.owner_id, "owner_id")
    run_id = _require_safe_segment(start.run_id, "run_id")
    child_id = _require_safe_segment(start.child_id, "child_id")
    digest = start_key_digest(start)
    start_seg = f"s{start.attempt_seq}-g{start.generation}-{digest[:16]}"
    root_key = (
        f"{USER_DATA_ROOT}/{owner}/ge_runs/{run_id}/{child_id}/{start_seg}"
    )
    return ThreeRepoWorkspaceLayout(
        bucket_name=bucket,
        start_digest=digest,
        start_segment=start_seg,
        root_key=root_key,
        work_key=f"{root_key}/work/",
        in_key=f"{root_key}/work/in/",
        out_key=f"{root_key}/work/out/",
        meta_key=f"{root_key}/meta/",
        task_yaml_key=f"{root_key}/meta/task.yaml",
        model_yaml_key=f"{root_key}/meta/model.yaml",
        working_dir_obs_path=f"/obs/{bucket}/{root_key}/work",
        input_dir_obs_path=f"/obs/{bucket}/{root_key}/work/in",
        output_dir_obs_path=f"/obs/{bucket}/{root_key}/work/out",
    )


def validate_three_repo_paths(
    *,
    working_dir: str,
    output_dir: str,
    start: StartKey | None = None,
    bucket_name: str | None = None,
) -> tuple[str, str]:
    """Validate logical per-start ``working_dir`` and nested ``output_dir``.

    Rejects top-level ``/obs``, ``/obs/<bucket>/agent_data``, shared
    ``scripts/`` or ``GenomeAgent2_config/`` roots, traversal, and any
    ``output_dir`` that does not resolve strictly inside ``working_dir``.
    """
    norm_work = _normalize_abs_posix(working_dir, "working_dir")
    norm_out = _normalize_abs_posix(output_dir, "output_dir")
    matched = _THREE_REPO_WORK_OBS_RE.fullmatch(norm_work)
    if matched is None:
        raise ThreeRepoRuntimeError(
            "invalid_three_repo_working_dir",
            "working_dir must target /obs/<bucket>/agent_data/user_data/"
            "<uid>/ge_runs/<run>/<child>/<start_key>/work",
        )
    if not norm_out.startswith(f"{norm_work}/"):
        raise ThreeRepoRuntimeError(
            "output_dir_outside_working_dir",
            "output_dir must resolve strictly inside working_dir "
            "(e.g. .../work/out)",
        )
    if start is not None:
        eff_bucket = bucket_name or matched.group("bucket")
        expected = build_three_repo_workspace_layout(start, eff_bucket)
        if norm_work != expected.working_dir_obs_path:
            raise ThreeRepoRuntimeError(
                "working_dir_start_mismatch",
                "working_dir does not match the bound StartKey layout",
            )
        if (
            norm_out != expected.output_dir_obs_path
            and not norm_out.startswith(f"{expected.output_dir_obs_path}/")
        ):
            raise ThreeRepoRuntimeError(
                "output_dir_start_mismatch",
                "output_dir does not resolve under the bound StartKey out dir",
            )
    return norm_work, norm_out


def validate_three_repo_metadata_destination(
    dest: str | None, start: StartKey | None = None
) -> tuple[str, ...]:
    """Validate a ``three_repo_enforced`` metadata destination key."""
    if dest is None:
        return ()
    cleaned = dest.replace("\\", "/").strip().lstrip("/")
    err: str | None = None
    if not cleaned:
        err = "empty_metadata_destination"
    else:
        parts = [part for part in cleaned.split("/") if part]
        if ".." in parts:
            err = "metadata_destination_traversal"
        elif {part.lower() for part in parts} & _FORBIDDEN_SHARED_PARTS:
            err = "forbidden_shared_metadata_destination"
        elif not _THREE_REPO_META_KEY_RE.fullmatch(cleaned):
            err = "invalid_three_repo_metadata_destination"
        elif start is not None:
            expected_meta = build_three_repo_workspace_layout(start).meta_key
            if not cleaned.startswith(expected_meta) and cleaned != (
                expected_meta.rstrip("/")
            ):
                err = "metadata_destination_start_mismatch"
    return (err,) if err is not None else ()


def precreate_three_repo_workspace_markers(
    layout: ThreeRepoWorkspaceLayout,
    put_marker: Callable[[str], object],
) -> tuple[str, str, str]:
    """Pre-create ``work/.keep``, ``work/in/.keep``, and ``work/out/.keep``."""
    markers = (
        f"{layout.work_key.rstrip('/')}/.keep",
        f"{layout.in_key.rstrip('/')}/.keep",
        f"{layout.out_key.rstrip('/')}/.keep",
    )
    for marker in markers:
        put_marker(marker)
    return markers


def capture_shared_tree_snapshot(
    list_keys: Callable[[str], Sequence[str]],
    read_bytes: Callable[[str], bytes],
    *,
    prefixes: tuple[str, ...] = THREE_REPO_SHARED_SENTINEL_PREFIXES,
    now: int | None = None,
) -> SharedTreeSnapshot:
    """Capture a canonical SHA-256 baseline over shared runtime trees."""
    digests: dict[str, str] = {}
    config_prefix = f"{AGENT_DATA_ROOT}/GenomeAgent2_config/"
    saw_config_object = False
    for prefix in prefixes:
        for raw_key in sorted(set(list_keys(prefix))):
            if not raw_key or raw_key.endswith("/"):
                continue
            digest = hashlib.sha256(read_bytes(raw_key)).hexdigest()
            digests[raw_key] = digest
            if raw_key.startswith(config_prefix):
                saw_config_object = True
    if config_prefix in prefixes and not saw_config_object:
        raise ThreeRepoRuntimeError(
            "empty_shared_config_tree",
            "GenomeAgent2_config prefix contains no hashable files",
        )
    ordered = tuple(sorted(digests.items()))
    manifest = canonical_sha256(dict(ordered))
    captured = int(time.time()) if now is None else int(now)
    return SharedTreeSnapshot(
        prefixes=tuple(prefixes),
        manifest_digest=manifest,
        object_digests=ordered,
        captured_at=captured,
    )


def verify_shared_tree_integrity(
    before: SharedTreeSnapshot,
    after: SharedTreeSnapshot,
    *,
    containment: SentinelContainmentContext | None = None,
) -> SharedTreeDriftReport:
    """Compare before/after shared-tree digests and trip A05 on drift."""
    before_map = dict(before.object_digests)
    after_map = dict(after.object_digests)
    added = tuple(sorted(set(after_map) - set(before_map)))
    removed = tuple(sorted(set(before_map) - set(after_map)))
    modified = tuple(
        sorted(
            key
            for key in set(before_map) & set(after_map)
            if before_map[key] != after_map[key]
        )
    )
    drifted = bool(
        added
        or removed
        or modified
        or before.manifest_digest != after.manifest_digest
    )
    if not drifted:
        return SharedTreeDriftReport(
            intact=True,
            before_digest=before.manifest_digest,
            after_digest=after.manifest_digest,
            added_keys=(),
            removed_keys=(),
            modified_keys=(),
            a05_breach_triggered=False,
            reuse_blocked=False,
            hold_id=None,
        )
    hold_id: str | None = None
    if containment is not None:
        recorded_at = (
            containment.now
            if containment.now is not None
            else containment.tx.now
        )
        event = Event(
            event_type="isolation_incident",
            scope_id=containment.child_id,
            owner_id=containment.owner_id,
            event_key=(
                f"shared-tree-drift:{containment.execution_id}:"
                f"{after.manifest_digest[:16]}"
            ),
            recorded_at=recorded_at,
            contract_generation=CONTRACT_GENERATION,
            payload={
                "signal_kind": "confirmed_breach",
                "parent_id": containment.parent_id,
                "child_id": containment.child_id,
                "actual_execution_id": containment.execution_id,
                "before_digest": before.manifest_digest,
                "after_digest": after.manifest_digest,
                "added_keys": list(added),
                "removed_keys": list(removed),
                "modified_keys": list(modified),
            },
        )
        hold = contain(
            containment.tx,
            event,
            containment.proof,
            options=containment.options,
        )
        hold_id = hold.hold_id
    return SharedTreeDriftReport(
        intact=False,
        before_digest=before.manifest_digest,
        after_digest=after.manifest_digest,
        added_keys=added,
        removed_keys=removed,
        modified_keys=modified,
        a05_breach_triggered=True,
        reuse_blocked=True,
        hold_id=hold_id,
    )


def parse_task_instances_payload(
    payload: object,
) -> tuple[TaskInstanceRecord, ...]:
    """Parse EIHealth ``ShowTaskInstances`` JSON into normalized records."""
    if not isinstance(payload, Mapping):
        return ()
    raw_items = payload.get("instances")
    if not isinstance(raw_items, Sequence) or isinstance(raw_items, str):
        return ()
    records: list[TaskInstanceRecord] = []
    for item in raw_items:
        if not isinstance(item, Mapping):
            continue
        meta = item.get("metadata")
        status = item.get("status")
        pod_name = (
            meta.get("name")
            if isinstance(meta, Mapping)
            else item.get("pod_name") or item.get("name")
        )
        pod_uid = (
            meta.get("uid")
            if isinstance(meta, Mapping)
            else item.get("pod_uid") or item.get("uid") or pod_name
        )
        phase = (
            status.get("phase")
            if isinstance(status, Mapping)
            else item.get("phase") or ""
        )
        if pod_name or pod_uid:
            records.append(
                TaskInstanceRecord(
                    pod_name=str(pod_name or pod_uid),
                    pod_uid=str(pod_uid or pod_name),
                    phase=str(phase or ""),
                )
            )
    return tuple(records)


def _record_backfill_on_obligation(
    opts: BackfillWatchOptions,
    observed_uids: tuple[str, ...],
) -> None:
    tx = opts.get("tx")
    dispatch_key = opts.get("dispatch_key")
    if tx is None or not dispatch_key:
        return
    job_id = opts.get("platform_job_id") or dispatch_key
    for uid in observed_uids:
        record_accepted_instance(
            tx, dispatch_key, job_id, uid, force_cancelled=True
        )
    owner_id = opts.get("owner_id")
    parent_id = opts.get("parent_id")
    if owner_id and parent_id:
        request_cancel_obligations(
            tx,
            owner_id,
            parent_id,
            child_id=opts.get("child_id"),
            reason="unexpected_cce_backfill_terminated",
        )


def _collect_instance_uids_and_running(
    instances: Sequence[TaskInstanceRecord],
) -> tuple[tuple[str, ...], int]:
    distinct_uids: list[str] = []
    running_count = 0
    for rec in instances:
        if rec.pod_uid and rec.pod_uid not in distinct_uids:
            distinct_uids.append(rec.pod_uid)
        if rec.phase.strip().lower() in _ACTIVE_POD_PHASES:
            running_count += 1
    return tuple(distinct_uids), running_count


def inspect_task_instances_for_backfill(
    instances: Sequence[TaskInstanceRecord],
    *,
    terminate_fn: Callable[[], object] | None = None,
    **options: Unpack[BackfillWatchOptions],
) -> BackfillWatchOutcome:
    """Detect CCE backfill pods, force-terminate, and lock ExitObligation."""
    expected_uid = options.get("expected_pod_uid")
    attempts_used = int(options.get("attempts_used", 1))
    max_attempts = int(
        options.get("max_attempts", THREE_REPO_MAX_ATTEMPT_BUDGET)
    )
    if attempts_used < 0 or max_attempts < 1:
        raise ThreeRepoRuntimeError(
            "invalid_attempt_budget",
            "attempt budget bounds must be non-negative with max >= 1",
        )
    observed, running_count = _collect_instance_uids_and_running(instances)
    unexpected = tuple(
        uid
        for uid in observed
        if expected_uid is not None and uid != expected_uid
    )
    if len(observed) <= 1 and not unexpected:
        return BackfillWatchOutcome(
            backfill_detected=False,
            terminated=False,
            observed_pod_uids=observed,
            running_count=running_count,
            attempts_consumed=attempts_used,
            attempts_remaining=max(0, max_attempts - attempts_used),
            workspace_quarantined=False,
            exit_obligation_held=running_count > 0,
            reason="ok",
        )
    extra = len(unexpected) if expected_uid is not None else len(observed) - 1
    consumed = min(max_attempts, attempts_used + max(1, extra))
    terminated = False
    if terminate_fn is not None:
        terminate_fn()
        terminated = True
    _record_backfill_on_obligation(options, observed)
    return BackfillWatchOutcome(
        backfill_detected=True,
        terminated=terminated,
        observed_pod_uids=observed,
        running_count=running_count,
        attempts_consumed=consumed,
        attempts_remaining=max(0, max_attempts - consumed),
        workspace_quarantined=True,
        exit_obligation_held=running_count > 0 or not terminated,
        reason="unexpected_backfill_instance_detected",
    )


async def watch_task_instances_backfill(
    list_instances_fn: Callable[[], Awaitable[object]],
    terminate_fn: Callable[[], Awaitable[object]],
    **options: Unpack[BackfillWatchOptions],
) -> BackfillWatchOutcome:
    """Async watcher calling ``ShowTaskInstances`` and ``terminate(force)``."""
    records = parse_task_instances_payload(await list_instances_fn())
    outcome = inspect_task_instances_for_backfill(records, **options)
    if not outcome.backfill_detected:
        return outcome
    await terminate_fn()
    post_records = parse_task_instances_payload(await list_instances_fn())
    _, still_running = _collect_instance_uids_and_running(post_records)
    return outcome._replace(
        terminated=True,
        running_count=still_running,
        exit_obligation_held=still_running > 0,
    )


def build_delivery_object_key(**fields: Unpack[DeliveryKeyFields]) -> str:
    """Build a never-reused content-addressed delivery key under user_data."""
    clean_owner = _require_safe_segment(fields["owner_id"], "owner_id")
    clean_run = _require_safe_segment(fields["run_id"], "run_id")
    clean_group = _require_safe_segment(fields["group_id"], "group_id")
    clean_file = _require_safe_segment(fields["filename"], "filename")
    revision = fields["revision"]
    sha256_hex = fields["sha256_hex"]
    if not _is_strict_int(revision) or revision < 1:
        raise ThreeRepoRuntimeError(
            "invalid_revision", "revision must be a positive integer"
        )
    if not isinstance(sha256_hex, str) or not _HEX64_RE.fullmatch(sha256_hex):
        raise ThreeRepoRuntimeError(
            "invalid_sha256", "sha256_hex must be a 64-character hex digest"
        )
    return (
        f"{USER_DATA_ROOT}/{clean_owner}/ge_delivery/{clean_run}/"
        f"{clean_group}/rev-{revision}/{sha256_hex}/{clean_file}"
    )


def _dual_read_verified_sample(
    source_key: str,
    read_sample: Callable[[str], ObjectReadSample],
    settle_fn: Callable[[], object] | None,
) -> tuple[ObjectReadSample, str]:
    first = read_sample(source_key)
    if settle_fn is not None:
        settle_fn()
    second = read_sample(source_key)
    sha1 = hashlib.sha256(first.content).hexdigest()
    sha2 = hashlib.sha256(second.content).hexdigest()
    stable = (
        sha1 == sha2
        and len(first.content) == first.size_bytes
        and len(second.content) == second.size_bytes
        and first.size_bytes == second.size_bytes
        and first.last_modified_epoch == second.last_modified_epoch
    )
    if not stable:
        raise ThreeRepoRuntimeError(
            "artifact_unstable_dual_read",
            f"dual-read SHA-256 or metadata drifted for {source_key!r}",
        )
    return second, sha2


def freeze_artifact_post_exit(
    req: FreezeArtifactRequest,
    *,
    read_sample: Callable[[str], ObjectReadSample],
    write_delivery: Callable[[str, bytes], object],
    existing_keys: set[str] | None = None,
    settle_fn: Callable[[], object] | None = None,
) -> FrozenDeliveryArtifact:
    """Dual-read SHA-256 freeze to a never-reused key after Pod exit."""
    if not req.pod_exited or req.running_instances > 0:
        raise ThreeRepoRuntimeError(
            "pod_still_running",
            "cannot freeze artifacts until Pod exit and 0 running instances",
        )
    if req.workspace_quarantined:
        raise ThreeRepoRuntimeError(
            "workspace_quarantined",
            "refusing to freeze artifacts from a quarantined workspace",
        )
    sample, digest = _dual_read_verified_sample(
        req.source_key, read_sample, settle_fn
    )
    delivery_key = build_delivery_object_key(
        owner_id=req.owner_id,
        run_id=req.run_id,
        group_id=req.group_id,
        revision=req.revision,
        sha256_hex=digest,
        filename=req.filename,
    )
    within_deadline = sample.last_modified_epoch <= req.parent_deadline_epoch
    if not within_deadline and not req.allow_late_supplement:
        return FrozenDeliveryArtifact(
            source_key=req.source_key,
            delivery_key=delivery_key,
            sha256=digest,
            size_bytes=sample.size_bytes,
            last_modified_epoch=sample.last_modified_epoch,
            verified_dual_read=True,
            within_parent_deadline=False,
            written=False,
        )
    if existing_keys is not None and delivery_key in existing_keys:
        raise ThreeRepoRuntimeError(
            "delivery_key_reused",
            f"delivery key already exists and must never be reused: "
            f"{delivery_key}",
        )
    write_delivery(delivery_key, sample.content)
    if existing_keys is not None:
        existing_keys.add(delivery_key)
    return FrozenDeliveryArtifact(
        source_key=req.source_key,
        delivery_key=delivery_key,
        sha256=digest,
        size_bytes=sample.size_bytes,
        last_modified_epoch=sample.last_modified_epoch,
        verified_dual_read=True,
        within_parent_deadline=within_deadline,
        written=True,
    )


def _validate_prior_artifact(
    artifact: VerifiedPriorArtifact,
    owner_id: str,
    bucket: str,
    verify_sha256: Callable[[str], str] | None,
) -> tuple[str, str]:
    expected_prefix = f"{USER_DATA_ROOT}/{owner_id}/ge_delivery/"
    if not artifact.delivery_key.startswith(expected_prefix):
        raise ThreeRepoRuntimeError(
            "unverified_prior_artifact_key",
            "continuation seeds must reference immutable ge_delivery keys, "
            "never mutable workspace paths",
        )
    if not _HEX64_RE.fullmatch(artifact.sha256):
        raise ThreeRepoRuntimeError(
            "invalid_prior_artifact_sha256",
            "prior artifact sha256 must be 64-character hex",
        )
    expected_obs = f"/obs/{bucket}/{artifact.delivery_key}"
    if artifact.obs_path != expected_obs:
        raise ThreeRepoRuntimeError(
            "prior_artifact_obs_path_mismatch",
            "prior artifact obs_path must match /obs/<bucket>/<delivery_key>",
        )
    if verify_sha256 is not None:
        observed = verify_sha256(artifact.delivery_key)
        if observed != artifact.sha256:
            raise ThreeRepoRuntimeError(
                "prior_artifact_digest_drift",
                "prior artifact digest drifted before continuation seed",
            )
    return (
        artifact.obs_path,
        f"[immutable prior artifact sha256={artifact.sha256[:12]}] "
        f"{artifact.description}",
    )


def _validate_continuation_request(req: FreshStartContinuationRequest) -> None:
    if req.next_start == req.prior_start:
        raise ThreeRepoRuntimeError(
            "continuation_requires_fresh_start_key",
            "next_start must differ from prior_start",
        )
    if req.next_start.owner_id != req.prior_start.owner_id:
        raise ThreeRepoRuntimeError(
            "continuation_owner_mismatch",
            "continuation cannot cross owner boundaries",
        )
    if req.next_start.attempt_seq <= req.prior_start.attempt_seq:
        raise ThreeRepoRuntimeError(
            "continuation_attempt_not_monotonic",
            "next_start.attempt_seq must exceed prior_start.attempt_seq",
        )
    if not req.prior_artifacts:
        raise ThreeRepoRuntimeError(
            "empty_prior_artifacts",
            "fresh_start_artifact_seeded requires at least one verified "
            "prior artifact",
        )


def _merge_continuation_extra_data(
    next_layout: ThreeRepoWorkspaceLayout,
    extra_data_list: Mapping[str, str],
    seeded_data: dict[str, str],
    staged_records: list[StagedWorkspaceInput],
    io_opts: PriorArtifactStageOptions,
) -> None:
    if not extra_data_list:
        return
    read_bytes = io_opts.get("read_bytes")
    write_bytes = io_opts.get("write_bytes")
    if read_bytes is not None and write_bytes is not None:
        extra_map, extra_staged = stage_three_repo_data_list(
            next_layout,
            extra_data_list,
            read_bytes=read_bytes,
            write_bytes=write_bytes,
            read_staged_bytes=io_opts.get("read_staged_bytes"),
        )
        staged_records.extend(extra_staged)
        for key, val in extra_map.items():
            seeded_data.setdefault(key, val)
        return
    validate_three_repo_data_list_paths(
        extra_data_list, working_dir=next_layout.working_dir_obs_path
    )
    for key, val in extra_data_list.items():
        seeded_data.setdefault(key, val)


def build_fresh_start_artifact_seeded_continuation(
    req: FreshStartContinuationRequest,
    *,
    verify_sha256: Callable[[str], str] | None = None,
    **io_opts: Unpack[PriorArtifactStageOptions],
) -> FreshStartContinuationPlan:
    """Build a fresh-StartKey ``task.yaml`` seeded from verified artifacts.

    Replaces unreachable frozen-GA ``load_round`` with a clean fresh start
    under a new ``StartKey`` workspace (nested ``work/in`` and ``work/out``),
    staging verified immutable ``ge_delivery`` artifacts into
    ``.../work/in/<sha256[:12]>-<filename>`` without mutating prior
    workspaces or delivery objects.
    """
    _validate_continuation_request(req)
    next_layout = build_three_repo_workspace_layout(
        req.next_start, req.bucket_name
    )
    seeded_data: dict[str, str] = {}
    staged_records: list[StagedWorkspaceInput] = []
    handoff_lines = [
        f"Continuation strategy: {THREE_REPO_CONTINUATION_STRATEGY}",
        f"Prior start digest: {start_key_digest(req.prior_start)}",
        f"Handoff summary: {req.handoff_summary.strip()}",
        "Verified immutable prior artifacts staged read-only under work/in/:",
    ]
    for artifact in req.prior_artifacts:
        _, desc = _validate_prior_artifact(
            artifact,
            req.prior_start.owner_id,
            next_layout.bucket_name,
            verify_sha256,
        )
        staged = stage_or_plan_prior_artifact(
            next_layout,
            delivery_key=artifact.delivery_key,
            sha256=artifact.sha256,
            **io_opts,
        )
        staged_records.append(staged)
        seeded_data[staged.staged_obs_path] = desc
        handoff_lines.append(
            f"- {staged.staged_obs_path} (source={artifact.obs_path}, "
            f"sha256={artifact.sha256}): {artifact.description}"
        )
    _merge_continuation_extra_data(
        next_layout, req.extra_data_list, seeded_data, staged_records, io_opts
    )
    handoff_lines.append(
        "Write all new outputs strictly under "
        f"{next_layout.output_dir_obs_path}."
    )
    handoff_context = "\n".join(handoff_lines)
    data_entries = [f"{k}: {v}" for k, v in seeded_data.items()]
    validate_three_repo_data_list_paths(
        data_entries, working_dir=next_layout.working_dir_obs_path
    )
    task_doc: dict[str, Any] = {
        "json_output_format": req.json_output_format.strip(),
        "goal_description": req.goal_description.strip(),
        "meta": (
            f"### CONTINUATION HANDOFF\n{handoff_context}\n\n"
            f"### TOOL USAGE\n{req.tool_usages.strip()}"
        ),
        "data_list": data_entries,
        "output_dir": next_layout.output_dir_obs_path,
        "working_dir": next_layout.working_dir_obs_path,
    }
    task_yaml = yaml.safe_dump(
        task_doc, sort_keys=False, allow_unicode=True
    ).strip()
    return FreshStartContinuationPlan(
        strategy=THREE_REPO_CONTINUATION_STRATEGY,
        prior_start_digest=start_key_digest(req.prior_start),
        next_start=req.next_start,
        next_layout=next_layout,
        seeded_data_list=seeded_data,
        handoff_context=handoff_context,
        task_yaml=task_yaml,
        staged_inputs=tuple(staged_records),
    )


def revoke_run_relay_token_on_exit(
    key_store: Any,
    *,
    prefix: str | None = None,
    start_key_digest_value: str | None = None,
) -> int:
    """Idempotently revoke a run's ephemeral Relay token on exit/cancel."""
    if key_store is None or (not prefix and not start_key_digest_value):
        return 0
    return int(
        key_store.revoke_run_relay_token(
            prefix=prefix,
            start_key_digest=start_key_digest_value,
        )
    )
