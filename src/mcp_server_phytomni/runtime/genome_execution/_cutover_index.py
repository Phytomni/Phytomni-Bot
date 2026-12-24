# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Repeatable offline A01-A19 acceptance index and AST node verifier."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Final, NamedTuple

__all__ = [
    "OFFLINE_A20_STATUS",
    "OFFLINE_ACCEPTANCE_INDEX",
    "REQUIRED_DEFAULT_OFF_CAPABILITIES",
    "REQUIRED_OFFLINE_CASE_IDS",
    "OfflineCaseEntry",
    "OfflineIndexResult",
    "evaluate_offline_index",
    "validate_offline_index",
]

OFFLINE_A20_STATUS: Final[str] = "unverified"
REQUIRED_OFFLINE_CASE_IDS: Final[frozenset[str]] = frozenset(
    f"A{i:02d}" for i in range(1, 20)
)
REQUIRED_DEFAULT_OFF_CAPABILITIES: Final[frozenset[str]] = frozenset(
    {
        "supervision_signaling",
        "stall_shadow",
        "quota_enforcement",
    }
)


class OfflineCaseEntry(NamedTuple):
    """One verifiable A01-A19 offline acceptance mapping entry."""

    case_id: str
    title: str
    owner: str
    test_nodes: tuple[str, ...]
    negative_nodes: tuple[str, ...]
    failure_trace: str
    covers_backfill: bool = False
    default_off_capability: str | None = None


class OfflineIndexResult(NamedTuple):
    """Structured result of validating the offline A01-A19 index."""

    missing_cases: frozenset[str]
    a20_status: str
    verified_node_count: int
    complete: bool


_GE: Final[str] = "tests/unit/genome_execution"

OFFLINE_ACCEPTANCE_INDEX: Final[tuple[OfflineCaseEntry, ...]] = (
    OfflineCaseEntry(
        "A01",
        "Entrypoint parity, binding verification, and supervision default-off",
        "bot-runtime",
        (
            f"{_GE}/test_entrypoints.py::test_entrypoints_boundary",
            f"{_GE}/test_admission.py::test_direct_and_relay_parity",
        ),
        (
            f"{_GE}/test_admission.py::"
            "test_pre_stage_blocks_tampered_view_and_mismatched_requirement",
            f"{_GE}/test_admission.py::"
            "test_supervision_all_branches_and_no_storage_bypass",
        ),
        "missing_capability_or_supervision_unready_blocks_start",
        default_off_capability="supervision_signaling",
    ),
    OfflineCaseEntry(
        "A02",
        "Exclusive private workspace and read-only shared roots",
        "bot-runtime",
        (f"{_GE}/test_workspace.py::test_workspace_boundary",),
        (
            f"{_GE}/test_workspace.py::"
            "test_rejects_broad_shared_delivery_and_writable_ro_mounts",
            f"{_GE}/test_workspace.py::"
            "test_rejects_second_alias_symlinks_renames_and_bad_cwd",
        ),
        "shared_write_alias_or_symlink_escape_rejected",
    ),
    OfflineCaseEntry(
        "A03",
        "Same-instance snapshot save, prefix verification, and bad index",
        "bot-runtime",
        (f"{_GE}/test_snapshot.py::test_snapshot_boundary",),
        (
            f"{_GE}/test_snapshot.py::"
            "test_replacement_instance_new_workspace_rejected",
            f"{_GE}/test_snapshot.py::"
            "test_corrupt_stale_wrong_root_and_selection_guards",
        ),
        "corrupt_or_cross_instance_snapshot_cannot_resume",
    ),
    OfflineCaseEntry(
        "A04",
        "Single retry controller, lost ack, and platform recreate fencing",
        "bot-runtime",
        (
            f"{_GE}/test_dispatch.py::test_dispatch_boundary",
            f"{_GE}/test_dispatch.py::"
            "test_controller_arbitration_bot_and_native",
        ),
        (
            f"{_GE}/test_dispatch.py::"
            "test_dual_controller_and_strict_binding_guards",
            f"{_GE}/test_dispatch.py::"
            "test_stale_gen_unknown_poll_exhausted_correction"
            "_and_late_instance",
        ),
        "dual_controller_or_unsettled_exit_blocks_resend",
        covers_backfill=True,
    ),
    OfflineCaseEntry(
        "A05",
        "Containment breach deduplication, cutoff, and historical freeze",
        "bot-runtime",
        (f"{_GE}/test_containment.py::test_containment_boundary",),
        (
            f"{_GE}/test_containment.py::"
            "test_missing_proof_fields_escalate_to_tier2_suspect",
            f"{_GE}/test_containment.py::"
            "test_supervision_disconnect_enters_suspect_when_safety_unproven",
        ),
        "tier2_hold_freezes_artifacts_even_after_reopen",
    ),
    OfflineCaseEntry(
        "A06",
        "Resource sizing, four-start cap including recreate, and calibration",
        "bot-runtime",
        (f"{_GE}/test_resources.py::test_resources_boundary",),
        (
            f"{_GE}/test_resources.py::"
            "test_weak_evidence_and_max_tier_cannot_borrow",
            f"{_GE}/test_resources.py::test_native_recreate_and_replay_dedup",
        ),
        "budget_exhausted_or_unproven_oom_rejects_upgrade",
        covers_backfill=True,
    ),
    OfflineCaseEntry(
        "A07",
        "Single timeout conversion, late-delivery window, and stall shadow",
        "bot-runtime",
        (
            f"{_GE}/test_deadline.py::test_deadline_boundary",
            f"{_GE}/test_progress.py::test_progress_boundary",
        ),
        (
            f"{_GE}/test_deadline.py::"
            "test_project_remote_timeout_reserves_queuing_and_unknown_unit",
            f"{_GE}/test_progress.py::"
            "test_independent_guards_still_govern_regardless_of_shadow",
        ),
        "shadow_stall_never_auto_kills_and_hard_deadline_stops_compute",
        default_off_capability="stall_shadow",
    ),
    OfflineCaseEntry(
        "A08",
        "Autonomous private installs, egress boundaries, and secret scrubbing",
        "bot-runtime",
        (f"{_GE}/test_environment.py::test_environment_boundary",),
        (
            f"{_GE}/test_environment.py::"
            "test_credential_broker_rejects_replay_and_wrong_scope",
            f"{_GE}/test_environment.py::"
            "test_reproducibility_bundle_and_raw_history_block",
        ),
        "credential_leak_or_private_egress_denied",
    ),
    OfflineCaseEntry(
        "A09",
        "Default-off elastic storage quota enforcement and safe cleanup",
        "bot-runtime",
        (f"{_GE}/test_capacity.py::test_capacity_boundary",),
        (
            f"{_GE}/test_capacity.py::"
            "test_global_toggle_and_parent_policy_lock_bidirectional",
            f"{_GE}/test_capacity.py::"
            "test_concurrent_child_expansion_never_breaches_parent_limit",
        ),
        "quota_overrun_or_unknown_writer_blocks_write_and_reap",
        default_off_capability="quota_enforcement",
    ),
    OfflineCaseEntry(
        "A10",
        "Acceptance replay dedup, reuse eligibility, and force recompute",
        "bot-runtime",
        (
            f"{_GE}/test_acceptance.py::test_acceptance_boundary",
            f"{_GE}/test_reuse.py::test_reuse_boundary",
        ),
        (
            f"{_GE}/test_acceptance.py::"
            "test_concurrent_conflict_quarantines_without_poisoning_original",
            f"{_GE}/test_reuse.py::"
            "test_public_approval_ambiguity_and_no_unauthorized_leak",
        ),
        "cross_owner_or_stale_env_reuse_rejected",
    ),
    OfflineCaseEntry(
        "A11",
        "Qualification, source selection, and atomic grouped publication",
        "bot-runtime",
        (
            f"{_GE}/test_qualification.py::test_qualification_boundary",
            f"{_GE}/test_selection.py::test_selection_boundary",
            f"{_GE}/test_groups.py::test_groups_boundary",
        ),
        (
            f"{_GE}/test_groups.py::"
            "test_freeze_rejects_unreliable_choice_and_tampered_digest",
            f"{_GE}/test_groups.py::"
            "test_freeze_excludes_unqualified_foreign_and_post_deadline_files",
        ),
        "partial_failed_sources_never_spliced_into_formal_group",
    ),
    OfflineCaseEntry(
        "A12",
        "Separated outcome axes, publication verdicts, and delivery recovery",
        "bot-runtime",
        (
            f"{_GE}/test_outcomes.py::test_outcomes_boundary",
            f"{_GE}/test_publication.py::test_publication_boundary",
            f"{_GE}/test_recovery.py::test_recovery_boundary",
        ),
        (
            f"{_GE}/test_outcomes.py::"
            "test_missing_manifest_save_failure_silence_and_cancel_rules",
            f"{_GE}/test_outcomes.py::"
            "test_intra_child_splice_and_bot_cannot_impersonate_web",
        ),
        "bot_ready_never_impersonates_web_owner_readable_success",
    ),
    OfflineCaseEntry(
        "A13",
        "Explicit historical artifact references and non-cascading retention",
        "bot-runtime",
        (
            f"{_GE}/test_references.py::test_references_boundary",
            f"{_GE}/test_retention.py::test_retention_boundary",
        ),
        (
            f"{_GE}/test_references.py::"
            "test_concurrent_bind_vs_logical_delete_race",
            f"{_GE}/test_references.py::test_workspace_path_bypasses_rejected",
        ),
        "active_pin_or_hold_blocks_physical_cleanup",
    ),
    OfflineCaseEntry(
        "A14",
        "Research continuation confirmation, expiry, and no idle waiting",
        "bot-runtime",
        (f"{_GE}/test_continuation.py::test_continuation_boundary",),
        (
            f"{_GE}/test_continuation.py::"
            "test_expiry_allows_still_valid_and_clarifies_only_affected",
            f"{_GE}/test_continuation.py::"
            "test_confirmation_reverify_conflict_and_revocation",
        ),
        "expired_or_revoked_confirmation_refuses_dispatch",
    ),
    OfflineCaseEntry(
        "A15",
        "Serialized scientific work report publication and conflict isolation",
        "bot-runtime",
        (f"{_GE}/test_work_reports.py::test_work_reports_boundary",),
        (
            f"{_GE}/test_work_reports.py::"
            "test_two_works_in_one_conversation_stay_isolated",
            f"{_GE}/test_work_reports.py::"
            "test_duplicate_conflict_and_late_arrival_rules",
        ),
        "out_of_order_or_duplicate_report_cannot_overwrite_newer",
    ),
    OfflineCaseEntry(
        "A16",
        "Upstream key-evidence correction preserving immutable history",
        "bot-runtime",
        (f"{_GE}/test_corrections.py::test_corrections_boundary",),
        (
            f"{_GE}/test_corrections.py::"
            "test_reuse_publication_and_historical_comparison",
            f"{_GE}/test_consumer.py::test_consumer_boundary",
        ),
        "corrected_evidence_invalidates_reuse_without_mutating_history",
    ),
    OfflineCaseEntry(
        "A17",
        "In-flight correction races across queued, running, and retry states",
        "bot-runtime",
        (f"{_GE}/test_corrections.py::test_inflight_matrix_full_coverage",),
        (
            f"{_GE}/test_corrections.py::"
            "test_dispatch_blocked_by_correction_and_pending_prop",
            f"{_GE}/test_paths.py::"
            "test_post_reserve_upstream_correction_releases_once"
            "_or_reconciles",
        ),
        "unreplied_correction_blocks_new_dispatch_and_recreate",
        covers_backfill=True,
    ),
    OfflineCaseEntry(
        "A18",
        "Independent runtime baseline manifest and immutable bundle checks",
        "runtime-release",
        (
            f"{_GE}/test_runtime_manifest.py::test_runtime_manifest_boundary",
            f"{_GE}/test_runtime_manifest.py::"
            "test_reproducible_isolated_builds_match_byte_for_byte",
        ),
        (
            f"{_GE}/test_runtime_manifest.py::"
            "test_bundle_rejects_symlink_escape_and_missing_files",
            f"{_GE}/test_runtime_manifest.py::"
            "test_execution_runtime_isolation_and_wheel_boundary",
        ),
        "same_version_swap_or_private_member_rejected",
    ),
    OfflineCaseEntry(
        "A19",
        "Drain fence, backfill block, retirement negatives, and consumer gate",
        "release-owner",
        (
            f"{_GE}/test_candidate.py::"
            "test_unified_fence_blocks_admission_dispatch_and_recovery",
            f"{_GE}/test_consumer.py::"
            "test_bot_ready_never_becomes_web_success",
        ),
        (
            f"{_GE}/test_candidate.py::test_retirement_negative_rehearsals",
            f"{_GE}/test_consumer.py::"
            "test_incompatible_unconfirmed_consumer_blocked_from_v2",
        ),
        "unblocked_backfill_or_generation_drift_forbids_switch",
        covers_backfill=True,
    ),
)


def _node_exists(
    node_id: str, repo_root: Path, cache: dict[Path, set[str]]
) -> bool:
    if "::" not in node_id:
        return False
    rel_path, symbol_path = node_id.split("::", 1)
    file_path = repo_root / rel_path
    if not file_path.is_file():
        return False
    if file_path not in cache:
        tree = ast.parse(file_path.read_text(encoding="utf-8"), str(file_path))
        symbols: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                symbols.add(node.name)
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(
                        item, (ast.FunctionDef, ast.AsyncFunctionDef)
                    ):
                        symbols.add(f"{node.name}::{item.name}")
        cache[file_path] = symbols
    return symbol_path in cache[file_path]


def validate_offline_index(
    entries: tuple[OfflineCaseEntry, ...],
    repo_root: Path,
) -> set[str]:
    """Return missing or broken A01-A19, backfill, or default-off cases."""
    missing: set[str] = set()
    by_id: dict[str, list[OfflineCaseEntry]] = {}
    cache: dict[Path, set[str]] = {}
    for entry in entries:
        by_id.setdefault(entry.case_id, []).append(entry)
    for case_id in sorted(REQUIRED_OFFLINE_CASE_IDS):
        group = by_id.get(case_id, ())
        if len(group) != 1:
            missing.add(case_id)
            continue
        item = group[0]
        if not item.test_nodes or not item.negative_nodes:
            missing.add(case_id)
            continue
        if not item.failure_trace.strip():
            missing.add(case_id)
            continue
        all_nodes = (*item.test_nodes, *item.negative_nodes)
        if not all(_node_exists(node, repo_root, cache) for node in all_nodes):
            missing.add(case_id)
    if not any(
        entry.covers_backfill and entry.case_id not in missing
        for entry in entries
    ):
        missing.add("backfill_coverage")
    covered_default_off = {
        entry.default_off_capability
        for entry in entries
        if entry.default_off_capability is not None
        and entry.case_id not in missing
    }
    for cap in sorted(REQUIRED_DEFAULT_OFF_CAPABILITIES - covered_default_off):
        missing.add(f"default_off:{cap}")
    return missing


def evaluate_offline_index(
    entries: tuple[OfflineCaseEntry, ...] = OFFLINE_ACCEPTANCE_INDEX,
    repo_root: Path | None = None,
) -> OfflineIndexResult:
    """Validate offline index completeness while keeping A20 unverified."""
    root = repo_root or Path(__file__).resolve().parents[4]
    missing = frozenset(validate_offline_index(entries, root))
    node_count = sum(
        len(entry.test_nodes) + len(entry.negative_nodes) for entry in entries
    )
    return OfflineIndexResult(
        missing_cases=missing,
        a20_status=OFFLINE_A20_STATUS,
        verified_node_count=node_count,
        complete=not missing,
    )
