# Genome Execution Isolation Candidate Acceptance Index

This document freezes the repeatable offline acceptance index for the opt-in
`genome-execution` generation `1` isolation candidate.

> **Evidence boundary:** All items in `A01`–`A19` below cover offline unit and
> contract verification using synthetic fixtures, injectable clocks, dual local
> SQLite connections, and fake endpoints. Offline results can support only an
> external acceptance request. Production activation remains **disabled by
> default**. Live environment isolation, representative scientific delivery,
> owner readback, and cross-repo consumer sign-offs remain **unverified** /
> `pending_signoff`.

## Candidate Freeze Checklist

A candidate freeze requires all of the following immutable inputs to be recorded
in the controlled external archive (never inside a tracked document):

- **Candidate commit:** full 40-character Git commit SHA on the release branch.
- **Bot package digest:** SHA-256 of the built Bot wheel verified via
  `make wheel-check` (confirming `execution_runtime/` is excluded).
- **Runtime bundle digest:** SHA-256 of the independently built
  `execution_runtime` archive verified with dual build and same-version
  immutable conflict checks per `execution_runtime/README.md`.
- **Contract and policy versions:** `genome-execution` generation `1`,
  `genome-delivery` `1.0.0`, and the pinned acceptance policy version.
- **Consumer versions:** recorded Web, Manuscript, ops, and platform versions
  with explicit approval state (`pending_signoff` until signed off).
- **Unified maintenance fence:** persisted `ge_maintenance_fence` verification
  confirming admission, dispatch, and recovery resends share one maintenance
  generation and block writes while preserving historical read-only access.

## Offline Evidence Matrix (`A01`–`A19`)

Every record maps to real pytest node IDs verified programmatically by
`validate_offline_index` in
`src/mcp_server_phytomni/runtime/genome_execution/_cutover_index.py`.

- **ID:** `A01`
  **Summary:** Entrypoint parity, binding checks, and supervision default-off.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `missing_capability_or_supervision_unready_blocks_start`
  **Positive nodes:**
  `tests/unit/genome_execution/test_entrypoints.py::test_entrypoints_boundary`,
  `tests/unit/genome_execution/test_admission.py::test_direct_and_relay_parity`
  **Negative nodes:**
  `tests/unit/genome_execution/test_admission.py::`
  `test_pre_stage_blocks_tampered_view_and_mismatched_requirement`,
  `tests/unit/genome_execution/test_admission.py::`
  `test_supervision_all_branches_and_no_storage_bypass`

- **ID:** `A02`
  **Summary:** Exclusive private workspace and read-only shared roots.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `shared_write_alias_or_symlink_escape_rejected`
  **Positive nodes:**
  `tests/unit/genome_execution/test_workspace.py::test_workspace_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_workspace.py::`
  `test_rejects_broad_shared_delivery_and_writable_ro_mounts`,
  `tests/unit/genome_execution/test_workspace.py::`
  `test_rejects_second_alias_symlinks_renames_and_bad_cwd`

- **ID:** `A03`
  **Summary:** Same-instance snapshot save, prefix verification, and bad index.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `corrupt_or_cross_instance_snapshot_cannot_resume`
  **Positive nodes:**
  `tests/unit/genome_execution/test_snapshot.py::test_snapshot_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_snapshot.py::`
  `test_replacement_instance_new_workspace_rejected`,
  `tests/unit/genome_execution/test_snapshot.py::`
  `test_corrupt_stale_wrong_root_and_selection_guards`

- **ID:** `A04`
  **Summary:** Single retry controller, lost ack, and recreate fencing.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `dual_controller_or_unsettled_exit_blocks_resend`
  **Positive nodes:**
  `tests/unit/genome_execution/test_dispatch.py::test_dispatch_boundary`,
  `tests/unit/genome_execution/test_dispatch.py::`
  `test_controller_arbitration_bot_and_native`
  **Negative nodes:**
  `tests/unit/genome_execution/test_dispatch.py::`
  `test_dual_controller_and_strict_binding_guards`,
  `tests/unit/genome_execution/test_dispatch.py::`
  `test_stale_gen_unknown_poll_exhausted_correction_and_late_instance`

- **ID:** `A05`
  **Summary:** Containment breach dedup, cutoff, and historical freeze.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `tier2_hold_freezes_artifacts_even_after_reopen`
  **Positive nodes:**
  `tests/unit/genome_execution/test_containment.py::test_containment_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_containment.py::`
  `test_missing_proof_fields_escalate_to_tier2_suspect`,
  `tests/unit/genome_execution/test_containment.py::`
  `test_supervision_disconnect_enters_suspect_when_safety_unproven`

- **ID:** `A06`
  **Summary:** Resource sizing, four-start cap with recreate, and calibration.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `budget_exhausted_or_unproven_oom_rejects_upgrade`
  **Positive nodes:**
  `tests/unit/genome_execution/test_resources.py::test_resources_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_resources.py::`
  `test_weak_evidence_and_max_tier_cannot_borrow`,
  `tests/unit/genome_execution/test_resources.py::`
  `test_native_recreate_and_replay_dedup`

- **ID:** `A07`
  **Summary:** Single timeout conversion, late window, and stall shadow.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:**
  `shadow_stall_never_auto_kills_and_hard_deadline_stops_compute`
  **Positive nodes:**
  `tests/unit/genome_execution/test_deadline.py::test_deadline_boundary`,
  `tests/unit/genome_execution/test_progress.py::test_progress_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_deadline.py::`
  `test_project_remote_timeout_reserves_queuing_and_unknown_unit`,
  `tests/unit/genome_execution/test_progress.py::`
  `test_independent_guards_still_govern_regardless_of_shadow`

- **ID:** `A08`
  **Summary:** Autonomous installs, egress boundaries, and secret scrubbing.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `credential_leak_or_private_egress_denied`
  **Positive nodes:**
  `tests/unit/genome_execution/test_environment.py::test_environment_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_environment.py::`
  `test_credential_broker_rejects_replay_and_wrong_scope`,
  `tests/unit/genome_execution/test_environment.py::`
  `test_reproducibility_bundle_and_raw_history_block`

- **ID:** `A09`
  **Summary:** Default-off elastic storage quota and safe cleanup.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `quota_overrun_or_unknown_writer_blocks_write_and_reap`
  **Positive nodes:**
  `tests/unit/genome_execution/test_capacity.py::test_capacity_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_capacity.py::`
  `test_global_toggle_and_parent_policy_lock_bidirectional`,
  `tests/unit/genome_execution/test_capacity.py::`
  `test_concurrent_child_expansion_never_breaches_parent_limit`

- **ID:** `A10`
  **Summary:** Acceptance replay dedup, reuse eligibility, and force recompute.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `cross_owner_or_stale_env_reuse_rejected`
  **Positive nodes:**
  `tests/unit/genome_execution/test_acceptance.py::test_acceptance_boundary`,
  `tests/unit/genome_execution/test_reuse.py::test_reuse_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_acceptance.py::`
  `test_concurrent_conflict_quarantines_without_poisoning_original`,
  `tests/unit/genome_execution/test_reuse.py::`
  `test_public_approval_ambiguity_and_no_unauthorized_leak`

- **ID:** `A11`
  **Summary:** Qualification, selection, and atomic grouped publication.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `partial_failed_sources_never_spliced_into_formal_group`
  **Positive nodes:**
  `tests/unit/genome_execution/test_qualification.py::`
  `test_qualification_boundary`,
  `tests/unit/genome_execution/test_selection.py::test_selection_boundary`,
  `tests/unit/genome_execution/test_groups.py::test_groups_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_groups.py::`
  `test_freeze_rejects_unreliable_choice_and_tampered_digest`,
  `tests/unit/genome_execution/test_groups.py::`
  `test_freeze_excludes_unqualified_foreign_and_post_deadline_files`

- **ID:** `A12`
  **Summary:** Separated outcome axes, verdicts, and delivery recovery.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `bot_ready_never_impersonates_web_owner_readable_success`
  **Positive nodes:**
  `tests/unit/genome_execution/test_outcomes.py::test_outcomes_boundary`,
  `tests/unit/genome_execution/test_publication.py::test_publication_boundary`,
  `tests/unit/genome_execution/test_recovery.py::test_recovery_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_outcomes.py::`
  `test_missing_manifest_save_failure_silence_and_cancel_rules`,
  `tests/unit/genome_execution/test_outcomes.py::`
  `test_intra_child_splice_and_bot_cannot_impersonate_web`

- **ID:** `A13`
  **Summary:** Explicit historical references and non-cascading retention.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `active_pin_or_hold_blocks_physical_cleanup`
  **Positive nodes:**
  `tests/unit/genome_execution/test_references.py::test_references_boundary`,
  `tests/unit/genome_execution/test_retention.py::test_retention_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_references.py::`
  `test_concurrent_bind_vs_logical_delete_race`,
  `tests/unit/genome_execution/test_references.py::`
  `test_workspace_path_bypasses_rejected`

- **ID:** `A14`
  **Summary:** Research continuation confirmation, expiry, and no idle wait.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `expired_or_revoked_confirmation_refuses_dispatch`
  **Positive nodes:**
  `tests/unit/genome_execution/test_continuation.py::`
  `test_continuation_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_continuation.py::`
  `test_expiry_allows_still_valid_and_clarifies_only_affected`,
  `tests/unit/genome_execution/test_continuation.py::`
  `test_confirmation_reverify_conflict_and_revocation`

- **ID:** `A15`
  **Summary:** Serialized work report publication and conflict isolation.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `out_of_order_or_duplicate_report_cannot_overwrite_newer`
  **Positive nodes:**
  `tests/unit/genome_execution/test_work_reports.py::`
  `test_work_reports_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_work_reports.py::`
  `test_two_works_in_one_conversation_stay_isolated`,
  `tests/unit/genome_execution/test_work_reports.py::`
  `test_duplicate_conflict_and_late_arrival_rules`

- **ID:** `A16`
  **Summary:** Upstream key-evidence correction keeping immutable history.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:**
  `corrected_evidence_invalidates_reuse_without_mutating_history`
  **Positive nodes:**
  `tests/unit/genome_execution/test_corrections.py::test_corrections_boundary`
  **Negative nodes:**
  `tests/unit/genome_execution/test_corrections.py::`
  `test_reuse_publication_and_historical_comparison`,
  `tests/unit/genome_execution/test_consumer.py::test_consumer_boundary`

- **ID:** `A17`
  **Summary:** In-flight correction races across queued, running, and retry.
  **Owner:** `bot-runtime`
  **Status:** Offline verified
  **Failure trace:** `unreplied_correction_blocks_new_dispatch_and_recreate`
  **Positive nodes:**
  `tests/unit/genome_execution/test_corrections.py::`
  `test_inflight_matrix_full_coverage`
  **Negative nodes:**
  `tests/unit/genome_execution/test_corrections.py::`
  `test_dispatch_blocked_by_correction_and_pending_prop`,
  `tests/unit/genome_execution/test_paths.py::`
  `test_post_reserve_upstream_correction_releases_once_or_reconciles`

- **ID:** `A18`
  **Summary:** Independent runtime manifest and immutable bundle checks.
  **Owner:** `runtime-release`
  **Status:** Offline verified
  **Failure trace:** `same_version_swap_or_private_member_rejected`
  **Positive nodes:**
  `tests/unit/genome_execution/test_runtime_manifest.py::`
  `test_runtime_manifest_boundary`,
  `tests/unit/genome_execution/test_runtime_manifest.py::`
  `test_reproducible_isolated_builds_match_byte_for_byte`
  **Negative nodes:**
  `tests/unit/genome_execution/test_runtime_manifest.py::`
  `test_bundle_rejects_symlink_escape_and_missing_files`,
  `tests/unit/genome_execution/test_runtime_manifest.py::`
  `test_execution_runtime_isolation_and_wheel_boundary`

- **ID:** `A19`
  **Summary:** Drain fence, backfill block, retirement, and consumer gate.
  **Owner:** `release-owner`
  **Status:** Offline verified
  **Failure trace:** `unblocked_backfill_or_generation_drift_forbids_switch`
  **Positive nodes:**
  `tests/unit/genome_execution/test_candidate.py::`
  `test_unified_fence_blocks_admission_dispatch_and_recovery`,
  `tests/unit/genome_execution/test_consumer.py::`
  `test_bot_ready_never_becomes_web_success`
  **Negative nodes:**
  `tests/unit/genome_execution/test_candidate.py::`
  `test_retirement_negative_rehearsals`,
  `tests/unit/genome_execution/test_consumer.py::`
  `test_incompatible_unconfirmed_consumer_blocked_from_v2`

## Unverified Items and External Gates

- **`A20` (live hard isolation under `full_hard_isolated`):** `unverified`.
  Offline checks cannot verify live platform mount isolation, native retry
  suppression, object-storage immutability, or hard storage quotas;
  `full_hard_isolated_release_allowed` remains `false`.
- **`A20` three-repo empirical delivery (`three_repo_enforced`):** `verified`
  via the archived representative acceptance report (SHA-256
  `5bff8556640ce7a4ae9e134c7dd57114c1cb6fcd46e4c98da575c99152512cef`) built on
  the pinned empirical environment probe (SHA-256
  `06930f267f56d5afd1717dae5a22ea0eae246f71ad56414cd00a9a60036c5c06`).
- **Web consumer sign-off:** `signed`
  (`docs/contracts/genome-execution/delivery.json`).
- **Manuscript consumer sign-off:** `signed`.
- **Platform enforcement verification:** `unverified` under
  `full_hard_isolated`; `empirically_probed_partial` under
  `three_repo_enforced` (pinned empirical probe SHA-256
  `06930f267f56d5afd1717dae5a22ea0eae246f71ad56414cd00a9a60036c5c06`).
- **Operations / release owner approval:** `pending_signoff` under
  `full_hard_isolated`; `signed` under `three_repo_enforced` with explicit
  residual-risk acknowledgment (`residual_risks_acknowledged=true`,
  `three_repo_release_allowed=true`).

## Dual-Profile Release Gate (`three_repo_enforced` vs `full_hard_isolated`)

`evaluate_candidate_freeze` remains untouched and fail-closed for
`full_hard_isolated` (`full_hard_isolated_release_allowed=false`,
`a20_hard_isolation_status="unverified"`).

`evaluate_three_repo_freeze` provides an explicit, machine-readable gate for
the `three_repo_enforced` empirical profile without ever falsifying hard
isolation:

- Always asserts `a20_hard_isolation_status="unverified"` and
  `full_hard_isolated_release_allowed=false` (rejecting any attempt to pass
  `live_a20_verified=true` under `three_repo_enforced`).
- Requires all offline candidate checks (`A01`–`A19`, wheel and runtime bundle
  digests, retirement rehearsal), a valid 64-hex `empirical_probe_digest`
  (`06930f267f56d5afd1717dae5a22ea0eae246f71ad56414cd00a9a60036c5c06`),
  `live_three_repo_delivery_verified=true` (archived `live_acceptance_digest`
  `5bff8556640ce7a4ae9e134c7dd57114c1cb6fcd46e4c98da575c99152512cef`), explicit
  sign-offs from `web_consumer`, `manuscript_consumer`, and `release_owner`,
  and `residual_risks_acknowledged=true` covering every required residual risk:
  - `logical_subdir_shared_pvc`
  - `unsupported_frozen_ga_load_round`
  - `platform_backfill_10s_window`
  - `pfs_no_worm`

## Stop Conditions

Stop cutover and keep writes fenced (preserving historical read-only access)
whenever any condition below holds:

1. `validate_offline_index` reports any missing `A01`–`A19`, backfill,
   default-off `CapabilityName` enum node (`supervision_signaling`,
   `quota_enforcement`), or shadow-only runtime/acceptance node
   (`stall_shadow`).
1. Persisted `maintenance_generation` differs from the expected generation.
1. Platform automatic backfill or legacy creation cannot be synchronously
   blocked (`platform_backfill_blocked` is `false`).
1. Any pending exit obligation, active dispatch, or unresolved side-effect
   intent remains un-drained.
1. Bot wheel verification or independent `execution_runtime` dual-build and
   same-version conflict verification is missing or fails.
1. Live `A20` evidence or any required consumer, ops, or platform sign-off is
   missing, skipped, cancelled, timed out, or bound to a different digest.
1. No qualified isolated rollback candidate exists (never reopen shared legacy
   write paths).
