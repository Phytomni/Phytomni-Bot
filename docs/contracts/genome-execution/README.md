# GenomeAgent execution contract vectors (generation 1)

These files define offline contract vectors and the proposed admission
semantics for GenomeAgent execution isolation between Bot, Runtime, Relay,
and platform peers. Live platform enforcement, storage-grant scoping, and
cross-repo sign-off remain **Needs Verification**.

- [entrypoints.json](entrypoints.json) — verified inventory of submitting
  entrypoints, the relay operator-binding mapping, retry/relaunch sources,
  and coverage cells across field specs, transports, routing modes, and
  submission origins.
- [cases.json](cases.json) — sanitized positive and negative vectors used
  by independent parsers to check `negotiate`, versioned policy validation,
  and strict JSON parsing without rewriting expected outcomes from the
  producer.

## Scope and single-generation rule

The active contract is `genome-execution` at generation `1`. Only one
contract generation is supported per active deployment. Cross-generation
requests and unsupported matching generations fail closed.

No placeholder or floating token (`latest`, `default`, `auto`, `current`,
`head`, or `*`) is accepted for contract versions, component versions,
app mappings, compute tiers, policy versions, or quota policy versions.
Container images must carry an immutable `sha256:` content digest rather
than a bare tag.

## Record families

### Requirement

Pinned at acceptance time before reuse or execution:

- Contract identity: `contract_name`, `contract_generation`.
- Component versions: `bot_version`, `runtime_version`, `app_version`.
- Required capability vocabulary: non-empty unique `required_capabilities`.
- App and artifact bindings: `app_spec`, `app_id`, `app_spec_digest`,
  `runtime_manifest_digest`, `image_digest`.
- Execution boundaries: `mount_isolation_mode`, `identity_isolation_mode`,
  `snapshot_mode`, `retry_controller`, `time_unit`, `publication_protocol`,
  `supervision_required`.
- Tier and policy lock: `requested_tier`, frozen `policy`.

### Capability

Observed evidence reported by the target environment:

- Same identity, version, app, digest, and boundary fields as
  `Requirement` (with `proven_capabilities` instead of
  `required_capabilities`).
- Supervision readiness: `supervision_state` (`disabled` by default when
  native isolation suffices; `ready` when required; `unready` and `unknown`
  fail closed).
- Runtime tier and quota support: `supported_tiers`, optional
  `quota_policy_version`.
- Optional `compatibility_voucher` for differing component versions within
  the same contract generation.

### CompatibilityVoucher

Required whenever `bot_version`, `runtime_version`, or `app_version`
differs between `Requirement` and `Capability` within generation `1`:

- Must carry matching `contract_name` and `contract_generation`.
- Must attest exact `req_*` and `seen_*` versions, runtime manifest
  digests, and app spec digests.
- Both `req_accepts_seen` and `seen_accepts_req` must be `true`.
- Must carry a valid lowercase 64-hex `evidence_digest` and canonical
  `voucher_digest`.
- Same-version digest substitution is always rejected even if a voucher is
  supplied.

### Policy and RetentionPolicy

Frozen at acceptance and never defaulted to the latest policy:

- `policy_version` and canonical `policy_digest`.
- `authorized_tiers`: non-empty unique tier names.
- Timing bounds in seconds:
  - `stop_reserve_seconds >= 1`, `delivery_reserve_seconds >= 1`
  - `parent_deadline_seconds > stop_reserve_seconds + delivery_reserve_seconds`
  - `min_remote_dispatch_seconds >= 1`
  - `max_remote_execution_seconds >= min_remote_dispatch_seconds`
  - `max_remote_execution_seconds <= parent_deadline_seconds`
    minus `stop_reserve_seconds + delivery_reserve_seconds`
- Late-delivery bounds:
  - `late_delivery_window_seconds > delivery_reserve_seconds`
  - `latest_source_selection_offset_seconds >= 0`
  - `latest_source_selection_offset_seconds < late_delivery_window_seconds`
    minus `delivery_reserve_seconds`
  - finite `late_delivery_max_attempts >= 1`
- Quota lock: `storage_quota_enabled` defaults to `false`; when `true`, a
  pinned `quota_policy_version` is required, `quota_enforcement` must be
  proven, and `Capability.quota_policy_version` must match.
- Candidate retention durations (`retention`, all positive integers):
  `success_workspace_hours`, `failed_workspace_days`,
  `supervision_features_days`, `supervision_aggregates_days`
  (at least `supervision_features_days`), and `continuation_material_days`.

### Binding

Deterministic admission output returned by `negotiate(req, seen)`:

- `allowed`: `true` only when every check passes.
- `compatibility_mode`: `exact`, `bidirectional_voucher`, or `rejected`.
- `digest`: lowercase 64-hex SHA-256 of canonical negotiated JSON when
  `allowed` is `true`, otherwise `null`.
- `rejection_reasons`: sorted unique reason codes; empty when allowed.

## Closed vocabularies

- `mount_isolation_mode`
  - Accepted: `exclusive_volume_enforced`, `scoped_storage_grant`
  - Rejected: `shared_writable_unenforced`, `prompt_convention_only`
- `identity_isolation_mode`
  - Accepted: `scoped_execution_identity`, `platform_mediated_no_direct_cred`
  - Rejected: `shared_long_lived_cred`
- `snapshot_mode`
  - Accepted: `private_parent_same_instance`
  - Rejected: `shared_history_root`, `cross_instance_assumed`
- `retry_controller`
  - Accepted: `platform_controlled`, `bot_exclusive_native_off`
  - Rejected: `dual_uncoordinated`, `uncontrolled_native`
- `time_unit`
  - Accepted: `seconds`, `minutes`
  - Rejected: any other value
- `publication_protocol`
  - Accepted: `separated_verified_v1`
  - Rejected: `direct_execution_write`, `merged_best_effort`
- `supervision_state`
  - Accepted: `ready`, `disabled` (only when not required)
  - Rejected: `unready`, `unknown`

Known capability names are `controlled_retry`, `exclusive_workspace`,
`identity_isolation`, `quota_enforcement`, `readonly_input_tree`,
`readonly_program_tree`, `same_instance_snapshot`, `separated_publication`,
`supervision_signaling`, and `time_unit_normalization`.

## Canonical digests

All digests use compact UTF-8 JSON with keys sorted by code point,
`ensure_ascii=False`, `separators=(",", ":")`, and `allow_nan=False`,
hashed with SHA-256 to lowercase 64-hex:

- `policy_digest` hashes the serialized `Policy` without `policy_digest`.
- `voucher_digest` hashes the serialized `CompatibilityVoucher` without
  `voucher_digest`.
- `Binding.digest` hashes the normalized binding payload containing
  contract identity, both sides' versions and digests, sorted unique
  capability sets, app mapping, image digest, isolation/retry/snapshot/
  time-unit/publication/supervision fields, requested tier, policy version
  and digest, quota flag and version, compatibility mode, and voucher
  digest (or `null`).

## Strict parsing and verification

Payloads reject missing keys (`missing_field`), unknown keys
(`unknown_field`), and mismatched primitive types including booleans passed
as integers (`invalid_type`).

The offline contract test suite evaluates `cases.json` using both Bot's
`mcp_server_phytomni.contracts.genome_execution` module and an independent
standard-library peer parser, confirming identical allow/reject verdicts,
reason codes, compatibility modes, and pinned SHA-256 digests.
