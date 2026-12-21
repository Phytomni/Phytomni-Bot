# Controlled Experiments

This guide covers Phytomni-Bot's controlled experiment matrix entry point,
cutoff sealing, whole-batch revision rules, and the boundary between offline
synthetic verification and separately authorized live execution.

For the eight-file exchange format and invariant rules, see the
[bot-run-config v1 contract](../contracts/bot-run-config/v1/README.md) and its
[semantics specification](../contracts/bot-run-config/v1/semantics.md). For
local test setup, see [local development](development.md). For how Bot-side
verification differs from cross-repository acceptance, see
[Bot ready versus accepted](../ops/bot-ready-versus-accepted.md).

## Switches and environment controls

The official matrix CLI is `scripts/run_model_workflow_matrix.py`. It accepts
controlled inputs only and rejects legacy single-line summary flags
(`--format`, `--output`, `--model-profiles`, `--workflow-profiles`) as well as
any flag attempting to self-declare real or observed execution.

- `--projection <path>` (required): blind `c5-plan-v1` projection JSON file.
- `--binding <path>` (required): external binding JSON file matching the trust
  lock.
- `--output-dir <path>` (required): non-existent target directory where the
  canonical eight-file exchange pack is published atomically.
- `--synthetic`: explicitly authorizes offline synthetic double execution when
  independent live authorization is absent. Omitting `--synthetic` fails closed
  (`live_authorization_required`); the CLI never falls back to synthetic mode
  automatically.
- `--test-witness-dir <path>` (optional, test-only): empty or non-existent
  directory outside `--output-dir` and the input directory where the
  independent sending-boundary witness writes `streams.json`, `sends.jsonl`,
  `witness.json`, and `attestations.json`. Accepted only when
  `PHYTOMNI_TESTING=1` and `--synthetic` are both active.
- `--registration-out <path>` (optional): path outside `--output-dir` and
  `--test-witness-dir` for the six-key `registration.json` file (defaults to
  `<output-dir>/../registration.json`).
- `--cutoff-ts` and `--exported-ts` (optional): UTC millisecond timestamps for
  sealing the batch manifest.

### Independent trust lock (`C5_TEST_TRUST`)

In offline test environments (`PHYTOMNI_TESTING=1`), the custodian supplies an
external read-only trust lock file before process start through `C5_TEST_TRUST`.

- `C5_TEST_TRUST` is rejected outside `PHYTOMNI_TESTING=1`.
- Trust lock paths are never accepted via CLI flags or projection arguments.
- The runner never falls back to a trust file co-located inside the projection,
  binding, or delivery directory and rejects overlapping paths.

## Currently available offline synthetic path

Offline synthetic runs exercise the same projection validation, server-owned
profile allowlist, task-local `cell_scope` isolation, and
`execute_projection` scheduling pipeline used for controlled execution without
contacting external models, retrieval services, databases, or `.env` secrets.

```bash
PHYTOMNI_TESTING=1 \
C5_TEST_TRUST=/path/to/custodian/trust.json \
uv run python -m scripts.run_model_workflow_matrix \
  --synthetic \
  --projection /path/to/jobs/job-01/projection.json \
  --binding /path/to/jobs/job-01/binding.json \
  --test-witness-dir /path/to/custodian-witness/job-01 \
  --output-dir /path/to/jobs/job-01/delivery
```

Key offline guarantees:

- Every run record stays `observation_mode = "synthetic"` (`real_eligible = 0`).
- Legacy global agent-registry clearing is retired; each cell runs inside its
  own isolated scope without wiping shared process caches.
- Unverified deployments are never fabricated as verified successes; missing
  deployment manifests are recorded explicitly in `missing_evidence_reasons`
  and `non_attributable_reasons`.
- The packager never holds write access to the witness directory and consumes
  only the read-only `(witness_ref, witness_manifest_sha256)` closing summary.
- Output directories are staged privately on the same filesystem, validated
  with `validate_batch`, and renamed atomically so write failures never publish
  a partial directory.

## Cutoff sealing, late arrivals, and whole-batch revisions

The Python APIs in `mcp_server_phytomni.experiments` (`execute_projection`,
`CutoffGate`, `seal_cutoff_snapshot`, and `revise_batch`) enforce immutable
cross-sections and whole-batch revision discipline:

- **Cutoff sealing (`seal_cutoff_snapshot`):** locks a read-only cross-section,
  stream watermarks, and the full assigned-cell inventory (recording unstarted
  cells explicitly as `not_run` with reason `cutoff_reached`). Closing the
  window via `CutoffGate` blocks new dispatches in that window without sending
  cancellation requests to in-flight sends, which remain `run_status = "unknown"`
  in the sealed cross-section.
- **Late arrivals (`revise_batch` with `kind = "late_arrival"`):** reconciles
  strictly by original `dispatch_id` without mutating the prior cross-section.
  A successor observation window is created only when scheduled in the frozen
  plan or authorized by an approved observation plan, links to the prior window
  via `prior_observation_manifest_sha256`, starts at `batch_revision = 1`, and
  prohibits summing counts or metrics across observation windows.
- **Identical retransmission (`kind = "retransmit"`):** verifies byte-for-byte
  equality across all eight files against the sealed predecessor without
  incrementing `batch_revision`; differing bytes for the same revision fail
  closed.
- **Contemporaneous-evidence revisions (`kind = "pre_cutoff_omission"` or
  `"contemporaneous_correction"`):** permitted only after common-cause checks
  are verified and resolved and only for facts with `fact_time <= cutoff_ts`.
  Original immutable events are never edited or deleted; linked
  `correction_note` events separate `event_ts` (fact time) from `recorded_ts`
  (discovery time). Revisions must be consecutive (`prior.revision + 1`),
  verify predecessor raw manifest digests, reject forked source revisions, and
  publish a self-contained eight-file pack atomically.
- **Post-hoc re-executions (`kind = "post_hoc_rerun"` or new post-cutoff
  runs):** rejected as corrections (`is_correction = False`) and never allowed
  to patch an already-sealed batch.

## Authorization prerequisites for live execution

Offline synthetic capability does not authorize or prove live execution:

- **No silent downgrade:** invoking the matrix CLI without `--synthetic` or
  calling `execute_projection` in `observation_mode = "observed"` without a
  verified, non-revoked `controlled_real` authorization grant fails closed
  (`live_authorization_required`).
- **Separate approvals required:** live model/tool/database/retrieval runs,
  non-ephemeral raw material retention, cross-host workspace migration, and
  emergency takeover each require explicit operator authorization, validated
  deployment configuration (see
  [configuration reference](../reference/configuration.md)), and independent
  custodian verification outside test-only switches.
- **Scope of claims:** synthetic matrix runs validate scheduling, isolation,
  witness reconciliation, sealing, and revision invariants only; they never
  establish live service behavior, reproduction rates, or model quality.
