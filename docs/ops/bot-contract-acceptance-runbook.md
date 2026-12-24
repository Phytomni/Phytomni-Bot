# Bot Contract Acceptance Runbook

This runbook is the executable boundary for the five-handoff Bot contract
convergence work. It freezes one Bot commit, records deterministic local
evidence, and keeps deployment-owner acceptance separate from repository
tests. The convergence ledger is the status index; this document is the
current-SHA procedure.

## Status vocabulary

Use only these statuses in evidence packets and disposition records:

- `Unknown`: no reliable evidence has been collected.
- `Needs Verification`: an implementation or artifact exists, but the
  required current-SHA evidence is incomplete.
- `Bot Ready`: the Bot-local focused tests, full local gate, and supported
  Python matrix are green, with no unresolved P0.
- `External Pending`: Bot-local evidence is available, but a required
  Web/Go/staging/backend or owner check is absent.
- `Accepted`: the required Bot and external paired evidence is complete.
- `Blocked`: a required gate is red or an approved dependency prevents the
  next evidence step.
- `Rejected`: an owner or consumer explicitly rejected the contract.

### Bot Ready != Accepted

The shared wording lives in
[Bot Ready versus Accepted](bot-ready-versus-accepted.md). Bot Ready is
a repository readiness result. It does not authorize feature flags, Web
or Go cutover, production rollout, or migration cleanup. Any missing
paired consumer or staging evidence remains `External Pending`.

## Evidence boundary

Each capture gets a new directory under the full Bot commit SHA. Never
overwrite a prior execution. The packet must contain only redacted,
synthetic contract evidence. Do not put API keys, bearer tokens, local home
paths, SQL, provider payloads, or live research results into tracked fixtures
or public evidence. The capture script writes outside the repository and
refuses an output directory inside the repository.

The following boundaries remain explicit:

- DataAgent exact-query replay and root-cause confirmation require backend
  authorization. Until then, DataAgent remains `External Pending` and no
  runtime behavior is changed to mask the incident.
- Analyst historical database matching and repair are a separate L2
  operation. New-run correlation can be Bot Ready while historical writes
  remain `External Pending`.
- Web, Go, staging, supported-version CI, and production acceptance are not
  closed by offline tests or a local full gate.
- A2UI and HTTP JSON files in this repository are shape goldens. They are not
  evidence that an external gateway forwarded a live request successfully.

## Current-SHA prerequisites

Run from the repository root on the candidate branch. Before freezing the SHA:

```bash
git status --short --branch
git rev-parse HEAD
```

Use a clean checkout and an installed development environment. Set
`EVIDENCE_OUT` to one private directory outside the checkout. Use that
root for the local executions, CI collection and contract capture.
An explicitly named difference (`--allow-explained-path` on the runner
and collector) is for diagnostics only. [Release verification](../guides/releasing.md#decide-offline)
requires both executions and the capture to be clean. Restoring the
checkout later does not make an earlier dirty execution eligible.

## Focused packet

Run the [fixed gate runner](../../scripts/run_contract_gate.py) from the
candidate checkout. It uses the existing environment without syncing
and clears inherited Make flags and pytest options for the child process.
Review private command output on stderr, check the exit status and stop
on failure. Only the path to the sealed, sanitized record goes to stdout.

```bash
FOCUSED_LOG="$(
  python3 -B -m scripts.run_contract_gate focused --output-root "$EVIDENCE_OUT"
)" || exit 1
```

The runner executes the following selection. Running pytest directly is
useful for diagnosis but does not produce a release receipt.

```bash
uv run pytest \
  tests/unit/test_lifecycle_contract.py \
  tests/server/test_lifecycle_invariants_http.py \
  tests/server/test_agent_capabilities.py \
  tests/server/test_a2ui_actions_http.py \
  tests/server/test_a2ui_review_http.py \
  tests/server/test_a2ui_contract_fixtures.py \
  tests/server/test_a2ui_limits.py \
  tests/server/test_api_chat_streaming.py \
  tests/server/test_api_runs_status.py \
  tests/server/test_api_runs_list.py \
  tests/server/test_locale_http.py \
  tests/agents/test_locale_propagation.py \
  tests/unit/test_csv_upload_validation.py \
  tests/server/test_attachment_validation_http.py \
  tests/unit/test_artifact_roles.py \
  tests/unit/test_terminal_report.py \
  tests/server/test_scientific_execution_projection.py \
  tests/agents/test_expert_router.py \
  tests/server/test_query_route.py \
  tests/server/test_expert_contract_http.py \
  tests/unit/test_stage_trace.py \
  tests/server/test_data_agent_native_http.py \
  tests/agents/test_chat_a2ui_graph.py \
  tests/server/test_research_delegation.py \
  tests/unit/scripts/test_ci_evidence.py \
  tests/unit/scripts/test_collect_ci_evidence.py \
  tests/unit/test_contract_evidence_docs.py \
  tests/unit/scripts/test_capture_contract_evidence.py -q
```

Keep each original `<sha>/gate-<id>/gate.log` and its `checksums.sha256`,
including failed attempts. Each gate gets its own ID. The runner checks
the branch, HEAD, Git tree and working state before and after execution.
It records the gate, identity, cleanliness, output digest and actual exit
code. A change between checks invalidates the run. Do not hand-write
markers, reuse old logs or substitute the receipts inside a contract packet.

## Full local gate and Python matrix

After the focused packet passes, run `make full` through the same runner:

```bash
FULL_GATE_LOG="$(
  python3 -B -m scripts.run_contract_gate full --output-root "$EVIDENCE_OUT"
)" || exit 1
```

The supported-version matrix must have real `success` rows for Python 3.12,
3.13, and 3.14 on the same SHA. Missing, skipped, cancelled, or failed rows
are not green. If push or CI authorization is unavailable, record all three
rows as `External Pending`; do not synthesize matrix evidence or reuse an old
run. Recheck known version-specific failures on the final SHA rather than
carrying forward an earlier verdict.

After an authorized push, use an authenticated GitHub CLI with Actions
read access. The collector reads results; it does not start workflows.

```bash
FINAL_SHA="$(git rev-parse HEAD)"
make ci-evidence RELEASE_SHA="$FINAL_SHA" EVIDENCE_OUT="$EVIDENCE_OUT"
```

Require one push run per workflow in Phytomni/Phytomni-Bot on this branch
and SHA. For Lint, require pytest, mypy, pyright and pylint on each supported
Python and all 13 other jobs. Require the separate secret scan as well.
Only a complete [workflow attempt](https://docs.github.com/en/rest/actions/workflow-jobs#list-jobs-for-a-workflow-run-attempt)
per workflow counts. Do not combine reruns, paste success summaries or
reuse results after a new attempt. A rejected collection records
`rejected.json` when possible; a partial directory is never evidence.

Use the rejection record for diagnosis only. For each expected workflow
path, it records verified workflow and run IDs, the attempt number,
whether the run completed successfully (`run_success`) and the names
and IDs of unsuccessful jobs. A null workflow means the run
could not be verified. A null `failed_jobs` means the inventory could
not be verified; an empty list means no job failed, not that the workflow
passed. Never archive raw GitHub responses or logs with this record.

On success set `CI_FILE` to the printed path
`<output>/<sha>/ci-<execution>/github-ci.json`. Keep its checksum list.

```bash
python3 -B -m scripts.capture_contract_evidence \
  --focused-log "$FOCUSED_LOG" \
  --full-gate-log "$FULL_GATE_LOG" \
  --python-matrix "$CI_FILE" \
  --output-root "$EVIDENCE_OUT"
```

Inspect `<output>/<sha>/contract-<execution>/`: `acceptance.json`, both
sanitized gate receipts, the two fixture manifests, `python-matrix.json`
(the full validated CI record) and `worktree.txt`. Check `checksums.sha256`,
written last. Checksums detect changes, not the identity of the producer.
Archive the trusted inputs independently. A missing or inconsistent packet
cannot support Bot Ready.

Set `PACKET` to the printed contract directory. From the same candidate
checkout, recheck the branch, HEAD, both job inventories, receipts and
all 27 tracked fixture digests offline:

```bash
python3 -B -m scripts.capture_contract_evidence --verify-packet "$PACKET"
```

Verification rebuilds the expected capture from the two original gate
records. Keep those directories beside the contract packet. Compare the
digests with the controlled archive. Offline verification cannot determine
whether GitHub has started a newer attempt.

## Pre-tag CI recheck

After a [passing offline decision](../guides/releasing.md#decide-offline),
the release owner must read GitHub again immediately before tagging.
Use authorized read access, the same clean branch and candidate SHA, and
the original evidence root. Point `DECISION` at the reviewed decision
file, not a copy. Check its digest against the controlled archive.

```bash
export RELEASE_SHA EVIDENCE_OUT
DECISION='<absolute-path-to-reviewed-decision.json>'
python3 -B -m scripts.collect_ci_evidence --recheck "$DECISION" || exit 1
```

The recheck compares the repository, branch, SHA, workflow paths and IDs,
run IDs, attempts, job identities and results with the exact CI record
bound to the decision. A new attempt, even a successful one, invalidates
the old conclusion. If anything changes, is missing or cannot be queried,
stop and review fresh evidence. Never use a previous recheck instead.

Archive the new `<output>/<sha>/ci-<execution>/recheck.json` and checksums
with the reviewed decision. This record does not replace `github-ci.json`
or authorize a release. Repeat the recheck after a delay or retry.

## Contract assets

The current packet hashes these nine A2UI fixture files:

- `docs/contracts/a2ui/chat_confirm/downlink.json`
- `docs/contracts/a2ui/chat_form/downlink.json`
- `docs/contracts/a2ui/chat_choice/downlink.json`
- `docs/contracts/a2ui/chat_confirm/success_accept.json`
- `docs/contracts/a2ui/chat_form/success_submit.json`
- `docs/contracts/a2ui/chat_form/success_cancel.json`
- `docs/contracts/a2ui/chat_choice/success_submit.json`
- `docs/contracts/a2ui/chat_choice/success_cancel.json`
- `docs/contracts/a2ui/multi_turn/round2_downlink.json`

The HTTP body manifest covers these eighteen redacted goldens:

- `docs/contracts/http/a2ui_request_64k_exact.json`
- `docs/contracts/http/a2ui_request_64k_plus_one.json`
- `docs/contracts/http/a2ui_response_1m_exact.json`
- `docs/contracts/http/a2ui_response_1m_plus_one.json`
- `docs/contracts/http/chat_terminal_succeeded.json`
- `docs/contracts/http/analyst_terminal_succeeded.json`
- `docs/contracts/http/review_terminal_succeeded.json`
- `docs/contracts/http/review_round2_input_required.json`
- `docs/contracts/http/error_400_run_widget_payload_mismatch.json`
- `docs/contracts/http/error_404_owner_safe_not_found.json`
- `docs/contracts/http/error_409_already_handled.json`
- `docs/contracts/http/error_422_capability_validation.json`
- `docs/contracts/http/streamed_run_accumulated_answer.json`
- `docs/contracts/http/deep_genome_bounded_reports.json`
- `docs/contracts/http/dataagent_incident_replay_guarded.json`
- `docs/contracts/http/expert_local_edge_contract.json`
- `docs/contracts/http/remote_partial_acceptance.json`
- `docs/contracts/http/remote_registry_degraded.json`

The tracked-doc test locks the exact fixture set and rejects credential,
local-path, SQL, provider-payload, and private-result markers.

## Staging smoke packet

These 13 smokes require deployment-owner evidence. Use the IDs below in
the [external review results](release-acceptance.md#offline-review-packet).
Keep each ID with its named check when comparing Web, Go and staging results.

1. `S01` **Exact DataAgent cDNA question**: submit the frozen business question and
   capture the stage trace and terminal result.
1. `S02` **Review pause, classic resume, and A2UI action**: exercise both resume
   paths and verify first-uplink-wins behavior.
1. `S03` **Expert autonomous and forced**: compare autonomous selection with an
   explicitly forced, granted route. Forced pins and one-tool allowlists
   must not call the routing model.
1. `S04` **Expert attachment whitelist**: verify an allowed attachment reaches the
   selected route and an unsupported one is rejected.
1. `S05` **Forced ungranted tool rejected before upload/dispatch**: verify the
   admission failure has no upload or downstream dispatch side effect.
1. `S06` **Strict router outside allowlist returns 502 and zero dispatch**: verify
   the contract error and the absence of an upstream call.
1. `S07` **Strict decline degrades to chat only when allowed**: verify a model
   decline (no tool call) dispatches ChatAgent with the injected `user_query`
   when `allowed_tools` includes `ChatAgent`, and returns 502 with zero
   dispatch when it does not.
1. `S08` **Instant makes no /v1/query/route call**: verify direct Instant execution
   does not invoke the compatibility router.
1. `S09` **Literal @Agent in Instant has no routing side effect**: verify ordinary
   message text does not become a routing command.
1. `S10` **Remote partial acceptance**: verify accepted child tasks and rejected
   child tasks remain distinguishable in the response.
1. `S11` **Registry-degraded accepted-task response**: verify a successful remote
   task with failed local bookkeeping carries `degraded_tracking`.
1. `S12` **Final reports for Analyst, Research, Design, Network, and DeepGenome**:
   verify each report state, artifact role, and bounded projection.
1. `S13` **Request-to-run-to-task-to-stage correlation**: verify the identifiers
   can be joined without substituting a child task ID for the umbrella run.

Until these smokes return redacted artifacts for the same contract hashes,
the corresponding migration rows remain `External Pending`.

## Gate interpretation

Use the following exact decision rules:

```text
focused green + full green + matrix green + no P0 -> Bot Ready
Bot Ready without Web/Go/staging -> External Pending, not Accepted
Data root-cause unresolved -> Bot Ready blocked
Python 3.13 or 3.14 red -> Bot Ready blocked
historical Analyst write pending -> does not block Bot code, remains separate L2
```

A local failure is `Blocked` until repaired and rechecked from a new SHA. A
missing external artifact is `External Pending`, not `Accepted`. Keep all
feature flags dark while a cutover row is external or blocked.

## Rollback and escalation

Rollback is commit- and flag-scoped. Revert only the narrow contract or
projection commit named by the ledger row, restore the associated flag to its
previous value, and rerun the focused packet. Do not delete evidence or
rewrite a prior SHA packet. DataAgent backend replay, Analyst historical
repair, Web/Go migration, and production activation require their respective
owners to authorize the next step.

## Genome Execution Isolation Candidate Reference

The repeatable offline acceptance index for opt-in `genome-execution`
generation `1` and `genome-delivery` `1.0.0` lives in the
[candidate acceptance index](../contracts/genome-execution/acceptance.md).
Offline checks remain separate from live platform verification, representative
task delivery, owner readback, and cross-repo consumer sign-offs
(`External Pending` / `Needs Verification`).
