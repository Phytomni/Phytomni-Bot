# Release acceptance checklist

Use one record per [release candidate](../guides/releasing.md), outside
the source tree. Start with the [status vocabulary](bot-contract-acceptance-runbook.md#status-vocabulary)
and the [current-SHA checks](bot-contract-acceptance-runbook.md#current-sha-prerequisites).
Keep the original evidence immutable. Link subsequent runs by ID rather
than replacing a failed result.

## Select the required checks

Record the scope and the approving owner before running live tests. Use
the union of the affected areas. A missing prerequisite stops that check.

- Documentation only: run the offline documentation checks. Record why a
  live run is unnecessary if no runtime behavior or published example changed.
- One agent: check its real business outcome on each changed transport.
- Public contract or client: exercise the affected API, official client and
  consuming gateway together. Check both success and failure projections.
- Authentication, storage, scheduling or shared runtime: require the full
  applicable live suite and the [staging smokes](bot-contract-acceptance-runbook.md#staging-smoke-packet).
  Include a recovery check when persistence or delivery changed.

## Account for every live result

The [nightly workflow](../../.github/workflows/e2e-nightly.yml) runs on
schedule or manual dispatch, not on an ordinary push or pull request.
It allows one shard at a time and 180 minutes per shard. Check each of
`http-api`, `sync-agents`, `concurrent`, `remote-agents` and
`remote-delivery` on the candidate SHA.

For each required case, record configuration preflight, test execution,
remote terminal state and business assertion, output boundary inspection
and evidence upload separately. A `202`, a submitted task, a passing
preflight or an uploaded artifact does not prove successful completion.
The [Research input test](../../e2e/README.md#research-input-resolution-acceptance)
has independent enablement and non-production prerequisites. Inclusion in
a shard does not mean it ran.

## Pair consumer evidence

Record the Bot and consumer SHAs, fixture digests, environment class,
case ID, expected versus observed outcome and reviewer for every row.

- [DeepGenome](../contracts/deep-genome/README.md): match the umbrella ID
  during submit and poll. Show two ordered revisions and reject stale
  updates. Retain useful reports on failure, check degraded final output,
  resolve and render artifacts, and observe provider timeouts in the UI.
- [A2UI](../contracts/a2ui/README.md#gateway-verification-boundary): compare
  uplinks, valid upstream errors, success fields, normalized references
  and any removed bibliography. Verify gateway errors and streamed events
  separately. Record owner agreement on any departure from the target.
- [Research](../contracts/research-input-resolution/README.md): check
  10, 11, 64 and 65 inputs at the browser, gateway and Bot, including mixed
  input totals. Record the rejecting layer. A Bot-only limit is not a Web
  guarantee. Verify replay, identity, non-retryable failures and cancellation.
- [Uploads](../contracts/resumable-upload/README.md): verify capability
  discovery, origin, expiry and renewal, interruption, restart, completion
  and cancellation. Require separately approved real storage evidence for
  the size boundary, throughput and peak memory. Confirm that temporary
  credentials are absent from recovery records, logs and agent requests.
- [Gene examples](../contracts/gene-examples/README.md#numbered-citation-samples):
  compare the same material in the producer, parser and UI. Preserve empty
  slots and duplicate titles; check malformed inputs and rejected duplicates.

For each applicable flow distinguish the signed-in user, service caller,
asset owner and run owner. Verify that delegated access to a file cannot
grant read or mutation rights over another owner's run.

## Retain evidence and decide

Keep the SHA, wheel digest, dependency snapshot, UTC time, reviewer,
redacted result and durable evidence reference per check. Transfer only
approved, sanitized summaries to the controlled archive before the
workflow's 14-day artifact retention expires. Do not archive raw requests,
object names, credentials, user content or operator configuration.

A required failure blocks release. A skip, cancellation, timeout or missing
record is not a pass. Any permitted exception needs explicit owner approval,
scope, reason, expiry and a follow-up check; preserve the original result.
Apply the [gate interpretation](bot-contract-acceptance-runbook.md#gate-interpretation),
including the DataAgent investigation and separate Analyst database
decision. Record external sign-off independently of local readiness.
Approval to publish is not approval to change a deployment.
