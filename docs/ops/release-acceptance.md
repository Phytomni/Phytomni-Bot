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

## Offline review packet

Retain all original records under the same private evidence root. The
[candidate preparation](../guides/releasing.md#verify-the-wheel) writes
`candidate/`. Keep both `<sha>/gate-<id>/` execution directories, the
collector's `<sha>/ci-<id>/` and its associated
`<sha>/contract-<id>/` intact. The release owner supplies `review/review.json`
and seals it once after approval. In the new `review/` directory, run:

```bash
set -C
sha256sum review.json > checksums.sha256
```

Run this in a dedicated shell. Stop if the checksum file already exists.
For a revised review, retain the original packet and start a new evidence
root. Use UTF-8, disallow duplicate keys and use redacted IDs only.
Store no credentials or operational payloads. SHA-256 binds
bytes, not authority. Verify owners, approvals and archive records through
the trusted review process before using them. Do not reseal edited evidence.

The following specimen shows the fields, **not passing evidence**. Replace
every placeholder, include all applicable cases, and use lowercase SHA-256
of the named file's exact bytes. Reference the reviewed execution and the
archive containing the original records.

```json
{
  "candidate_sha": "<full Git SHA>",
  "branch": "main",
  "base_tag": "v<previous stable version>",
  "reviewer": "<owner ID>",
  "archive_id": "<durable record ID>",
  "contract_id": "contract-<id>",
  "contract_sha256": "<contract checksums.sha256 digest>",
  "wheel_sha256": "<wheel digest>",
  "dependencies_sha256": "<dependencies.json digest>",
  "documents": {
    "reviewer": "<editor ID>",
    "evidence": "<content review ID>",
    "result": "passed",
    "changelog": "<CHANGELOG.md digest>",
    "upgrading": "<docs/ops/upgrading.md digest>"
  },
  "blockers": {
    "reviewer": "<owner ID>",
    "evidence": "<investigation and issue review ID>",
    "p0": [],
    "open": [],
    "data_root_cause": "resolved"
  },
  "live": {
    "required": ["http-api"],
    "results": {
      "http-api": {
        "sha": "<full Git SHA>",
        "reviewer": "<QA ID>",
        "evidence": "<case record ID>",
        "result": "passed",
        "checks": {
          "preflight": "passed",
          "execution": "passed",
          "terminal": "passed",
          "business": "passed",
          "boundary": "passed",
          "upload": "passed"
        }
      }
    }
  },
  "external": {
    "required": ["web"],
    "results": {
      "web": {
        "sha": "<full Git SHA>",
        "reviewer": "<consumer ID>",
        "evidence": "<signed acceptance ID>",
        "result": "passed"
      }
    }
  }
}
```

The [scope rules](../../scripts/release_scope.py) compare the greatest
earlier reachable stable tag to HEAD without rename collapsing. A pure
version number substitution is not a runtime change. Other edits to the
version module still count.

- Only root and non-contract documentation Markdown changes allow an
  empty section. In that section supply `"required": [], "results": {}`
  and `"not_applicable": {"reviewer": "<ID>", "reason": "<basis>"}`.
  A changed example or obligation still needs explicit owner assessment.
- Otherwise include all five named nightly shards under `live` and
  `web`, `go`, `qa` under `external`. Chat and Review changes require
  `a2ui`; DeepGenome requires `deep-genome`; Research requires `research`
  and live `research-input`. Combine these requirements for mixed changes.
  Treat other agent paths as unclassified. Contract and client changes add
  all five consumers: `deep-genome`, `research`, `a2ui`, `upload` and
  `gene-examples`. Whenever `research` is required, include live `research-input`.
- Shared or unclassified changes also require live `recovery`, all
  consumers, `ops`, `dba`, and external `S01` through `S13` in
  [staging order](bot-contract-acceptance-runbook.md#staging-smoke-packet).
  Add any extra reviewer-selected cases to both lists and results.
  Omitting an inferred case, including one with no outcome, stops release.

Only a `skipped`, `timeout` or `cancelled` row may carry an explicitly
authorized `exception`. Retain that original `result` in the row. A live
row must still account for all six stages: at least one must have the
stated non-pass and every other stage must have passed or have that same
outcome. No exception covers a known failure. Example:

```json
{
  "scope": "recovery",
  "original": "skipped",
  "approved": true,
  "approver": "<authorization owner ID>",
  "reason": "<basis>",
  "expires_utc": "<ISO 8601 UTC timestamp>",
  "follow_up": "<scheduled verification ID>",
  "evidence": "<approval ID>"
}
```

Failures and unresolved blocking issues cannot be waived here. Historical
Analyst remediation remains a separate decision. Run the
[offline gate](../guides/releasing.md#decide-offline) before requesting
publication. Record the [pre-tag CI recheck](bot-contract-acceptance-runbook.md#pre-tag-ci-recheck)
separately against that decision. Never substitute a local synthetic pass
for any of these records.
