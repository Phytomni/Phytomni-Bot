# Research input-resolution contract fixtures

This directory is the Bot-owned, tracked contract packet for
`research_input_resolution_v1` version `1`. The JSON files are sanitized
copyable goldens for Web/Go consumers. They are not `Accepted` evidence;
see [Bot Ready versus Accepted](../../ops/bot-ready-versus-accepted.md).
For an offline rebuild, run from the repository root with the development
environment active and no API limit overrides. The root `conftest` supplies
synthetic settings required by the imported Bot modules:

```bash
packet=$(mktemp -d)
PHYTOMNI_TESTING=1 python -c '
import conftest
from scripts.generate_research_input_contracts import main
raise SystemExit(main())
' --output "$packet"
diff -ru --exclude=README.md docs/contracts/research-input-resolution "$packet"
```

The generator imports the effective `ApiLimitsConfig`, Research capability
descriptor, and scientific suffix registry. It emits UTF-8 JSON with sorted
keys, two-space indentation, and exactly one trailing newline. `manifest.json`
pins every JSON fixture except itself by relative path and SHA-256 and records
the same trailing-newline rule without recursively hashing the manifest.

## Public request and response

The native Research request is submitted through the existing agent-run
surface (`POST /v1/agents/research/runs`) with `arguments.user_query` and, when
managed uploads are used, an `attachments` array containing opaque
`asset_id` values. The same Research preparation is reached from the
Expert route (`POST /v1/query/route`) and the five supported native/Expert
HTTP forms. A request may also carry the private conversation envelope when
that separately enabled context contract is in use.

`accepted_request.json` illustrates the inputs, not a verbatim HTTP body.
Its `query` maps to `arguments.user_query` and its `idempotency_key` to the
`Idempotency-Key` header. The synthetic asset ids confer no access.

Native submission returns the existing `agent.run` envelope. The status of
the reservation determines the HTTP response, not the fact of replay:

- HTTP `202`, `status: "running"`: a fresh acceptance, an exact replay of
  running work, or a successfully relaunched retry. Poll the same `run_id`.
- HTTP `200`: a terminal replay (`succeeded`, `failed` or `cancelled`).
  Inspect `status`; a failed replay can carry a `failure.http_status_hint`
  of `422` even though the replay itself returned `200`.

`GET /v1/runs/{run_id}`, list, and refresh project the same
public lifecycle fields. Public rows contain status, stage, counts, safe
ordinals/basenames, stable errors, and bounded timing only. They do not
contain the original query, effective query, provider request, grant, exact
object key, bucket, owner, or child request body.

## Idempotency and query grammars

The authenticated caller owns the run and its idempotency keys, even when
using another owner's file. This applies to both native and Expert requests,
including conversation turns. File ownership alone does not grant access to
the run, its cancellation, or a cached turn response.

Outside a conversation, supply an `Idempotency-Key`
of 1–255 visible ASCII characters. A missing or empty key fails with
`research_idempotency_key_required` (`400`); malformed nonempty keys fail
validation with the same code (`422`). Neither creates a run. For conversation
turns, `(conversation_key, turn_id, request_id)` is authoritative. A supplied
header is a validated alias, not a replacement identity. Once bound, the
alias cannot be changed or reused for another turn by the same owner.
A caller cannot use the same key for both a standalone request and a
conversation alias, whichever was accepted first.

For a retry, reuse the original identity and client fingerprint: keep the
original query, ordered managed asset ids, delegated file owner (if any),
locale, interop mode and targets unchanged. A conflicting fingerprint or
a key bound to another request returns `409` `research_idempotency_conflict`.
Use a new identity for a different request.

Bot reserves the parent before launching work. An exact replay skips input
resolution and child submission. A retryable admission failure is different:
Bot revalidates the inputs and can atomically reclaim the failed root under
the **same** `run_id`. Only the successful claimant launches work. A
nonretryable failure remains terminal.

The pure parser recognizes exactly three data forms:

1. a trailing strict JSON object mapping strings to strings after an
   ASCII-case-insensitive `data:` label. If no labeled candidates were found,
   the parser also recognizes an unlabeled suffix keyed by dataset references;
1. a fenced strict JSON object immediately associated with `data:`; and
1. one complete configured-bucket object reference per logical line, with an
   optional ASCII Tab and description hint.

JSON rejects comments, trailing commas, duplicate keys, non-string keys or
values, and trailing structured content. Empty JSON descriptions mean no
hint. Commas, spaces, colons, full-width punctuation, and pipes are not
standalone delimiters. The parser preserves the original Unicode query and
exact source spans; only recognized spans are removed from `effective_query`.
Malformed explicit `data:` syntax fails rather than becoming prose.

## Exact-key trust and limits

Bot checks completed managed assets against the caller or the file owner
identified by an authorized `owner_subject` assertion (`files:delegate`).
Background revalidation uses the same file owner. See the
[attachment contract](../../reference/http-api.md#attachment-invocation-contract).
The server retains request order and uses the
persisted purpose, safe filename, size, media hint, and snapshot. Pasted
dataset references use a configured-bucket, exact-key metadata/use port. The
port performs metadata `HEAD`/snapshot checks only: it has no list, body-read,
write, delete, signed-URL, or credential operation. It rejects other
schemes, traversal, controls, placeholders, missing keys, unsupported suffixes,
duplicates, and bucket/path escapes. The model receives opaque dataset ids,
not storage coordinates.

The checked-in `catalog.json` records Bot defaults and hard ceilings only:

- current user query: `131072` Unicode code points by default, `1048576`
  hard maximum;
- managed document plus dataset references: `64` by default, `256` hard;
- pasted dataset references: `64` by default, `256` hard; and
- all managed plus pasted references: `128` by default, `256` hard.

For a ready Bot, `GET /v1/agents` advertises the configured values under
`research_input_resolution`. Both the individual and combined counts apply.
These values do not establish Web, gateway, storage or end-to-end limits.

Bot checks document conversion against `MAX_UPLOAD_BYTES` (10 GiB per file)
and `MAX_UPLOAD_TOTAL_BYTES` (100 GiB total). These limits do not become
dataset *count* limits, and raising reference counts does not raise upload
concurrency, storage quota, child fan-out, or archive expansion. The
scientific registry is the single source for longest compound suffix matching
and catalog formats; archives are classified but never extracted by input
resolution.

## Lifecycle and failures

The only public nonterminal stages are `input_resolution`, `planning`,
`execution`, and `report_assembly`. A stage is a progress label, not a
success claim. A fresh run reserves `input_resolution`, enters `planning`
only after complete validation, enters `execution` only after a child is
accepted, and enters `report_assembly` only after every required child result
is durable. Terminal `succeeded`, `failed`, and `cancelled` clear the stage.

Failed run records retain `error: "run failed"` and add a bounded `failure`
object containing code, safe message, stage, retryability and HTTP status
hint. A terminal run clears `stage` but keeps the failure stage in
`failure.stage`. Debug mode does not relax redaction.

[`errors/`](errors/) contains one representative projection for each of the
15 stable Research codes. The following groups list the allowed lifecycle
tuples, not every synchronous HTTP validation response.

- `input_resolution`, nonretryable:
  - `400`: `research_idempotency_key_required`
  - `409`: `research_idempotency_conflict`
  - `413`: `research_input_limit_exceeded`
  - `422`: `research_data_block_invalid`, `research_dataset_path_invalid`,
    `research_dataset_not_found`, `research_dataset_duplicate`,
    `research_dataset_format_unsupported`, `research_document_extraction_failed`,
    `research_input_resolution_failed`
  - `503`: `research_input_resolution_unavailable`
- `input_resolution`, retryable: `503` for `research_document_extraction_failed`,
  `research_input_resolution_unavailable` or `research_input_protocol_unavailable`.
- `planning`: [`research_goal_extraction_failed`](errors/research_goal_extraction_failed.json)
  (`422`, nonretryable) when goal JSON remains invalid or empty after one
  internal retry.
- `execution`: `research_run_tracking_failed` (`502`, retryable) or
  `research_cancel_conflict` (`409`, nonretryable).

## Cancellation

`POST /v1/runs/{run_id}/cancel` is owner-scoped and idempotent for an
already cancelled run. A succeeded or failed parent returns `409`
`run_state_conflict`; a lost Research revision check returns `409`
`research_cancel_conflict`.

Cancellation signals local workers and settles the parent by a durable
compare-and-set. Late callbacks cannot reopen the cancelled parent. Bot
releases its claims and attempts to terminate EI jobs only when the last
claim is gone. Remote termination is **best effort**: a cancelled parent
does not prove that a sent or accepted child stopped. Grant revocation
failures leave private recovery work without reopening the parent.

## Direct and relay operation

Direct readiness requires valid cross-limits and construction of the injected
configured-OBS metadata port. Relay-child readiness is fail-closed until an
authenticated, non-stale operator snapshot advertises
`research_object_grant_v1` version `1`, the `relay:research-input` or
`relay:*` scope, and maxima at least as large as this child. The relay
capability fixture is metadata-only. `relay:obs` is unchanged and does not
authorize this lane; MCP schemas and stdio behavior are unchanged.

The operator grant flow is resolve → verify → use → revoke. Resolve accepts
ordered opaque dataset ids and exact references bound to the parent run and
execution fingerprint. Verify rechecks the snapshot and binding. Use
requires exactly one valid grant per pasted reference, strips the sidecar, and
forwards the established Analyst payload. Revoke is idempotent and owner/
fingerprint scoped; foreign, expired, revoked, or changed-snapshot grants
fail closed. No grant route lists objects or returns dataset bodies.

The relay capability cache has a five-minute TTL, a thirty-second failure
refresh cooldown, single-flight refresh, and a ten-second handshake timeout.
The Research work-unit lease is 60 seconds with a 20-second heartbeat and a
bounded recovery scan batch of 32. The dispatch outbox uses a 60-second
lease and mark-before-send; a call crossing `sent` is reconciled or kept
ambiguous rather than blindly retried. Operator grants live for 180 minutes,
rotate inside the final 15 minutes when the unchanged snapshot permits it,
and remain purge-eligible after a 24-hour grace. These timings are runtime
constants, not client controls.

Private resolution, work, outbox, grant, and idempotency state remains under
the parent run retention policy and is explicitly purged in dependency-safe
order at terminal cleanup. Existing run retention defaults are 24 hours for
succeeded rows and 7 days for failed rows. Purge never deletes the user's
uploaded dataset. Expired or revoked grants are the security backstop even
when revoke recovery is delayed.

## Rollout and evidence boundary

There is no `RESEARCH_INPUT_RESOLUTION_ENABLED` feature flag. Mixed versions
fail closed through protocol/capability compatibility. Intended rollout is
Operations/Web persistence and ingress verification, Bot deployment, Web
capability consumption, then development/staging exercises of all three
grammars before production consideration. Production rollout has not been
performed by this packet, and these fixtures do not prove Web, Go, paired
runtime, staging, or production acceptance.

Local acceptance may use development SQLite paths, an existing OBS explicitly
proven non-production, a real configured model, and synthetic objects. If
endpoint ownership cannot be proven non-production.

Record `Needs Verification` and make no network call. Runtime evidence may
retain only
counts, digests, durations, stable codes, sanitized run/task ids, and stage
timelines. Never commit local databases, `.env` files, live responses,
screenshots, credentials, endpoints, buckets, object names, queries, prompts,
paper text, or provider output.

Rollback stops new version-1 submissions, drains safe pending work, reverts
Bot while retaining additive SQLite tables, and lets grants expire/purge. It
does not drop state, delete uploads, narrow Web columns, or claim cancellation
of an ambiguous remote child.

## Relationship to Opt-In Execution Isolation

Reference binding and explicit historical artifact reuse under the opt-in
`genome-execution` generation `1` candidate build on exact authorized versions
and never migrate pre-isolation automatic reuse eligibility. Production
activation remains gated on live verification and consumer sign-off; see the
[acceptance index](../genome-execution/acceptance.md).
