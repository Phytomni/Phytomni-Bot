# Command Line Reference

Phytomni-Bot installs five console scripts from `pyproject.toml`.
Operational commands that deal with credentials print secrets only when
explicitly documented below.

## `phytomni`

`phytomni` is the bundled stdio MCP client. It starts the MCP server
subprocess, lists tools, and calls one tool with a JSON object.

```bash
phytomni list-tools
phytomni call ChatAgent '{"user_query":"Explain C3 photosynthesis.","obs_file_list":[]}'
```

Use `--server` to point the client at another Python module, Python file,
or JavaScript file:

```bash
phytomni --server mcp_server_phytomni.server list-tools
```

The `call` subcommand prints the formatted answer first. When the
envelope includes structured blocks, it also prints:

- a TSV table for DataAgent `tabular` headers/rows
- a numbered list for cited-tool `references`

Do not parse task IDs or failures from the printed metadata line. Use
the Python client's `response.raw_payload["execution"]` for operational
fields, including `tasks` and `output_dirs`.

For Research and Design, read the optional `interop` summary from
`response.formatted.metadata` when `interop_mode` is `auto` or `required`.
It contains only
the operator target id, transport kind (`mcp` / `a2a`), capability, status,
and bounded latency. A `degraded_interop=true` token means `auto` could not
obtain external evidence and continued with the local Analyst path; in
`required` mode an unavailable or failed peer is reported as a failed
submission. Use the same JSON controls in the CLI call as on MCP/HTTP:

```bash
phytomni call InSilicoResearchAgent \
  '{"user_query":"Summarize the paper.","data_list":{},"obs_file_list":[],"interop_mode":"auto","interop_targets":["mcp-peer"]}'
```

DeepGenome (and other agents that continue work after returning a
`task_id`) need a long-lived process: run `phytomni-api` or keep an MCP
server session open, then poll with `GetTaskStatus`. A one-shot
`phytomni call` starts the server as a subprocess and exits after the
tool returns, which cancels in-process background workflows.

### HTTP asynchronous runs

The HTTP run commands use the long-lived `phytomni-api` service. Set the API
base URL and the per-user API key in the environment; the key is deliberately
not accepted as a command-line option:

```bash
export PHYTOMNI_API_URL=http://127.0.0.1:8080
export PHYTOMNI_API_KEY=ptm_...
```

The `--api-url` option overrides `PHYTOMNI_API_URL` for one invocation:

```text
phytomni [--api-url URL] submit <agent> '<arguments-json>'
phytomni [--api-url URL] status <run_id>
phytomni [--api-url URL] follow <run_id> [--poll-interval 5.0] [--wait-timeout
3600.0]
```

`submit` expects an asynchronous `202`. It does not set `Idempotency-Key`;
submit non-conversation [Research requests](../contracts/research-input-resolution/README.md#idempotency-and-query-grammars)
directly over HTTP with that header instead. For supported submissions,
the CLI writes the accepted run ID to
stdout and initial status and task information to stderr. Use the run ID,
not a child task ID, for `status` and `follow`.

`status` reads one snapshot. `follow` polls until success, failure,
`input_required` or a local deadline. A pause requires a separate action.
The HTTP-backed CLI prints the best available answer to stdout, or a status
line if none is available. Progress, degradation and any public failure
count go to stderr.

For DeepGenome, read `result.formatted.answer` together with
`result.execution.report.state` and `result.formatted.metadata.deep_genome`.
A stale or equal revision cannot replace a visible report. Run status
can still settle independently, so failure can leave an intermediate
report on stdout. The CLI never polls child tasks. See the
[report examples and restart boundary](../contracts/deep-genome/README.md).

Exit codes: **0 success, 1 task failure, 2 client error, 3 local timeout**.
A cancelled run is unsuccessful (exit `1`). A successful status lookup or
pause is not proof of completed analysis.
The monotonic timeout does not cancel the remote run.

Live backend tests and remote-ref publication are deployment-owner activities
separate from the local CLI smoke; this reference does not claim production or
cross-repository acceptance.

### Claim-evidence verification and readback

`phytomni call` and `phytomni submit` accept explicit C3 v2 verification flags
for `KnowledgeAgent` (`knowledge`), `BriefGeneAgent` (`brief_gene`), and
`ReviewAgent` (`review`):

```text
--verification-mode {auto,all,selected}
--verification-section SECTION_ID   (repeatable)
--verification-quote QUOTE          (repeatable)
--verification-claim-id CLAIM_ID    (repeatable)
--verification-supplement
--verification-recheck-of VERIFICATION_ID
```

`--verification-recheck-of` cannot be combined with `--verification-mode`,
target flags, `--verification-supplement`, or business tool arguments; omit
the JSON arguments object (or pass `{}`). `status` and `follow` accept
`--execution-id EXECUTION_ID` to fetch authorized Execution V2 target-content
claim-evidence references.

Synthetic examples (no real user material, keys read from environment only):

```bash
phytomni call KnowledgeAgent \
  '{"user_query":"Compare OsSYN1 phenotypes.","obs_file_list":[]}' \
  --verification-mode selected \
  --verification-section sec-results

phytomni submit knowledge '{}' \
  --verification-recheck-of ver-s5-001

phytomni status run-example --execution-id exec-s5-001
```

In Python, `mcp_client_phytomni.claim_reader.read_verified` verifies reference
bundles strictly in either `mode="stream"` or `mode="page"` (validating
`content_sha256`, byte length, counts, pagination continuity, and two-table
invariants) and cleans up temporary spill files on exit or error.

The CLI verification summary line separates checked claims from supported
claims and never emits `verification=complete` while running, unavailable,
incomplete, `not_requested`, or waiting on `pending_fetch` (emitted on one
line; wrapped here for readability):

```text
verification=complete claims=6 checked=4 supported=1 contradicted=2
  conflict=1 unsupported=1 inaccessible_citations=1 no_checkable_material=1
```

Under **D32**, `inaccessible_citations=<N>` discloses original citations that
remained unverified even when `check_status` reached `complete` (`checked=`
never implies `supported=`). `no_checkable_material=<N>` marks
database-annotation-only claims (E1), distinct from `unsupported`.

For full response models, use `mcp_client_phytomni.client.PhytomniMcpClient`
from Python.

## `phytomni-api`

`phytomni-api` starts the authenticated FastAPI service.

```bash
phytomni-api
```

It exposes no CLI flags. Bind host, port, stores, rate limit, and run TTLs
come from environment variables documented in
[Configuration](configuration.md). Endpoint behavior is documented in
[HTTP API](http-api.md), and operational procedures live in
[HTTP API Operations Runbook](../ops/http-api-runbook.md).

## `phytomni-api-key`

`phytomni-api-key` manages the per-user HTTP API key store.

```bash
phytomni-api-key create --user-id alice --name laptop
phytomni-api-key create --user-id alice --name short-lived --expires-days 30
phytomni-api-key create --user-id cust --scope relay:llm --scope relay:css-search
phytomni-api-key list
phytomni-api-key list --user-id alice
phytomni-api-key revoke --prefix ptm_xxxxxxxx
```

`create` prints the plaintext key exactly once. Store it immediately; the
database keeps only a salted PBKDF2-HMAC-SHA256 hash and the plaintext is
not recoverable.

`--scope` (repeatable) restricts the key to specific services. A
scope-less key keeps full access to the agent routes, but the relay
routes (`/v1/relay/*`) require an explicit `relay:<service>` (or
`relay:*`) scope and deny scope-less keys. Use it to issue a relay
customer key limited to the services it may reach, e.g.
`--scope relay:llm` for model calls or `--scope relay:obs` for object
storage (the OBS relay confines each `relay:obs` key to its own tenant
namespace).

`list` prints non-secret metadata only, including each key's scopes.
`revoke` disables an active key by its public prefix.

## `phytomni-cache`

`phytomni-cache` manages the local SQLite-backed function cache.

```bash
phytomni-cache stats
phytomni-cache purge
phytomni-cache purge --func-id agents.chat.service:_run_chat_completion_cached
phytomni-cache reexpire --ttl 7776000
phytomni-cache reexpire --permanent --func-id agents.data.nl2sql:_execute_nl2sql_cached
phytomni-cache purge-expired
```

Use `--db-path` before the subcommand to operate on a non-default cache
database:

```bash
phytomni-cache --db-path /var/lib/phytomni/func_cache.sqlite stats
```

The default cache path is `PHYTOMNI_CACHE_DB` when set, otherwise
`.cache/phytomni/func_cache.sqlite` relative to the current working
directory.

## `phytomni-task-db`

`phytomni-task-db` prepares a DeepGenome task database for an older binary
that cannot read the child tables. It requires an explicit existing SQLite
file, creates a sibling backup through SQLite's backup API, verifies both
databases with `PRAGMA integrity_check`, and removes remote-task and section
rows in one transaction:

```bash
phytomni-task-db prepare-deep-genome-rollback --db /var/lib/phytomni/server_tasks.db
```

The command refuses persisted nonterminal DeepGenome work with exit code `2`.
After the service has been stopped and that loss is acknowledged, pass
`--mark-nonterminal-failed`; this records a fixed failure reason, clears any
stale final report, preserves the intermediate report, and then removes the
child rows:

```bash
phytomni-task-db prepare-deep-genome-rollback \
  --db /var/lib/phytomni/server_tasks.db \
  --mark-nonterminal-failed
```

Successful preparation returns exit code `0` and prints only database paths
and deletion counts. Invalid paths or SQLite failures return exit code `1`.

## Isolated Delivery Compatibility Boundary

The official Python HTTP client and CLI preserve existing command surfaces and
exit codes. When communicating with isolated `genome-delivery` endpoints, the
client advertises explicit capability headers only when confirmed compatible
and strips transport-private keys from returned views. Production activation
remains opt-in and gated on live verification and consumer sign-off; see the
[acceptance index](../contracts/genome-execution/acceptance.md).
