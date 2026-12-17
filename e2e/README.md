# Phytomni-Bot Live Business E2E Suite

These tests call real services over MCP stdio and HTTP. For example,
DeepGenome submits and polls through the native HTTP API. The suite uses
the [demo fixtures](../demo_data/) and requires authorized access to its
configured backends, including the LLM, OBS and analysis platform.

## Why it lives outside `tests/`

The root [`tests/conftest.py`](../tests/conftest.py) installs an
autouse `block_external_http` fixture that raises on any unmarked HTTP,
and the root `[tool.pytest.ini_options]` filters out
`integration`/`network`-marked tests by default. The live suite needs
neither of those constraints — it intentionally calls real services
every run — so it sits in its own directory with its own
[`pyproject.toml`](pyproject.toml) so `pytest e2e/` uses this directory
as the pytest rootdir and skips the root config entirely.

Default `uv run pytest` (the gate, CI) is unaffected: the root
`testpaths = ["tests"]` keeps it from discovering anything here.

## Entry policy

The stdio suite calls [`PhytomniMcpClient.call_tool`](../src/mcp_client_phytomni/client.py).
The HTTP suites exercise the public API with an authenticated client.
A subprocess startup failure fails the smoke test; do not fall back to
handler or agent calls. Offline checks of those layers live in
[server tests](../tests/server/) and [agent tests](../tests/agents/).

## Response shape

- **MCP:** `McpToolResponse.formatted` is the typed display view. The
  [business assertions](helpers/assertions.py) check the answer and, for
  DataAgent, the table. Read task IDs and outputs from the public
  `response.raw_payload["execution"]`. Poll MCP task IDs with `GetTaskStatus`.
- **Chat completions:** read completed answers from
  `choices[0].message.content`. A Review pause requires an action before
  there is a completed answer.
- **Native HTTP:** `202` is a submission acknowledgement. Poll the owner's
  `GET /v1/runs/{run_id}` with the returned run ID. The concurrent DataAgent
  smoke accepts either a synchronous result or a successful polled result;
  failure, cancellation and timeout are not successful answers.
  Check `result.formatted.answer` and, for reports,
  `result.execution.report.state`. A failed run can retain an intermediate
  report.

Neither transport requires the debug-only `raw` block. Offline fixtures
verify response shape; this does not prove live backend acceptance.
See the [HTTP contract](../docs/reference/http-api.md) and
[MCP reference](../docs/reference/mcp-tools.md).

### Citation database lifecycle

The live suite preserves an explicit operator citation database when either
`CITATION_DB_PATH` or `PHYTOMNI_CITATION_DB_PATH` is already configured. When
neither alias is set, the session fixture builds one empty, valid schema-v1
SQLite artifact in its temporary session directory only to satisfy real MCP
and HTTP subprocess startup validation. It does not contain bibliographic
records and does not prove citation enrichment.

Use an operator-built artifact to exercise bibliographic enrichment. E2E runs
without that artifact prove subprocess startup and the rest of the configured
business workflow only; they do not prove bibliographic enrichment.

## Setup

1. Configure the server environment by copying the example `.env` and
   filling in real credentials:

   ```bash
   cp -n src/mcp_server_phytomni/config/.env.example \
      src/mcp_server_phytomni/config/.env
   # edit .env with your API keys, OBS credentials, etc.
   ```

1. Install the optional `demo` extra so the regenerator (and any tests
   that touch the bundled fixtures) can import `openpyxl` and
   `reportlab`:

   ```bash
   uv pip install -e ".[dev,demo]"
   ```

## Run

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
    uv run pytest e2e/ -v
```

The two environment flags mirror the gates set by the root conftest:
even though `e2e/` does not inherit those checks, keeping them in the
invocation is a useful reminder that this command will make real
network and platform calls.

### Reasoning/content normalization evidence

The offline and live evidence helper
[`../scripts/capture_reasoning_normalize.py`](../scripts/capture_reasoning_normalize.py)
records compact before/after JSONL summaries for the narrow provider
fault where a closed `<think>...</think>` block carries the final answer
tail in `reasoning_content` or at the front of `content`.

Fixture mode is deterministic and does not call the network:

```bash
uv run python scripts/capture_reasoning_normalize.py --fixtures
```

Live mode calls the configured provider repeatedly and writes the same
summary shape under `e2e/output/`. A live run only proves that the
normalizer corrected the intermittent fault when a record has
`repaired=true`, a before-state with the answer tail in a tagged field,
and matching MCP/API after-state content. If no live record triggers
repair, the anomaly was not observed in that sample; it is not evidence
that the upstream issue disappeared.

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
    uv run python scripts/capture_reasoning_normalize.py --live --runs 30
```

### Async polling tunables

Tools that return task handles (`AnalystAgent`, `DeepGenomeAgent`,
`InSilicoResearchAgent`, `DigitalDesignAgent`, `GeneNetworkAgent`)
poll via `helpers/polling.py`. Analyst, DeepGenome, DigitalDesign,
GeneNetwork, and InSilico currently accept a live remote `RUNNING`
verdict as `ACCEPTED_WITH_GAPS` because those jobs take 1h-48h; a
success terminal still requires the full report/artifact contract.
Default poll budget is one hour. Override with:

```bash
PHYTOMNI_E2E_POLL_TIMEOUT_SECONDS=7200 \
    uv run pytest e2e/test_analyst_agent_e2e.py -v
```

Additional knobs read by the polling path:

- `PHYTOMNI_E2E_SUBMIT_TIMEOUT_SECONDS` — read timeout budget for the
  initial async-tool submit call (before polling begins; resolved in
  `helpers/client.py`).
- `PHYTOMNI_E2E_TASKS_DB` — path to the `server_tasks.db` that
  `helpers/polling.py` reads, for when the MCP server runs from a
  non-default working directory.
- `PHYTOMNI_E2E_RUN_KA_UPLOAD` — set to `1` to also run the
  KnowledgeAgent uploaded-document variant; skipped by default because
  the CSS search -> LLM fan-out with an attached document or extra KB is
  backend-bound and can exceed 20-30 min on a degraded tier.

### HTTP API e2e

`test_api_http_e2e.py` and `test_concurrent_http_e2e.py` boot
`phytomni-api` and create a per-session key using `helpers/api_server.py`.
The first checks the cutover routes, including all four chat models.
The concurrent smoke uses those four models plus a native DataAgent run.
Both the dedicated Review check and the concurrent HTTP check resume
`phyto-review`'s `input_required` approval pause via
`POST /v1/runs/{thread_id}/resume`; non-review models still require an
immediate completed `choices` response.
Archive and Research acceptance have separate entry points below.
Run only with authorization for live requests:

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
    uv run pytest e2e/test_api_http_e2e.py -v
```

The Web cutover smoke set covers, beyond the four chat completions:

- `test_api_keys_service_token_lifecycle` — POST mint user key → GET
  list → DELETE revoke under the service-token principal (mirrors
  the Web ops 90-day rotation workflow).
- `test_chat_stream_sse_returns_data_lines_and_done` — `stream=true`
  on `phyto-chat` returns `text/event-stream` with `data: {...}\n\n`
  frames and a terminal `data: [DONE]`.
- `test_stream_true_accepts_graph_models` — Knowledge and BriefGene accept
  an SSE handshake; Review uses its separate always-on A2UI path.
- `test_runs_history_self_query_by_dialogue_id` — chat with
  `dialogue_id` persists into `runs` and surfaces via
  `GET /v1/runs?dialogue_id=`.
- `test_runs_history_delegated_user_id_via_service_token` — service
  token can read another user's runs (ops-debug surface).
- `test_files_upload_returns_obs_path` — `POST /v1/files` creates a
  resumable `obs-multipart-v2` upload session using an explicit
  `files:delegate` key and verifies the safe capability/URL projection.

The boot helper sets `PHYTOMNI_API_SERVICE_TOKEN` to a fixture-known
value so admin routes are exercisable without a second uvicorn boot.

To check service startup, model discovery and request rejection without
submitting agent work, select just these tests. The server still needs its
normal startup configuration. Streaming and run-history tests can submit
real chat requests. The upload check creates a multipart session; it
does not verify a completed object.

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
    uv run pytest e2e/test_api_http_e2e.py -v \
    -k "healthz_ok or models_lists_four or auth_rejected_without_key or unknown_model_404"
```

Tunables: `PHYTOMNI_E2E_API_STARTUP_SECONDS` (health-gate budget,
default 120) and `PHYTOMNI_E2E_API_READ_TIMEOUT_SECONDS` (per-request
read timeout, default 3600).

### Result archive delivery e2e

The default nightly archive suite exercises the real `phytomni-api` HTTP
process, `RunRegistry` reconciliation, real OBS manifest/artifact listing,
Zip64 archive publication, authenticated Bot-side ZIP fetch, and the 3x
publication-failure manual-retry state machine for Analyst, Research, Network,
and Design using real synthetic OBS output directories (completes in < 2 min):

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
    uv run pytest e2e/test_remote_run_terminal_payload_e2e.py \
    e2e/test_result_delivery_retry_e2e.py -v
```

The guarded harness (`helpers/delivery_e2e_api.py` /
`helpers/delivery_e2e_server.py`) refuses to start unless integration and
synthetic delivery are explicitly enabled, the failure count is `0` or `3`,
and its task database resolves below `/tmp`. It short-circuits remote HPC
status polling strictly for synthetic `e2e-delivery-child-*` IDs while keeping
report assembly, OBS publishing, and retry transitions real.

To additionally submit the 1h-48h live-HPC terminal acceptance runs (including
V2 managed-attachment uploads for Research), set
`PHYTOMNI_E2E_RUN_LONG_TERMINAL_DELIVERY=1` alongside an extended poll budget:

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
PHYTOMNI_E2E_RUN_LONG_TERMINAL_DELIVERY=1 \
PHYTOMNI_E2E_POLL_TIMEOUT_SECONDS=7200 \
    uv run pytest e2e/test_remote_run_terminal_payload_e2e.py \
    e2e/test_result_delivery_retry_e2e.py -v
```

The live-HPC retry module (`helpers/fault_injected_api.py`) still refuses to
start unless integration is explicitly enabled, the failure count is exactly
three, and its task database resolves below `/tmp`.

### Research input-resolution acceptance

`test_research_input_resolution_e2e.py` is a separate, manually gated HTTP
acceptance for the three approved Research grammars. It uses local disposable
SQLite paths through the existing API helper and requires exactly eleven
operator-approved synthetic object references. It also checks same-key replay,
same-key conflict, the four public stages, terminal settlement, and public
redaction. It does not publish the references or retain response bodies.

Run it only after explicitly proving that the configured OBS, resolver model,
API key, and local service are development/non-production resources. If that
proof is unavailable, leave the result as `Needs Verification` and do not
issue a network call; hostname or a synthetic-looking string alone is not
proof. Production rollout and Web/Go acceptance are outside this suite.

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
PHYTOMNI_E2E_RESEARCH_INPUT=1 \
PHYTOMNI_E2E_RESEARCH_INPUT_OBJECT_REFS="$RESEARCH_SYNTHETIC_REFS_JSON" \
uv run pytest -v e2e/test_research_input_resolution_e2e.py \
  -m 'integration and network'
```

The reference array must contain eleven unique configured-bucket objects in
the approved synthetic namespace; do not place credentials, buckets, URLs,
queries, paper text, or real object names in shell history or evidence. The
only safe evidence is a reference count, SHA-256 digest, sanitized run id,
stable error code, duration, and stage timeline. A scientific child that does
not finish within the configured business timeout remains `Needs Verification`.

### Rerank isolation probe

`test_rerank_probe_e2e.py` isolates the optional external `/v1/score`
rerank hop when `CSS_RERANK_URL` is configured (Route 2 defaults to CSS
built-in `rerank_enable=true`, in which case this probe skips cleanly).
It calls `rerank_documents_with_bisection` with a committed,
desensitized pre-rerank `doc_list` captured from one real retrieve
response ([`fixtures/rerank_seed_docs.json`](fixtures/rerank_seed_docs.json)),
so the search hop is replaced by the fixture and only `/v1/score` makes a
live call. It runs in ~1 s:

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
    uv run pytest e2e/test_rerank_probe_e2e.py -v
```

The fixture keeps only the fields `_rerank_docs` consumes (`chunk_id` /
`title` / `big_content` || `content`); deployment identifiers are
stripped, and one doc carries `big_content` so the probe also covers
the `big_content` precedence branch.

## Layout

```text
e2e/
├── README.md
├── pyproject.toml          # local pytest rootdir config
├── conftest.py                  # session client + OBS publish fixtures
├── fixtures/                       # committed seed payloads for probes
│   └── rerank_seed_docs.json    # desensitized pre-rerank doc_list
├── helpers/
│   ├── api_server.py            # shared phytomni-api uvicorn boot
│   ├── assertions.py            # shared keyword/markdown assertions
│   ├── client.py                # PhytomniMcpClient context manager
│   ├── http_runs.py             # native data and report checks
│   ├── obs_publish.py           # per-session demo_data upload
│   └── polling.py               # async task polling
├── test_*_e2e.py                # per-agent and cross-cutting live checks
├── test_rerank_probe_e2e.py       # rerank hop isolation (fixture-fed)
├── test_concurrent_client_e2e.py  # five chat-like agents over MCP stdio
├── test_concurrent_http_e2e.py    # five chat-like agents over HTTP
└── test_api_http_e2e.py         # live HTTP API (chat surface)
```
