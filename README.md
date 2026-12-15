# Phytomni-Bot

Phytomni-Bot is a Python 3.12-3.14 Model Context Protocol (MCP) server
for plant science research. It exposes domain-specific agents for chat,
literature retrieval, natural-language SQL, bioinformatics workflow
orchestration, review generation, gene function analysis, in-silico
research decomposition, gene networks, and digital design.

The package ships two importable libraries from one wheel:

- `mcp_server_phytomni`: the MCP server and authenticated HTTP API.
- `mcp_client_phytomni`: stdio and HTTP clients, CLI, and result formatters.

## Quick Start

Local development and runs work best on Linux. The examples below use a
Unix shell.

Install with `uv` (recommended):

```bash
uv venv --python=3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev,demo]"
```

Conda or mamba is a secondary path: create the env from
`environment.yml`, then still run `pip install -e ".[dev,demo]"` so the
editable packages and pip-only extras (including the explicit MarkItDown
document-converter extras and Python 3.14-compatible YouTube client) are
installed. See [CONTRIBUTING.md](CONTRIBUTING.md) for the conda
commands. Keep the `environment.yml` Python range
(`python>=3.12,<3.15`); CI exercises 3.12–3.14.

If import-time tooling prints a pydub / ffmpeg `RuntimeWarning`, you can
ignore it — Phytomni-Bot does not require a system ffmpeg install for
normal MCP or HTTP use.

Offline tests need no credentials. For a direct deployment, copy the
template only if you do not already have a local configuration, then set
the required endpoints, credentials and outbound budgets:

```bash
cp -n src/mcp_server_phytomni/config/.env.example \
  src/mcp_server_phytomni/config/.env
```

Before starting either the HTTP or the MCP service, mount a validated
CSS citation SQLite database read-only and set `CITATION_DB_PATH`. See
the [citation database runbook](docs/ops/citation-database-runbook.md#mount-and-environment)
for the build and startup checks. Then run the MCP stdio server:

```bash
python -m mcp_server_phytomni.server
```

Or inspect tools through the bundled CLI:

```bash
phytomni list-tools
phytomni call ChatAgent \
  '{"user_query": "Explain C3 photosynthesis.", "obs_file_list": []}'
```

`phytomni call` prints `formatted.answer` first, then optional tabular /
references / task-metadata blocks. DeepGenome and other background
submit tools need a long-lived `phytomni-api` or MCP server session —
a one-shot `phytomni call` exits the server subprocess and cancels
in-process background work. Details: [CLI Reference](docs/reference/cli.md).

For asynchronous HTTP runs, set `PHYTOMNI_API_URL` and
`PHYTOMNI_API_KEY`. Use `submit` only for routes returning HTTP 202 that
need no extra request headers. For non-conversation Research requests,
use an [HTTP request with an Idempotency-Key](docs/contracts/research-input-resolution/README.md#idempotency-and-query-grammars)
instead. Use the run ID with `status` or `follow`.
`follow` prints the final or latest intermediate Markdown to stdout
and progress to stderr:

```bash
phytomni --api-url http://127.0.0.1:8080 follow run-1
```

DeepGenome keeps a local revisioned report. BriefGene must succeed before
remote analysis; HTTP, MCP `GetTaskStatus`, and the HTTP-backed CLI read
the latest available report. A service restart preserves the last snapshot
but does not resume the in-process coordinator.
See [Architecture](docs/explanation/architecture.md) and the
[DeepGenome contract fixtures](docs/contracts/deep-genome/README.md).

The HTTP API runs as a separate process:

```bash
phytomni-api
phytomni-api-key create --user-id alice --name laptop
```

See [CLI Reference](docs/reference/cli.md) for the installed commands and
[HTTP API](docs/reference/http-api.md) for authentication, polling,
OpenAI-compatible chat, review resume, locale, attachments, Research
input resolution, SSE failure boundaries, and A2UI widgets. Copyable
A2UI goldens for Web/Go consumers live under
[docs/contracts/a2ui/](docs/contracts/a2ui/README.md).

Bot Ready is not Web/Go or staging acceptance. The [Bot contract
acceptance runbook](docs/ops/bot-contract-acceptance-runbook.md) is the
current-SHA procedure.

HTTP `locale` is `en-US` or `zh-CN`. Uploads use `POST /v1/files`, then
`attachments[].asset_id`. Research input resolution and the attachment
matrix are documented on the HTTP API page.

### Capability Boundary

The installed package version is `0.1.4`.

A2UI Chat/Review widgets are always on. Graph progress is available on
HTTP SSE and, for Knowledge / Review / Data / BriefGene, through MCP
`progressToken`. Review interrupt/resume uses a local SQLite
checkpointer. Web/Go integration, DBA/Ops evidence, live backend
acceptance, and production rollout remain separately owned checks.

A2A is opt-in (`PHYTOMNI_A2A_ENABLED=1` plus a public base URL). The
read-only `GET /v1/interop/capabilities` endpoint requires the `agents`
scope. Research and Design opt in per call with
`interop_mode="auto"` or `"required"` plus operator-registered
`interop_targets`; the default `"off"` mode stays local.

- **Capability:** A2A Agent Card and `/a2a` server
  **Current status:** Opt-in core

- **Capability:** Calls to external MCP tools or A2A agents
  **Current status:** Explicit opt-in from Research/Design

- **Capability:** User-scoped memory CRUD API
  **Current status:** Opt-in; bounded read-only recall

Internal `phyto.progress.phase` values are stage labels, not A2A task states.
The A2A status adapter maps task lifecycle state independently. Outbound
delegation and explicit memory remain inactive by default in this release.
When memory is enabled, its agents receive bounded read-only recall from the
authenticated user's namespace; only the explicit CRUD API writes memory.
There is no autonomous `langmem` writer and no embedding or semantic index.

## Available MCP Tools

The kinds below describe MCP calls. Native HTTP runs have their own
[lifecycle](docs/reference/http-api.md): a `202` acknowledges submission;
poll `GET /v1/runs/{run_id}` before consuming the result.

For tools that include `obs_file_list`, pass an empty list (`[]`) when no
document upload is needed. See [MCP Tool Reference](docs/reference/mcp-tools.md)
for detailed argument semantics, async behavior, and demo payload links.
To attach a document through HTTP, complete a resumable `POST /v1/files`
asset and put its `asset_id` in `attachments`. Demo samples live under
[`demo_data/`](demo_data/). Details:
[MCP Tool Reference — Uploading
documents](docs/reference/mcp-tools.md#uploading-documents-for-obs_file_list).

- **Tool:** `ChatAgent`
  **Kind:** sync
  **Required arguments:** `user_query`, `obs_file_list`
  **Purpose:** General plant science chat with optional document context.

- **Tool:** `KnowledgeAgent`
  **Kind:** sync
  **Required arguments:** `user_query`, `obs_file_list`
  **Purpose:** Literature retrieval and RAG-based synthesis.

- **Tool:** `DataAgent`
  **Kind:** sync
  **Required arguments:** `user_query`
  **Purpose:** Natural-language SQL query rewriting and database search.

- **Tool:** `ReviewAgent`
  **Kind:** sync
  **Required arguments:** `user_query`, `obs_file_list`
  **Purpose:** Multi-step literature review and deep research generation.

- **Tool:** `BriefGeneAgent`
  **Kind:** sync
  **Required arguments:** `user_query`
  **Purpose:** Rich gene preamble (introduction + Gene Profiles with Basic
  Genomic Information and four analytical sections) from BI
  annotations and
  literature.

- **Tool:** `AnalystAgent`
  **Kind:** async
  **Required arguments:** `goal_description`, `data_list`, `obs_file_list`
  **Purpose:** Bioinformatics workflow retrieval, planning, submission, and
  status handling.

- **Tool:** `DeepGenomeAgent`
  **Kind:** async
  **Required arguments:** `species_code`, `gene_id`
  **Purpose:** Multi-omics gene function analysis.

- **Tool:** `InSilicoResearchAgent`
  **Kind:** async
  **Required arguments:** `user_query`, `data_list`, `obs_file_list`
  **Purpose:** Decompose papers or research goals into computational tasks.

- **Tool:** `DigitalDesignAgent`
  **Kind:** async
  **Required arguments:** `species_code`, `gene_id`
  **Purpose:** Protein and promoter design workflows.

- **Tool:** `GeneNetworkAgent`
  **Kind:** async
  **Required arguments:** `species_code`, `to_id`
  **Purpose:** Gene network analysis for species and trait ontology IDs.

- **Tool:** `GetTaskStatus`
  **Kind:** sync
  **Required arguments:** `task_id`
  **Purpose:** Non-blocking status lookup for a previously submitted async task.

For an asynchronous MCP submission, read accepted task identifiers from
`execution.tasks[].id`. Poll each with `GetTaskStatus`; a missing identifier
is not a successful submission. Keep the HTTP `run_id` separate.

Identical analysis submissions are fingerprint-deduplicated through
`runtime/task_dedup.py` after a live remote-status check. See
[Architecture](docs/explanation/architecture.md).

## Response Envelope

MCP tool results contain two public blocks by default:

- `formatted`: display data such as `answer`, references, follow-up
  questions and DataAgent tables.
- `execution`: task handles, warnings, artifacts, report state and delivery.

For native HTTP runs these blocks are under `result`. A completed, non-streamed
chat response keeps them at the top level and puts the answer in
`choices[0].message.content`. A pause is not a completed answer.

`raw` is a sanitized, debug-only view. Public consumers should not depend on
it. See [MCP results](docs/reference/mcp-tools.md#response-envelope) and
[HTTP projections](docs/reference/http-api.md#response-projection).

## Architecture

The MCP entrypoint is `src/mcp_server_phytomni/server.py`. The public MCP
surface lives in `src/mcp_server_phytomni/mcp/`, domain implementations live
under `src/mcp_server_phytomni/agents/<domain>/`, and shared runtime,
storage, auth, configuration, and cache helpers live in `runtime/`,
`storage/`, `auth/`, `config/`, `common/`, and `func_cache/`.

For the full package map, dispatch boundary, LangGraph wrapper policy,
configuration ownership, and cache policy, see
[Architecture](docs/explanation/architecture.md).

## Configuration

Local plaintext `src/mcp_server_phytomni/config/.env` takes precedence at
startup; trusted-customer images fall through to an encrypted
`.env.encrypted` envelope plus a runtime license key
(`PHYTOMNI_LICENSE_KEY` env var or `config/.license_key` file). The
project never commits plaintext `.env` files, API keys, OBS credentials,
generated cache databases, or local virtual environments. `.dockerignore`
keeps plaintext `.env` out of customer images so the encrypted envelope
remains the only effective source inside images.

See [Configuration](docs/reference/configuration.md) for required variables,
encrypted envelope behavior, HTTP API settings, cache paths, and e2e
tunables. See [Deployment and Storage](docs/guides/deployment.md) for
customer-image distribution, OBSFS-first storage, scratch path layout, and
startup troubleshooting.

### Customer Relay Mode

A relay-mode child Bot (`PHYTOMNI_RELAY_MODE=1`) holds no operator
endpoints or secrets: it routes every model, retrieval, NL2SQL, BI,
analysis, task, and OBS call through an operator-hosted relay
(`/v1/relay/*`) authenticated with a single `ptm_` key, and roots its OBS
object paths under the operator-assigned `RELAY_USER_ID` tenant namespace
(the operator's OBS relay confines each key to its own namespace). Copy
[`config/.env.customer.example`](src/mcp_server_phytomni/config/.env.customer.example)
to `.env` only if absent. Configure the relay connection, identity and all twelve
[outbound pool settings](docs/reference/configuration.md#outbound-logical-pool-variables).
Relay mode exempts operator endpoints and secrets, not these local budgets.
For the operator side see [HTTP API](docs/reference/http-api.md) and
[Relay Operations](docs/ops/http-api-runbook.md#relay-operations).

## Demo Data and Live E2E

The repository ships deterministic demo fixtures under
[`demo_data/`](demo_data/) and a live business-layer E2E suite under
[`e2e/`](e2e/). The fixtures include one JSON payload per MCP tool plus
small markdown, PDF, xlsx, and FASTA uploads.

Call demo payloads through the CLI:

```bash
phytomni call ChatAgent "$(cat demo_data/payloads/chat_agent.json)"
phytomni call DataAgent "$(cat demo_data/payloads/data_agent.json)"
```

Run the live suite only after `.env` is fully configured:

```bash
PHYTOMNI_RUN_INTEGRATION=1 PHYTOMNI_ALLOW_NETWORK=1 \
  uv run pytest e2e/ -v
```

The live suite is not part of default CI. See
[`e2e/README.md`](e2e/README.md) for the full layout, timeout tunables,
upload handling, and async polling caveats.

## Development

Default tests are offline, secret-free, and network-blocked:

```bash
uv run pytest
```

Run the full offline gate locally. CI also checks multiple Python versions:

```bash
./scripts/validate_local.sh
```

For faster feedback on the active change region:

```bash
make scoped
```

Render registered LangGraph agents as Mermaid for visualization:

```bash
python scripts/visualize_agent_graphs.py --list
python scripts/visualize_agent_graphs.py --agent brief_gene
```

The gate covers secret scanning, compile checks, whitespace, Python
format/lint/type checks, shell/YAML/JSON/Markdown/TOML checks,
`demo_data/` idempotency, and offline pytest. See
[Development](docs/guides/development.md) for the full command matrix, CI scope,
dependency policy, config normalization, and common troubleshooting.

Static-analysis exemptions use a default-deny registry. Temporary records are
migration-only and must converge to zero; apply the non-degradation, no-waiver
test before retaining any directive, and keep only evidence-backed structural
compatibility boundaries under review. See [STYLE.md](STYLE.md#lint-waivers)
for the approval and remediation contract.

## Documentation

- [Architecture](docs/explanation/architecture.md): package layout, MCP
  dispatch,
  LangGraph wrappers, configuration ownership, and cache policy.
- [Agent Graphs](docs/explanation/agent-graphs.md): subgraph registry,
  schema-mismatch
  adapter, graph manifest export, and the visualization command.
- [MCP Tool Reference](docs/reference/mcp-tools.md): public tool arguments,
  sync/async behavior, status polling, and demo payload links.
- [HTTP API](docs/reference/http-api.md): service startup, per-user keys,
  endpoints, polling, retention, and response shape.
- [Bot contract acceptance](docs/ops/bot-contract-acceptance-runbook.md):
  current-SHA focused packet, evidence hashes, gate interpretation, and
  external acceptance boundary.
- [Bot convergence ledger](docs/ops/bot-contract-convergence-ledger.md):
  requirement evidence, five handoff dispositions, and rollback ownership.
- [Bot compatibility register](docs/ops/bot-compatibility-register.md):
  migration bridges that remain gated until paired consumer evidence exists.
- [CLI Reference](docs/reference/cli.md): `phytomni`, `phytomni-api`,
  `phytomni-api-key`, `phytomni-cache`, and `phytomni-task-db`.
- [Configuration](docs/reference/configuration.md): local `.env`, encrypted
  envelopes, API variables, cache paths, and live e2e tunables.
- [Deployment and Storage](docs/guides/deployment.md): encrypted customer
  configuration, OBSFS fallback behavior, and scratch directory policy.
- [Development](docs/guides/development.md): local gates, CI, dependency policy,
  demo fixtures, E2E commands, and troubleshooting.
- [STYLE.md](STYLE.md): naming, docstrings, imports, compatibility rules,
  and repository-specific code style.
- [CHANGELOG.md](CHANGELOG.md): dated release history.
- [CONTRIBUTING.md](CONTRIBUTING.md): setup, local gate, test markers,
  commit convention, and dependency policy.
- [SECURITY.md](SECURITY.md): supported versions, vulnerability
  reporting, and the secret-handling posture.
- [docs/](docs/README.md): the full documentation map.

## License

This project is licensed under the terms specified in [LICENSE](LICENSE).

## Authors

- Shang Xie <xieshang0608@gmail.com>
- Yichao Mao <maoyc_0316@163.com>
- Hu Li <lihu0628@qq.com>
- Xiaofeng Gu <guxiaofeng@caas.cn>

Copyright (c) Biotechnology Research Institute, Chinese Academy of
Agricultural Sciences. 2024-2026. All rights reserved.
