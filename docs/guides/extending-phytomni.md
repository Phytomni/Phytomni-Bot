# Extending Phytomni-Bot

Start with the [design and review requirements](../../CONTRIBUTING.md#before-you-change-behavior).
Identify which callers should see the change. A graph, a published MCP
tool, a native HTTP agent and a chat model are different things. The
server paths below are relative to `src/mcp_server_phytomni/`. Run the
offline examples from the repository root.

For an assisted review, open the relevant project checklist:
[agent development](../../skills/phytomni-agent-development/SKILL.md),
[contract synchronization](../../skills/phytomni-contract-sync/SKILL.md)
or [configuration](../../skills/phytomni-config-sync/SKILL.md).
These files live in the repository. Automatic discovery depends on the
client and its configuration.

## Add or change an agent

1. Put domain logic, state and graph construction in `agents/<domain>/`.
   Expose an async wrapper that uses the shared configuration, runtime
   and storage helpers. Keep handlers small. The [graph catalog](../explanation/agent-graphs.md)
   describes reusable subgraphs; adding a graph there does not publish a tool.
1. For MCP, define the name, request model and description in
   `mcp/schemas.py`. Connect `TOOL_ARGUMENT_MODELS` and `TOOL_HANDLERS`
   in `mcp/app.py` to `mcp/handlers.py`. Exercise validation, execution
   and the public result, including failures.
1. Check who else sees the definition. `AGENT_TOOL_DEFINITIONS` feeds
   tool discovery, the Expert router and the A2A catalog when enabled.
   Explain when to use a tool and how to distinguish its nearest
   competitors. Check existing tools for [routing regressions](../../evaluation/agent_routing/README.md).
   Keep status lookup out of Expert selection.
1. For native HTTP, check the slug map in `api/app.py` and the independent
   capability declarations in `api/agent_capabilities.py`. Review the
   [capability snapshot](../contracts/agents/capabilities.json) and its
   test digest against the actual response. Adding a model alias,
   enabling streaming or returning a background acknowledgment requires
   a separate decision for each behavior.
1. Update the tool and argument tables in the [README](../../README.md)
   and [MCP reference](../reference/mcp-tools.md). Change generated demo
   inputs at their [source](../../demo_data/scripts/generate_demo_data.py),
   regenerate and inspect the diff. Check affected client paths below.

Run the router tests in a separate process. HTTP application setup
disables package log propagation, which can affect log capture in
subsequent tests in the same process.

```bash
uv run pytest tests/agents/test_expert_router.py
uv run pytest \
  tests/server/test_tool_schemas.py tests/server/test_tool_dispatch.py \
  tests/server/test_api_agent_runs.py tests/server/test_agent_capabilities.py \
  tests/unit/api/a2a/test_catalog.py
```

## Change a public contract

Trace a real response from the handler through formatting and the
transport to the consuming code in `src/mcp_client_phytomni/`. Test the
default response without debug fields. Check the [MCP](../reference/mcp-tools.md),
[HTTP](../reference/http-api.md) and [CLI](../reference/cli.md) projections
separately. Keep the route inventory in the HTTP reference and link to it
from [operational probes](../ops/http-api-runbook.md).

For an asynchronous HTTP run, verify that the client follows the same
owner and run ID from acknowledgment to completion. Test a pause,
a failed run and a stale report independently. For example, a terminal
status still matters when the [DeepGenome report](../contracts/deep-genome/README.md)
revision has not changed.

Use the relevant [contract directory](../contracts/). Follow its generation
instructions where provided, including the manifest for
[research inputs](../contracts/research-input-resolution/README.md).
Compare sanitized examples with an independent route or client test.
Hand off the exact revision, examples, results and outstanding checks.
Only the consuming team can confirm [external acceptance](../ops/bot-ready-versus-accepted.md).

```bash
uv run pytest \
  tests/server/test_api_runs_status.py tests/unit/test_docs_consistency.py \
  tests/unit/client/test_http_client.py tests/unit/client/test_http_commands.py \
  tests/unit/e2e/test_polling.py tests/unit/e2e/test_concurrent_http.py
```

## Change a setting

Define non-secret values in the owning `config/models/` class and load
secrets through `config/settings.py`. Keep [configuration](../reference/configuration.md)
and placeholder templates consistent with requiredness, units, limits
and relay behavior. Obtain approval before touching protected settings,
templates or workflows. Never use real credentials in examples.

- **Required:** update the appropriate list in `config/required_env.py`.
  Supply dummy values in the root `conftest.py` before package imports.
  Check direct and relay startup and the nightly configuration checks.
- **Optional:** document the default and test absence as well as an
  override. Do not turn an optional variable into a deployment requirement.
- **Stdio:** test what actually reaches the server subprocess. The client
  builds its forwarding list from required names and selected optional
  names. An environment alias accepted by a model need not be forwarded.

```bash
uv run pytest \
  tests/unit/config/test_required_env.py tests/unit/config/test_defaults.py \
  tests/unit/client/test_client_helpers.py \
  tests/unit/scripts/test_check_ci_config.py \
  tests/unit/test_e2e_nightly_workflow_contract.py
```

Add tests for the particular behavior and failure cases. These examples
are starting points; use the [local quality gate](development.md#local-quality-gate)
for the complete change.
