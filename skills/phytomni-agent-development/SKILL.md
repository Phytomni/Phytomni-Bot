---
name: phytomni-agent-development
description: >-
  Use when adding or changing a Phytomni agent, MCP tool, Expert routing
  description, HTTP agent slug or published capability.
---

# Develop a Phytomni agent

Use the [extension guide](../../docs/guides/extending-phytomni.md#add-or-change-an-agent)
for design, implementation and offline test commands. Server paths start
at `src/mcp_server_phytomni/`.

1. List intended callers and exclusions. A reusable graph in
   `graphs/defaults.py` does not register a tool.
1. Trace `PhytomniAgents`, the request model and `AGENT_TOOL_DEFINITIONS`
   through the two dispatch maps. Contrast the description with competing
   tools. Check `agent_openai_tool_specs()`, the Expert tool set and
   `api/a2a/catalog.py` for unintended exposure.
1. Compare `api/app.py:_AGENT_SLUG_TO_TOOL` with `_CAPABILITIES`,
   `_TOOL_TO_AGENT_SLUG` and the query classification in
   `api/agent_capabilities.py`. Review snapshot and digest changes as
   contract changes, not routine test repairs.
1. Report the affected examples, test results and unverified consumers.

For a synchronous native agent, keep
`src/mcp_server_phytomni/public_agent_catalog.py` synchronous and leave chat
aliases and streaming unchanged. Check schema rejection as well as a
successful call. Use synthetic inputs only. This guide grants no permission
to access credentials, publish or deploy.
