---
name: phytomni-contract-sync
description: >-
  Use when changing a Phytomni HTTP, MCP or CLI contract, polling a run,
  updating contract fixtures, or preparing a Web or Go handoff.
---

# Synchronize a Phytomni contract

Start with the [contract checklist](../../docs/guides/extending-phytomni.md#change-a-public-contract)
and its offline commands. Record the producer, public field path,
consumer and independent test for each change.

1. Compare the native route, MCP tool and CLI separately. Trace default
   and debug output through `src/mcp_client_phytomni/` (including
   `http_client.py` and `main.py`). Check operator probes without copying
   the public route table.
1. For HTTP 202, poll `GET /v1/runs/{run_id}` under the same owner.
   Verify identity, pauses, failures and terminal status independently
   of payload freshness. An acknowledgment is not an answer.
1. Example: for [DeepGenome](../../docs/contracts/deep-genome/README.md),
   compare `result.formatted.metadata.deep_genome.revision` before
   replacing `result.formatted.answer`. Read report state from
   `result.execution.report.state`. MCP status uses
   `formatted.metadata.report_revision`. Check all four cases with
   `tests/unit/test_deep_genome_contract_docs.py` and the guide's route,
   client, CLI and polling tests.
1. Regenerate owned fixtures from their source, not a captured response.
   Label local, CI, live and consumer evidence separately. Never infer
   Web acceptance from JSON alone.

Use synthetic data. This checklist authorizes no external calls, credential
access, commits, pushes or deployments.
