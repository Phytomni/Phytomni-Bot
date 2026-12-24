# DeepGenome report contract fixtures

These four JSON files are synthetic shape goldens for selected fields of
an owner-scoped `GET /v1/runs/{run_id}` response. They are excerpts, not
full responses or MCP envelopes. The offline HTTP tests seed four runs
independently and compare the report state, counters and revisions.
Identifiers, prose and timestamps are illustrative. See
[Bot Ready versus Accepted](../../ops/bot-ready-versus-accepted.md) for the
separate Web/Go, live backend and production checks.

## Reading a report

Keep the HTTP run ID, not an analysis child ID. Read these fields together:

- `status` describes the run, not whether every optional analysis succeeded.
- `result.formatted.answer` contains the best available Markdown.
- `result.execution.report` describes its `state`, `degraded` flag and
  `source_artifact_count`. A final report can still have partial coverage.
- `result.formatted.metadata.deep_genome` contains `stage`, `completeness`,
  `revision`, `updated_at`, `progress`, `degraded` and `failure_count`.
  Counters such as `planned` and `submitted` describe current states, not
  cumulative totals.

Keep the newest visible report per run. A stale or equal revision must
not replace it, but a terminal run status still matters. Over MCP use
the umbrella task ID with [GetTaskStatus](../../reference/mcp-tools.md#gettaskstatus);
its `formatted.metadata.report_revision` is not a flat HTTP result field.

## Report states

- [Running](running.json): BriefGene succeeded. A usable intermediate
  report coexists with an optional failure and outstanding work.
- [Partial final](partial-final.json): at least one analysis succeeded and
  synthesis completed. Show the final answer with a degradation warning.
- [Failed after the profile](failed-with-intermediate.json): all optional
  analyses failed. The last intermediate answer is still useful, not final.
- [BriefGene failed](brief-gene-failed.json): required input failed before
  optional work began. Report state is `none` and the answer is empty.

The coordinator is deliberately in-process. A service restart settles an
orphaned non-terminal umbrella at the documented restart-failure boundary and
retains its latest intermediate snapshot; this fixture set does not promise a
durable worker or background processing outside the Bot process.

## Relationship to Opt-In Execution Isolation

Isolated `genome-execution` generation `1` and `genome-delivery` `1.0.0`
contracts are tracked separately and remain **disabled by default** pending
live verification and cross-repo sign-off. Existing DeepGenome response shapes
and `RunSnapshot` fields remain unchanged for unconfirmed consumers; see the
[acceptance index](../genome-execution/acceptance.md).
