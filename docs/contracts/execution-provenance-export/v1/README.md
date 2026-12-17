# Execution provenance and cutoff export contract fixtures (v1)

These synthetic fixtures freeze the unified v1 schema for offline idempotent
run-and-delivery exports and effective model, relay, and rerank provenance
records.

## Correlation headers and identifiers

- Inbound Web callers may pass a sanitized `X-Web-Request-Id` header. The Bot
  persists it as `web_request_id` alongside its own generated `bot_request_id`
  while keeping the `X-Request-Id` response header bound to `bot_request_id`.
- Outbound Bot-to-Relay requests carry a user-free `X-Phytomni-Call-Id` header
  echoed in relay responses so requested, bound, upstream-reported, and
  deployment-verified model fields join by `call_id` rather than timestamp
  heuristics.
- Exports omit raw prompts, full responses, credentials, and raw upstream URLs.

## Cutoff export semantics

- Compute outcome (`compute_status`), result delivery (`delivery_status` and
  `delivery_failure_category`), and human intervention (`human_intervention`)
  are separate columns.
- Accepted runs are deduplicated idempotently by `(execution_id, event_seq)` or
  `(run_id, event_seq)`. Rejected submissions are recorded separately under
  `admission_state: "rejected"`.
- Runs still executing or in an unknown state at `cutoff_at` remain in the
  export.

## Fixture inventory

- [Cutoff JSONL export](run_delivery_cutoff_export.jsonl): five accepted runs
  (two succeeded, one compute-succeeded with delivery failure, one unknown, one
  running at cutoff) plus one rejected submission.
- [Effective config and rerank](effective_config_and_rerank.json): A-to-B-to-C
  model verification, missing deployment manifest (`unverified`), and two-layer
  internal/external rerank policy versus effective state (including degraded
  auto fallback).
