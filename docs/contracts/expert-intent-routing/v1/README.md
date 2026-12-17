# Expert intent routing and turn timing contract fixtures (v1)

These synthetic JSON fixtures freeze the v1 contract for distinguishing
consultation (`advice`), missing-input clarification (`clarify`), and explicit
long-running execution (`execute`) across auto-routed turns, together with
stage-separated latency measurements.

## V2 lifecycle and reason-code encoding

- Intent is encoded into the existing `ExecutionContextStageV2.route_reason_code`
  field (`INTENT_ADVICE`, `INTENT_CLARIFY`, `INTENT_EXECUTE`) and accompanied by
  a sanitized public `decision_note`, preserving `ExecutionContextStageV2`
  without breaking `extra="forbid"`.
- Consultation (`advice`) and clarification (`clarify`) complete as normal
  terminal executions (`status: "succeeded"`) with zero delegated long-running
  child tasks.
- When `advice` encounters a restricted `allowed_tools` set that excludes
  `ChatAgent`, routing falls back to an allowed lightweight read-only agent
  (such as `KnowledgeAgent`) or returns an explicit restricted refusal.

## Timing separation

- Stream keep-alive heartbeats never count toward `first_meaningful_text_ms`.
- An HTTP `202` acknowledgement records `accepted_ms` only (`delivered_ms` stays
  `null` and `completed` stays `false`).
- Failed, timed-out, or disconnected runs are never marked `completed` and
  remain in the benchmark denominator.

## Fixture inventory

- [Intent outcomes](intent_outcomes.json): five synthetic routing cases
  covering `advice`, `clarify`, `execute`, restricted fallback, and restricted
  refusal.
- [Stream and timing samples](stream_and_timing_samples.json): four synthetic
  timing records covering heartbeat-before-text, HTTP 202 acceptance, terminal
  delivery, and failed or disconnected turns.
