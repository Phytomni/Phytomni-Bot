# Network candidate snapshot contract fixtures (v1)

These synthetic JSON fixtures freeze the v1 contract for preserving full
pre-cutoff gene-network candidate rankings, tie handling, alias deduplication,
exclusion reasons, and manual additions prior to the top-20 selection step.

## Snapshot coverage and provenance rules

- When the upstream analysis service provides the complete pre-cutoff table,
  `coverage` is `"full"` and `raw_candidates` preserves every original row
  (including rank 21 and beyond) with `raw_rank`, `score`, `tie_group`,
  `selection_status`, and `exclusion_reason`.
- Existing `top20_gene_ids` ordering stays backward compatible.
- Manual candidate additions record `source`, `added_at`, and `rationale`, and
  must leave `model_raw_rank` as `null` rather than fabricating a model rank.
- When upstream only supplies an already-truncated top-20 table, `coverage`
  must be `"partial"` with an explicit `missing_scope_note`.

## Fixture inventory

- [Candidate snapshot](candidate_snapshot.json): a 22-candidate `full_snapshot`
  (covering rank 21 exclusion, ties, duplicate alias map, preserved top-20
  list, and manual additions) plus a `partial_snapshot` truncated-upstream
  example.
