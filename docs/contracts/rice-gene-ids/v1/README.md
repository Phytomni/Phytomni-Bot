# Rice dual gene ID contract fixtures (v1)

These synthetic JSON fixtures freeze the v1 wire contract for returning paired
RAP-DB (`Os..g.......`) and RGAP/MSU (`LOC_Os..g.....`) rice gene identifiers
across tabular Data outputs and cited Knowledge answers.

## Display table versus structured artifact

- The V2 `DataAgent` display table (`tabular`) stays strictly scalar so it
  validates against `TransportNeutralTabular` without dropping the table.
- One-to-many mappings keep the original row count and join multiple target IDs
  in the display cell with `"; "` rather than duplicating rows.
- Full array-valued mappings, input row indices (`row_index`), mapping snapshot
  version (`mapping_version`), and explicit statuses (`matched`, `ambiguous`,
  `unmapped`, `service_error`) travel in the paired JSON artifact
  (`target_kind: "artifact"`).
- When the mapping backend fails (`service_error`), raw input rows remain
  intact and are never discarded or guessed.

## Fixture inventory

- [Data table and artifact](data_table_and_artifact.json): five synthetic rice
  rows covering RAP-DB forward lookup, RGAP/MSU reverse lookup, preserved
  duplicate row, unmapped gene, and one-to-many ambiguity, plus a service-error
  fallback sample.
- [Knowledge cited gene list](knowledge_cited_list.json): cited Markdown answer
  reusing the shared dual-ID mapping while preserving inline `[1]` / `[2]`
  citation markers and excluding genes mentioned only inside reference titles.
