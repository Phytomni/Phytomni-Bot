# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Synthetic CSS citation database artifacts for unit tests."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from mcp_server_phytomni.agents.shared import (
    citation_database,
    citation_enrichment,
)
from mcp_server_phytomni.agents.shared.citation_database import (
    CITATION_DATABASE_SCHEMA,
    CITATION_RECORD_FIELDS,
    CITATION_SCHEMA_VERSION,
    CitationBuildMetadata,
    CitationLookupResult,
)


def install_inline_citation_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run production SQLite lookup synchronously behind its async seam."""
    sync_lookup = getattr(citation_database, "_lookup_citation_records")

    async def lookup(file_ids: list[str]) -> CitationLookupResult:
        unique_ids = tuple(dict.fromkeys(file_ids))
        return sync_lookup(unique_ids)

    monkeypatch.setattr(
        citation_enrichment,
        "lookup_citation_records",
        lookup,
    )


def install_failed_integrity(
    citation_database_module: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Substitute only the final SQLite integrity result."""
    real_connect = getattr(citation_database_module, "_connect_read_only")

    class _IntegrityConnection:
        """Delegate all connection work except the integrity pragma."""

        def __init__(self, connection: sqlite3.Connection) -> None:
            """Store the real read-only connection."""
            self._connection = connection

        def execute(self, query: str, *args: Any) -> Any:
            """Replace only the final integrity result."""
            if query == "PRAGMA integrity_check":
                return self._connection.execute("SELECT 'not ok'")
            return self._connection.execute(query, *args)

        def close(self) -> None:
            """Close the real read-only connection."""
            self._connection.close()

    monkeypatch.setattr(
        citation_database_module,
        "_connect_read_only",
        lambda path: _IntegrityConnection(real_connect(path)),
    )


def assert_citation_metadata_counts(
    metadata: CitationBuildMetadata,
    expected_counts: Mapping[str, int],
    *,
    record_count: int | None = None,
    mapping_count: int | None = None,
) -> None:
    """Assert build_info counts plus table-consistency equations."""
    assert metadata.counts == dict(expected_counts)
    assert sum(metadata.counts.values()) == metadata.mapping_count
    assert metadata.record_count <= metadata.mapping_count
    if record_count is not None:
        assert metadata.record_count == record_count
    if mapping_count is not None:
        assert metadata.mapping_count == mapping_count


def create_valid_citation_database(
    path: Path,
    *,
    records: Sequence[Mapping[str, str | None]] = (),
    mappings: Sequence[Mapping[str, str | None]] = (),
    kb_id: str = "test-kb",
) -> Path:
    """Create one CSS-layout test artifact and return its path."""
    connection = sqlite3.connect(path)
    try:
        connection.executescript(CITATION_DATABASE_SCHEMA)
        _insert_records(connection, records)
        status_counts = _insert_mappings(connection, records, mappings)
        connection.execute(
            "INSERT INTO build_info (kb_id, created_utc, counts_json) "
            "VALUES (?, ?, ?)",
            (
                kb_id,
                "2026-12-08T00:00:00+00:00",
                json.dumps(
                    dict(status_counts),
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            ),
        )
        connection.execute(f"PRAGMA user_version={CITATION_SCHEMA_VERSION}")
        connection.commit()
    finally:
        connection.close()
    return path


def _insert_records(
    connection: sqlite3.Connection,
    records: Sequence[Mapping[str, str | None]],
) -> None:
    """Insert test records using the canonical serving columns."""
    columns = ("file_id", *CITATION_RECORD_FIELDS)
    placeholders = ",".join("?" for _ in columns)
    for record in records:
        connection.execute(
            f"INSERT INTO citation_records ({','.join(columns)}) "
            f"VALUES ({placeholders})",
            tuple(record.get(column) for column in columns),
        )


def _insert_mappings(
    connection: sqlite3.Connection,
    records: Sequence[Mapping[str, str | None]],
    mappings: Sequence[Mapping[str, str | None]],
) -> Counter[str]:
    """Insert explicit document mappings plus defaults for test records."""
    status_counts: Counter[str] = Counter()
    seen_ids: set[str] = set()
    rows_to_insert: list[
        tuple[str, str | None, str | None, str | None, str | None]
    ] = []
    for mapping in mappings:
        doc_id = str(mapping["doc_id"])
        seen_ids.add(doc_id)
        match_status = (
            str(mapping["match_status"])
            if mapping.get("match_status") is not None
            else "unmatched"
        )
        status_counts[match_status] += 1
        rows_to_insert.append(
            (
                doc_id,
                mapping.get("css_status", "COMPLETED"),
                mapping.get("source_key"),
                mapping.get("old_file_id"),
                match_status,
            )
        )
    for record in records:
        file_id = str(record["file_id"])
        if file_id in seen_ids:
            continue
        seen_ids.add(file_id)
        status_counts["doi"] += 1
        rows_to_insert.append((file_id, "COMPLETED", None, file_id, "doi"))
    connection.executemany(
        "INSERT INTO document_mapping "
        "(doc_id, css_status, source_key, old_file_id, match_status) "
        "VALUES (?, ?, ?, ?, ?)",
        rows_to_insert,
    )
    return status_counts
