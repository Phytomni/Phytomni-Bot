# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Read-only runtime access to a validated citation SQLite artifact."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, NoReturn

from ...config import CitationConfig
from .citation_metadata import CITATION_RECORD_FIELDS

CITATION_SCHEMA_VERSION = 0
CITATION_LOOKUP_BATCH_SIZE = 900
CITATION_APPLICATION_TABLES = frozenset(
    {"citation_records", "document_mapping", "build_info"}
)

_RECORD_COLUMNS = (
    ("file_id", "TEXT", 1, 1),
    *((field, "TEXT", 0, 0) for field in CITATION_RECORD_FIELDS),
)
_DOCUMENT_MAPPING_COLUMNS = (
    ("doc_id", "TEXT", 1, 1),
    ("css_status", "TEXT", 0, 0),
    ("source_key", "TEXT", 0, 0),
    ("old_file_id", "TEXT", 0, 0),
    ("match_status", "TEXT", 0, 0),
)
_BUILD_INFO_COLUMNS = (
    ("kb_id", "TEXT", 0, 0),
    ("created_utc", "TEXT", 0, 0),
    ("counts_json", "TEXT", 0, 0),
)
_KEYED_TABLE_PKS = (
    ("citation_records", "file_id"),
    ("document_mapping", "doc_id"),
)
CITATION_BUILD_INFO_FIELDS = tuple(column[0] for column in _BUILD_INFO_COLUMNS)

CITATION_DATABASE_SCHEMA = """
CREATE TABLE citation_records (
    file_id TEXT NOT NULL PRIMARY KEY,
    au TEXT,
    ti TEXT,
    so TEXT,
    vl TEXT,
    bp TEXT,
    ep TEXT,
    ar TEXT,
    py TEXT,
    di TEXT,
    dl TEXT,
    pm TEXT
) WITHOUT ROWID;
CREATE TABLE document_mapping (
    doc_id TEXT NOT NULL PRIMARY KEY,
    css_status TEXT,
    source_key TEXT,
    old_file_id TEXT,
    match_status TEXT
) WITHOUT ROWID;
CREATE TABLE build_info (
    kb_id TEXT,
    created_utc TEXT,
    counts_json TEXT
);
"""


@dataclass(frozen=True, slots=True)
class CitationBuildMetadata:
    """Validated singleton build metadata attached to a citation artifact."""

    schema_version: int
    kb_id: str
    created_utc: str
    counts: dict[str, int]
    record_count: int
    mapping_count: int


class CitationDatabaseError(RuntimeError):
    """Bounded, path-free base error for citation database serving."""

    code: str

    def __init__(self) -> None:
        """Expose only the stable remediation message to callers."""
        super().__init__(f"{self.code}: verify CITATION_DB_PATH")


class CitationDatabaseConfigurationError(CitationDatabaseError):
    """The optional citation artifact path was not configured."""

    code = "citation_db_configuration_missing"


class CitationDatabaseArtifactError(CitationDatabaseError):
    """The configured citation artifact cannot be used as a regular file."""

    code = "citation_db_artifact_unavailable"


class CitationDatabaseFormatError(CitationDatabaseError):
    """The artifact is not a readable SQLite database."""

    code = "citation_db_invalid_sqlite"


class CitationDatabaseSchemaError(CitationDatabaseError):
    """The SQLite version or table layout does not match the CSS schema."""

    code = "citation_db_schema_mismatch"


class CitationDatabaseMetadataError(CitationDatabaseError):
    """The singleton artifact metadata fails its count invariants."""

    code = "citation_db_metadata_mismatch"


class CitationDatabaseIntegrityError(CitationDatabaseError):
    """SQLite's integrity check did not report a healthy artifact."""

    code = "citation_db_integrity_failed"


class CitationDatabaseLookupError(CitationDatabaseError):
    """A bounded read-only citation lookup could not complete."""

    code = "citation_db_lookup_failed"


ERROR_CODE_BY_CLASS = {
    CitationDatabaseConfigurationError: "citation_db_configuration_missing",
    CitationDatabaseArtifactError: "citation_db_artifact_unavailable",
    CitationDatabaseFormatError: "citation_db_invalid_sqlite",
    CitationDatabaseSchemaError: "citation_db_schema_mismatch",
    CitationDatabaseMetadataError: "citation_db_metadata_mismatch",
    CitationDatabaseIntegrityError: "citation_db_integrity_failed",
    CitationDatabaseLookupError: "citation_db_lookup_failed",
}


@dataclass(frozen=True, slots=True)
class CitationLookupResult:
    """Complete lookup projection for requested citation record IDs."""

    records: Mapping[str, Mapping[str, str | None]]
    outcome: Literal["complete"] = "complete"


@lru_cache(maxsize=1)
def resolve_citation_database_path() -> Path:
    """Return the configured regular-file artifact without opening SQLite."""
    raw_path = CitationConfig().CITATION_DB_PATH
    if raw_path is None:
        raise CitationDatabaseConfigurationError()
    return _normalize_database_path(Path(raw_path))


def validate_citation_database(
    path: Path | None = None,
) -> CitationBuildMetadata:
    """Validate one citation artifact via a read-only SQLite connection."""
    database_path = (
        resolve_citation_database_path()
        if path is None
        else _normalize_database_path(path)
    )
    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_only(database_path)
        return _validate_connection(connection)
    except (sqlite3.Error, OSError):
        raise CitationDatabaseFormatError() from None
    finally:
        if connection is not None:
            connection.close()


async def lookup_citation_records(
    file_ids: Sequence[str],
) -> CitationLookupResult:
    """Fetch canonical records with short-lived, parameterized SQLite reads."""
    unique_ids = tuple(dict.fromkeys(file_ids))
    if not unique_ids:
        return CitationLookupResult(records={})
    return await asyncio.to_thread(_lookup_citation_records, unique_ids)


def _normalize_database_path(path: Path) -> Path:
    """Resolve one artifact target while rejecting unavailable file types."""
    try:
        resolved = path.expanduser().resolve(strict=True)
    except OSError:
        raise CitationDatabaseArtifactError() from None
    if not resolved.is_file() or not os.access(resolved, os.R_OK):
        raise CitationDatabaseArtifactError()
    return resolved


def _connect_read_only(path: Path) -> sqlite3.Connection:
    """Open a regular citation artifact in read-only, query-only mode."""
    connection = sqlite3.connect(
        f"{path.as_uri()}?mode=ro",
        uri=True,
        check_same_thread=True,
    )
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
    except (sqlite3.Error, OSError):
        with suppress(sqlite3.Error, OSError):
            connection.close()
        raise
    return connection


def _validate_connection(
    connection: sqlite3.Connection,
) -> CitationBuildMetadata:
    """Check exact schema, metadata equations, keys, and SQLite integrity."""
    if _pragma_value(connection, "user_version") != CITATION_SCHEMA_VERSION:
        raise CitationDatabaseSchemaError()
    _validate_application_tables(connection)
    _validate_table_columns(connection, "citation_records", _RECORD_COLUMNS)
    _validate_table_columns(
        connection,
        "document_mapping",
        _DOCUMENT_MAPPING_COLUMNS,
    )
    _validate_table_columns(connection, "build_info", _BUILD_INFO_COLUMNS)
    _validate_keyed_tables_without_rowid(connection)
    _validate_nonblank_keys(connection)
    metadata = _load_metadata(connection)
    _validate_metadata_equations(metadata)
    integrity = connection.execute("PRAGMA integrity_check").fetchone()
    if integrity is None or integrity[0] != "ok":
        raise CitationDatabaseIntegrityError()
    return metadata


def _pragma_value(connection: sqlite3.Connection, name: str) -> object:
    """Return a scalar pragma value from a module-owned pragma name."""
    row = connection.execute(f"PRAGMA {name}").fetchone()
    return None if row is None else row[0]


def _validate_application_tables(connection: sqlite3.Connection) -> None:
    """Require exactly the three application tables of the CSS layout."""
    rows = connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table'"
    ).fetchall()
    if {str(row[0]) for row in rows} != CITATION_APPLICATION_TABLES:
        raise CitationDatabaseSchemaError()


def _validate_table_columns(
    connection: sqlite3.Connection,
    table_name: str,
    expected: tuple[tuple[str, str, int, int], ...],
) -> None:
    """Require the exact columns, types, nullability, and primary keys."""
    rows = connection.execute(f"PRAGMA table_info({table_name})").fetchall()
    actual = tuple(
        (str(row[1]), str(row[2]).upper(), int(row[3]), int(row[5]))
        for row in rows
    )
    if actual != expected:
        raise CitationDatabaseSchemaError()


def _validate_keyed_tables_without_rowid(
    connection: sqlite3.Connection,
) -> None:
    """Require both ID-keyed application tables to remain rowid-free."""
    rows = connection.execute(
        "SELECT name, sql FROM sqlite_master "
        "WHERE type='table' AND name IN ('citation_records', "
        "'document_mapping')"
    ).fetchall()
    if len(rows) != 2 or any(
        "WITHOUT ROWID" not in str(row[1]).upper() for row in rows
    ):
        raise CitationDatabaseSchemaError()


def _validate_nonblank_keys(connection: sqlite3.Connection) -> None:
    """Reject blank primary keys in either keyed application table."""
    for table_name, pk_column in _KEYED_TABLE_PKS:
        count = connection.execute(
            f"SELECT COUNT(*) FROM {table_name} WHERE trim({pk_column}) = ''"
        ).fetchone()[0]
        if count:
            raise CitationDatabaseMetadataError()


def _reject_json_constant(_value: str) -> NoReturn:
    """Reject non-standard JSON constants without exposing details."""
    raise CitationDatabaseMetadataError()


def _parse_counts_json(raw_json: str) -> dict[str, int]:
    """Decode and validate non-negative integer status counters."""
    try:
        parsed = json.loads(raw_json, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, TypeError):
        raise CitationDatabaseMetadataError() from None
    if not isinstance(parsed, dict):
        raise CitationDatabaseMetadataError()
    counts: dict[str, int] = {}
    for key, value in parsed.items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
        ):
            raise CitationDatabaseMetadataError()
        counts[key] = value
    return counts


def _load_metadata(connection: sqlite3.Connection) -> CitationBuildMetadata:
    """Load and type-check the singleton build_info row plus table counts."""
    rows = connection.execute(
        f"SELECT {','.join(CITATION_BUILD_INFO_FIELDS)} FROM build_info"
    ).fetchall()
    if len(rows) != 1:
        raise CitationDatabaseMetadataError()
    kb_id, created_utc, counts_json = tuple(rows[0])
    if (
        not isinstance(kb_id, str)
        or not kb_id.strip()
        or not isinstance(created_utc, str)
        or not created_utc.strip()
        or not isinstance(counts_json, str)
    ):
        raise CitationDatabaseMetadataError()
    counts = _parse_counts_json(counts_json)
    record_count = int(
        connection.execute("SELECT COUNT(*) FROM citation_records").fetchone()[
            0
        ]
    )
    mapping_count = int(
        connection.execute("SELECT COUNT(*) FROM document_mapping").fetchone()[
            0
        ]
    )
    return CitationBuildMetadata(
        schema_version=CITATION_SCHEMA_VERSION,
        kb_id=kb_id.strip(),
        created_utc=created_utc.strip(),
        counts=counts,
        record_count=record_count,
        mapping_count=mapping_count,
    )


def _validate_metadata_equations(metadata: CitationBuildMetadata) -> None:
    """Verify table row counts stay consistent with build_info counters."""
    if (
        metadata.schema_version != CITATION_SCHEMA_VERSION
        or sum(metadata.counts.values()) != metadata.mapping_count
        or metadata.record_count > metadata.mapping_count
    ):
        raise CitationDatabaseMetadataError()


def _lookup_citation_records(
    unique_ids: tuple[str, ...],
) -> CitationLookupResult:
    """Run all lookup batches synchronously for one worker-thread call."""
    database_path = resolve_citation_database_path()
    connection: sqlite3.Connection | None = None
    try:
        connection = _connect_read_only(database_path)
        records: dict[str, Mapping[str, str | None]] = {}
        columns = ("file_id", *CITATION_RECORD_FIELDS)
        for start in range(0, len(unique_ids), CITATION_LOOKUP_BATCH_SIZE):
            end = min(start + CITATION_LOOKUP_BATCH_SIZE, len(unique_ids))
            chunk = unique_ids[start:end]
            placeholders = ",".join("?" for _ in chunk)
            rows = connection.execute(
                f"SELECT {','.join(columns)} FROM citation_records "
                f"WHERE file_id IN ({placeholders})",
                tuple(chunk),
            ).fetchall()
            for row in rows:
                file_id = str(row["file_id"])
                records[file_id] = {
                    field: row[field] for field in CITATION_RECORD_FIELDS
                }
        ordered_records = {
            file_id: records[file_id]
            for file_id in unique_ids
            if file_id in records
        }
        return CitationLookupResult(records=ordered_records)
    except (sqlite3.Error, OSError):
        raise CitationDatabaseLookupError() from None
    finally:
        if connection is not None:
            connection.close()


__all__ = [
    "CITATION_APPLICATION_TABLES",
    "CITATION_BUILD_INFO_FIELDS",
    "CITATION_DATABASE_SCHEMA",
    "CITATION_LOOKUP_BATCH_SIZE",
    "CITATION_RECORD_FIELDS",
    "CITATION_SCHEMA_VERSION",
    "CitationBuildMetadata",
    "CitationDatabaseArtifactError",
    "CitationDatabaseConfigurationError",
    "CitationDatabaseError",
    "CitationDatabaseFormatError",
    "CitationDatabaseIntegrityError",
    "CitationDatabaseLookupError",
    "CitationDatabaseMetadataError",
    "CitationDatabaseSchemaError",
    "CitationLookupResult",
    "ERROR_CODE_BY_CLASS",
    "lookup_citation_records",
    "resolve_citation_database_path",
    "validate_citation_database",
]
