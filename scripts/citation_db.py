# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Build and validate offline SQLite artifacts for citation metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sqlite3
import sys
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import NoReturn

from mcp_server_phytomni.agents.shared.citation_database import (
    CITATION_DATABASE_SCHEMA,
    CITATION_SCHEMA_VERSION,
    CitationBuildMetadata,
    CitationDatabaseError,
    validate_citation_database,
)
from mcp_server_phytomni.agents.shared.citation_metadata import (
    CITATION_RECORD_FIELDS,
    CITATION_SOURCE_FIELDS,
    normalize_doi,
)

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_TEMPORARY_TABLE = "_citation_variants"
_TEMPORARY_SUFFIX = ".citation-tmp"
_DEFAULT_KB_ID = "local"
_CANONICAL_TO_SOURCE_FIELD = {
    canonical: source for source, canonical in CITATION_SOURCE_FIELDS.items()
}

_VARIANT_TABLE_SCHEMA = """
CREATE TABLE _citation_variants (
    file_id TEXT NOT NULL,
    fingerprint BLOB NOT NULL,
    canonical_json TEXT NOT NULL,
    au TEXT, ti TEXT, so TEXT, vl TEXT, bp TEXT, ep TEXT,
    ar TEXT, py TEXT, di TEXT, dl TEXT, pm TEXT,
    PRIMARY KEY (file_id, fingerprint)
) WITHOUT ROWID;
"""


class CitationBuildError(RuntimeError):
    """A bounded offline-build failure that never includes source content."""


def _reject_json_constant(_value: str) -> NoReturn:
    """Reject non-standard JSON constants without exposing their spelling."""
    raise CitationBuildError()


def normalize_source_record(
    payload: object,
    *,
    line_number: int,
) -> dict[str, str | None]:
    """Map one strict source object to the canonical citation record shape."""
    if line_number < 1:
        raise CitationBuildError()
    if not isinstance(payload, dict):
        raise CitationBuildError()

    raw_file_id = payload.get("id")
    if not isinstance(raw_file_id, str):
        raise CitationBuildError()
    file_id = raw_file_id.strip()
    if not file_id:
        raise CitationBuildError()

    record: dict[str, str | None] = {"file_id": file_id}
    for field in CITATION_RECORD_FIELDS:
        source_field = _CANONICAL_TO_SOURCE_FIELD.get(field)
        if source_field is None:
            record[field] = None
            continue
        if source_field not in payload:
            record[field] = None
        else:
            raw_value = payload[source_field]
            if not isinstance(raw_value, str):
                raise CitationBuildError()
            record[field] = raw_value.strip() or None

    raw_doi = record["di"]
    record["di"] = normalize_doi(raw_doi)
    return record


def build_citation_database(
    source: Path,
    output: Path,
    *,
    expected_sha256: str | None = None,
    kb_id: str = _DEFAULT_KB_ID,
) -> CitationBuildMetadata:
    """Stream source JSONL into one validated SQLite artifact atomically."""
    if not isinstance(kb_id, str) or not kb_id.strip():
        raise CitationBuildError()
    normalized_kb_id = kb_id.strip()
    if expected_sha256 is not None and not _is_lowercase_sha256(
        expected_sha256
    ):
        raise CitationBuildError()

    source_path = _source_path(source)
    output_path = _output_path(output)
    if source_path == output_path:
        raise CitationBuildError()
    temporary_path = _temporary_path(output_path)
    temporary_created = False
    connection: sqlite3.Connection | None = None
    try:
        temporary_path.open("xb").close()
        temporary_created = True
        connection = sqlite3.connect(temporary_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.execute("PRAGMA synchronous=FULL")
        connection.executescript(CITATION_DATABASE_SCHEMA)
        connection.executescript(_VARIANT_TABLE_SCHEMA)

        source_sha256 = _ingest_source(connection, source_path)
        if expected_sha256 is not None and source_sha256 != expected_sha256:
            raise CitationBuildError()

        _materialize_artifact(connection, kb_id=normalized_kb_id)
        connection.execute(f"DROP TABLE {_TEMPORARY_TABLE}")
        connection.commit()
        connection.execute("VACUUM")
        connection.execute(f"PRAGMA user_version={CITATION_SCHEMA_VERSION}")
        connection.commit()
        connection.close()
        connection = None

        metadata = validate_citation_database(temporary_path)
        _fsync_file(temporary_path)
        _fsync_directory(output_path.parent)
        os.replace(temporary_path, output_path)
        return metadata
    except Exception as exc:
        if isinstance(exc, CitationBuildError):
            raise
        raise CitationBuildError() from None
    finally:
        if connection is not None:
            with suppress(sqlite3.Error, OSError):
                connection.close()
        if temporary_created:
            _cleanup_temporary_files(temporary_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the intentionally small offline operator CLI contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    build = subcommands.add_parser("build")
    build.add_argument("--source", required=True, type=Path)
    build.add_argument("--output", required=True, type=Path)
    build.add_argument("--expected-sha256", type=_parse_lowercase_sha256)
    build.add_argument("--kb-id", default=_DEFAULT_KB_ID)

    validate = subcommands.add_parser("validate")
    validate.add_argument("--database", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one build or read-only validation without leaking artifact data."""
    args = parse_args(argv)
    try:
        if args.command == "build":
            metadata = build_citation_database(
                args.source,
                args.output,
                expected_sha256=args.expected_sha256,
                kb_id=args.kb_id,
            )
        else:
            metadata = validate_citation_database(args.database)
    except CitationBuildError:
        print("citation_db_build_failed", file=sys.stderr)
        return 1
    except (CitationDatabaseError, OSError, sqlite3.Error):
        print("citation_db_validation_failed", file=sys.stderr)
        return 1
    print(
        json.dumps(
            asdict(metadata),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )
    return 0


def _ingest_source(
    connection: sqlite3.Connection,
    source: Path,
) -> str:
    """Read binary JSONL while incrementally hashing and deduplicating rows."""
    digest = hashlib.sha256()
    try:
        with source.open("rb") as source_file:
            for line_number, raw_line in enumerate(source_file, start=1):
                digest.update(raw_line)
                try:
                    payload = json.loads(
                        raw_line.decode("utf-8"),
                        parse_constant=_reject_json_constant,
                    )
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise CitationBuildError() from None
                record = normalize_source_record(
                    payload, line_number=line_number
                )
                _upsert_variant(connection, record)
    except OSError:
        raise CitationBuildError() from None
    return digest.hexdigest()


def _upsert_variant(
    connection: sqlite3.Connection,
    record: dict[str, str | None],
) -> None:
    """Persist one canonical variant without retaining source identifiers."""
    canonical_json = json.dumps(
        record,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    fingerprint = hashlib.sha256(canonical_json.encode("utf-8")).digest()
    existing = connection.execute(
        "SELECT canonical_json FROM _citation_variants "
        "WHERE file_id = ? AND fingerprint = ?",
        (record["file_id"], fingerprint),
    ).fetchone()
    if existing is not None:
        if existing["canonical_json"] != canonical_json:
            raise CitationBuildError()
        return
    connection.execute(
        "INSERT INTO _citation_variants ("
        "file_id, fingerprint, canonical_json, "
        + ", ".join(CITATION_RECORD_FIELDS)
        + ") VALUES ("
        + ", ".join("?" for _ in range(3 + len(CITATION_RECORD_FIELDS)))
        + ")",
        (
            record["file_id"],
            fingerprint,
            canonical_json,
            *(record[field] for field in CITATION_RECORD_FIELDS),
        ),
    )


def _materialize_artifact(
    connection: sqlite3.Connection,
    *,
    kb_id: str,
) -> None:
    """Materialize citation_records, document_mapping, and build_info."""
    record_columns = ", ".join(("file_id", *CITATION_RECORD_FIELDS))
    connection.execute(
        "INSERT INTO citation_records ("
        + record_columns
        + ") SELECT "
        + record_columns
        + " FROM _citation_variants WHERE file_id IN ("
        "SELECT file_id FROM _citation_variants GROUP BY file_id "
        "HAVING COUNT(*) = 1)"
    )
    connection.execute(
        "INSERT INTO document_mapping ("
        "doc_id, css_status, source_key, old_file_id, match_status"
        ") SELECT file_id, 'COMPLETED', NULL, file_id, 'imported' "
        "FROM citation_records"
    )
    connection.execute(
        "INSERT INTO document_mapping ("
        "doc_id, css_status, source_key, old_file_id, match_status"
        ") SELECT file_id, 'COMPLETED', NULL, NULL, 'ambiguous' "
        "FROM _citation_variants GROUP BY file_id HAVING COUNT(*) > 1"
    )
    record_count = _count_rows(connection, "citation_records")
    mapping_count = _count_rows(connection, "document_mapping")
    counts = {
        "ambiguous": mapping_count - record_count,
        "imported": record_count,
    }
    counts_json = json.dumps(
        counts,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )
    created_utc = datetime.now(UTC).isoformat()
    connection.execute(
        "INSERT INTO build_info (kb_id, created_utc, counts_json) "
        "VALUES (?, ?, ?)",
        (kb_id, created_utc, counts_json),
    )


def _count_rows(connection: sqlite3.Connection, table_name: str) -> int:
    """Return a row count for one module-owned table name."""
    return int(
        connection.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0]
    )


def _source_path(source: Path) -> Path:
    """Resolve a readable regular JSONL source without exposing paths."""
    try:
        resolved = source.expanduser().resolve(strict=True)
    except OSError:
        raise CitationBuildError() from None
    if not resolved.is_file() or not os.access(resolved, os.R_OK):
        raise CitationBuildError()
    return resolved


def _output_path(output: Path) -> Path:
    """Resolve an output directory for atomic target replacement."""
    try:
        parent = output.expanduser().parent.resolve(strict=True)
    except OSError:
        raise CitationBuildError() from None
    if not parent.is_dir():
        raise CitationBuildError()
    return parent / output.name


def _temporary_path(output: Path) -> Path:
    """Return a collision-resistant, builder-owned temporary sibling path."""
    return output.with_name(
        f".{output.name}.{secrets.token_hex(16)}{_TEMPORARY_SUFFIX}"
    )


def _cleanup_temporary_files(temporary_path: Path) -> None:
    """Remove only temporary files allocated by this builder instance."""
    for path in (
        temporary_path,
        Path(f"{temporary_path}-journal"),
        Path(f"{temporary_path}-shm"),
        Path(f"{temporary_path}-wal"),
    ):
        with suppress(FileNotFoundError, OSError):
            path.unlink()


def _fsync_file(path: Path) -> None:
    """Flush a closed artifact where the local filesystem supports fsync."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        with suppress(OSError):
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_directory(path: Path) -> None:
    """Flush the destination directory where directory fsync is supported."""
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        with suppress(OSError):
            os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _parse_lowercase_sha256(value: str) -> str:
    """Adapt the public expected-digest validation to argparse's error path."""
    if not _is_lowercase_sha256(value):
        raise argparse.ArgumentTypeError(
            "expected SHA-256 must be lowercase hex"
        )
    return value


def _is_lowercase_sha256(value: str) -> bool:
    """Return whether one value is the exact public SHA-256 spelling."""
    return isinstance(value, str) and bool(_SHA256_PATTERN.fullmatch(value))


if __name__ == "__main__":
    raise SystemExit(main())
