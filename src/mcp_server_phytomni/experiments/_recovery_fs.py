# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Recovery filesystem safety, C5 pack rejection, and SQLite verification."""

from __future__ import annotations

import hashlib
import os
import sqlite3
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, TypedDict, Unpack

from mcp_server_phytomni.contracts.bot_run_config import (
    JSONL_FILENAMES,
    RECORD_KINDS,
    Pack,
    Row,
    freeze_row,
)
from mcp_server_phytomni.runtime.sqlite import sqlite_transaction

from ._recovery_types import CREDENTIAL_FILE_MARKERS
from .materials import (
    PRODUCTION_DB_FILENAMES,
    MountChecker,
    validate_local_root,
)
from .recording import (
    fail,
    is_sequence,
    require_int,
    require_str,
    require_token,
    validate_option_keys,
    word_set,
)

__all__ = [
    "IntegrityOptions",
    "is_c5_exchange_pack",
    "prepare_backup_root",
    "reject_symlink_chain",
    "resolve_safe_backup_child",
    "scan_backup_directory_safety",
    "verify_backup_db_entry",
    "verify_material_manifest_on_disk",
    "verify_sqlite_integrity",
]

_MAT_ENTRY_KEYS: Final[frozenset[str]] = word_set(
    "material_ref relative_path sha256 size_bytes"
)
_DB_ENTRY_KEYS: Final[frozenset[str]] = word_set(
    "relative_path sha256 size_bytes"
)
_INTEGRITY_OPT_KEYS: Final[frozenset[str]] = word_set(
    "expected_sha256 required_tables missing_code corrupt_code empty_code"
)
_C5_JSONL_SET: Final[frozenset[str]] = frozenset(JSONL_FILENAMES)
_C5_TABLE_KEYS: Final[frozenset[str]] = frozenset(RECORD_KINDS[1:])
_WAL_SUFFIXES: Final[tuple[str, ...]] = ("-wal", "-shm", "-journal")
_CRED_SUFFIXES: Final[tuple[str, ...]] = (".key", ".pem", ".p12", ".pfx")


class IntegrityOptions(TypedDict, total=False):
    """Optional parameters for ``verify_sqlite_integrity``."""

    expected_sha256: str | None
    required_tables: tuple[str, ...]
    missing_code: str
    corrupt_code: str
    empty_code: str | None


def reject_symlink_chain(path: Path, err_path: str) -> None:
    """Fail closed when ``path`` or any ancestor is a symbolic link."""
    for candidate in (path, Path(os.path.abspath(path))):
        for node in (candidate, *candidate.parents):
            try:
                if node.is_symlink():
                    fail("symlink_forbidden", err_path)
            except OSError:
                fail("backup_io_failed", err_path)


def _is_credential_filename(name: str) -> bool:
    """Return True when ``name`` resembles a secret, key, or env file."""
    low = name.lower()
    if (
        low == ".env"
        or low.startswith(".env.")
        or low.endswith(_CRED_SUFFIXES)
    ):
        return True
    return any(marker in low for marker in CREDENTIAL_FILE_MARKERS)


def _is_raw_sqlite_sidecar(name: str) -> bool:
    """Return True when ``name`` is a live SQLite WAL/SHM/journal sidecar."""
    return name.lower().endswith(_WAL_SUFFIXES)


def _is_c5_pack_dir(path: Path) -> bool:
    """Return True when ``path`` holds a C5 8-file pack without recovery."""
    try:
        if not path.is_dir() or not (path / "manifest.json").is_file():
            return False
        has_jsonl = any((path / fn).is_file() for fn in _C5_JSONL_SET)
        return has_jsonl and not (path / "recovery_snapshot.json").is_file()
    except OSError:
        return False


def is_c5_exchange_pack(snapshot: Any) -> bool:
    """Detect C5 exchange packs misused as executable recovery snapshots."""
    if isinstance(snapshot, Pack):
        return True
    if isinstance(snapshot, (str, Path)):
        return bool(str(snapshot)) and _is_c5_pack_dir(Path(snapshot))
    if not isinstance(snapshot, Mapping):
        return False
    pack_dir = snapshot.get("pack_dir")
    explicit_pack = (
        (isinstance(pack_dir, (str, Path)) and _is_c5_pack_dir(Path(pack_dir)))
        or snapshot.get("pack_type") == "c5_exchange_pack"
        or snapshot.get("snapshot_kind") == "c5_exchange_pack"
    )
    if explicit_pack:
        return True
    if "recovery_seal_sha256" in snapshot:
        return False
    decoded_pack = "manifest" in snapshot and any(
        tbl in snapshot for tbl in _C5_TABLE_KEYS
    )
    files = snapshot.get("files")
    has_jsonl = is_sequence(files) and any(
        isinstance(f, Mapping) and f.get("path") in _C5_JSONL_SET
        for f in files
    )
    return (
        decoded_pack
        or snapshot.get("contract_name") == "bot-run-config"
        or has_jsonl
    )


def prepare_backup_root(
    backup_root: Path,
    *,
    mount_checker: MountChecker | None = None,
    create: bool = True,
) -> Path:
    """Validate local non-symlink backup root and optionally create it."""
    safe_root = validate_local_root(
        backup_root,
        err_path="backup.root",
        mount_checker=mount_checker,
        reject_existing_prod_dbs=False,
    )
    if create:
        safe_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    return safe_root


def scan_backup_directory_safety(
    backup_root: Path, *, mount_checker: MountChecker | None = None
) -> Path:
    """Verify backup dir is local, symlink-free, and free of secrets/packs."""
    safe_root = prepare_backup_root(
        backup_root, mount_checker=mount_checker, create=False
    )
    if not safe_root.is_dir():
        fail("backup_dir_missing", "backup.root")
    for cur_dir, dirs, files in os.walk(safe_root, followlinks=False):
        cur_path = Path(cur_dir)
        file_set = set(files)
        if "manifest.json" in file_set and (file_set & _C5_JSONL_SET):
            fail("c5_pack_not_resumable", "backup.root")
        for dname in dirs:
            if (cur_path / dname).is_symlink():
                fail("symlink_forbidden", "backup.root")
            if _is_credential_filename(dname):
                fail("credentials_forbidden", "backup.root")
        for fname in files:
            if (cur_path / fname).is_symlink():
                fail("symlink_forbidden", "backup.root")
            if _is_raw_sqlite_sidecar(fname):
                fail("raw_live_copy_forbidden", "backup.root")
            if _is_credential_filename(fname):
                fail("credentials_forbidden", "backup.root")
    return safe_root


def resolve_safe_backup_child(
    safe_root: Path,
    rel_raw: Any,
    err_path: str,
    *,
    forbid_prod_db: bool = False,
) -> Path:
    """Resolve a strict relative child inside ``safe_root`` without escape."""
    text = require_str(rel_raw, err_path)
    if "\x00" in text or "\\" in text:
        fail("invalid_path", err_path)
    rel_path = Path(text)
    if (
        rel_path.is_absolute()
        or not rel_path.parts
        or ".." in rel_path.parts
        or "." in rel_path.parts
    ):
        fail("invalid_path", err_path)
    for part in rel_path.parts:
        if _is_credential_filename(part):
            fail("credentials_forbidden", err_path)
    if _is_raw_sqlite_sidecar(rel_path.name):
        fail("raw_live_copy_forbidden", err_path)
    if forbid_prod_db and rel_path.name in PRODUCTION_DB_FILENAMES:
        fail("production_path_forbidden", err_path)
    target = safe_root / rel_path
    reject_symlink_chain(target, err_path)
    if not target.resolve().is_relative_to(safe_root.resolve()):
        fail("invalid_path", err_path)
    return target


def verify_sqlite_integrity(
    db_path: Path,
    **options: Unpack[IntegrityOptions],
) -> Row:
    """Verify a backed-up SQLite DB exists, matches SHA, and is intact."""
    validate_option_keys(
        options,
        required=frozenset(),
        allowed=_INTEGRITY_OPT_KEYS,
        prefix="backup",
    )
    expected_sha256 = options.get("expected_sha256")
    required_tables = options.get("required_tables", ())
    missing_code = options.get("missing_code", "checkpoint_db_missing")
    corrupt_code = options.get("corrupt_code", "checkpoint_db_corrupted")
    empty_code = options.get("empty_code")

    if not isinstance(db_path, Path) or not db_path.is_absolute():
        fail("invalid_path", "backup.db_path")
    reject_symlink_chain(db_path, "backup.db_path")
    try:
        st = os.lstat(db_path)
    except FileNotFoundError:
        fail(missing_code, "backup.db_path")
    except OSError:
        fail(corrupt_code, "backup.db_path")
    if not stat.S_ISREG(st.st_mode):
        fail(corrupt_code, "backup.db_path")
    if st.st_size == 0:
        fail(empty_code or corrupt_code, "backup.db_path")
    raw = db_path.read_bytes()
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and actual_sha != expected_sha256:
        fail(corrupt_code, "backup.db_sha256")
    try:
        with sqlite_transaction(db_path) as conn:
            chk = conn.execute("PRAGMA integrity_check").fetchone()
            if chk is None or str(chk[0]) != "ok":
                fail(corrupt_code, "backup.integrity_check")
            tbl_rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            tables = {str(r[0]) for r in tbl_rows}
    except sqlite3.Error:
        fail(corrupt_code, "backup.sqlite")
    if required_tables and not set(required_tables).issubset(tables):
        code = (
            empty_code
            if (empty_code is not None and not tables)
            else corrupt_code
        )
        fail(code, "backup.tables")
    return freeze_row(
        {
            "path": str(db_path),
            "sha256": actual_sha,
            "size_bytes": len(raw),
            "tables": tuple(sorted(tables)),
            "integrity_ok": True,
        }
    )


def verify_backup_db_entry(
    backup_root: Path,
    db_entry: Any,
    *,
    err_path: str,
    required_tables: tuple[str, ...],
    mount_checker: MountChecker | None = None,
) -> Row:
    """Validate closed DB backup entry path, size, SHA, and SQLite tables."""
    if not isinstance(db_entry, Mapping):
        fail("invalid_type", err_path)
    validate_option_keys(
        db_entry,
        required=_DB_ENTRY_KEYS,
        allowed=_DB_ENTRY_KEYS,
        prefix=err_path,
    )
    safe_root = scan_backup_directory_safety(
        backup_root, mount_checker=mount_checker
    )
    expected_sha = require_token(
        db_entry["sha256"], "sha256", f"{err_path}.sha256"
    )
    expected_size = require_int(
        db_entry["size_bytes"], f"{err_path}.size_bytes", minimum=1
    )
    target = resolve_safe_backup_child(
        safe_root,
        db_entry["relative_path"],
        f"{err_path}.relative_path",
        forbid_prod_db=True,
    )
    res = verify_sqlite_integrity(
        target,
        expected_sha256=expected_sha,
        required_tables=required_tables,
        missing_code="backup_db_missing",
        corrupt_code="backup_db_corrupted",
    )
    if int(res["size_bytes"]) != expected_size:
        fail("backup_db_corrupted", f"{err_path}.size_bytes")
    return res


def verify_material_manifest_on_disk(
    backup_root: Path,
    material_manifest: Sequence[Mapping[str, Any]],
    *,
    mount_checker: MountChecker | None = None,
) -> None:
    """Verify every manifest material exists in backup_root with exact SHA."""
    safe_root = scan_backup_directory_safety(
        backup_root, mount_checker=mount_checker
    )
    for idx, entry in enumerate(material_manifest):
        ep = f"material_manifest[{idx}]"
        if not isinstance(entry, Mapping):
            fail("invalid_type", ep)
        validate_option_keys(
            entry, required=_MAT_ENTRY_KEYS, allowed=_MAT_ENTRY_KEYS, prefix=ep
        )
        require_token(entry["material_ref"], "id", f"{ep}.material_ref")
        expected_sha = require_token(entry["sha256"], "sha256", f"{ep}.sha256")
        expected_size = require_int(
            entry["size_bytes"], f"{ep}.size_bytes", minimum=0
        )
        target = resolve_safe_backup_child(
            safe_root, entry["relative_path"], f"{ep}.relative_path"
        )
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            fail("material_missing", f"{ep}.relative_path")
        except OSError:
            fail("material_io_failed", f"{ep}.relative_path")
        if not stat.S_ISREG(st.st_mode):
            fail("material_not_regular_file", f"{ep}.relative_path")
        raw = target.read_bytes()
        if (
            len(raw) != expected_size
            or hashlib.sha256(raw).hexdigest() != expected_sha
        ):
            fail("material_digest_mismatch", f"{ep}.sha256")
