# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure verification helpers for candidate paths, formats, and redaction."""

from __future__ import annotations

import ast
import csv
import io
import json
import os
import posixpath
import re
import stat
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Final
from xml.etree import ElementTree

from ...contracts.genome_execution import FORBIDDEN_VERSION_TOKENS
from ._policy import (
    BROAD_PREFIXES,
    CONTAINER_WORK_ROOT,
    WorkspacePolicyError,
    check_secret_tree,
    validate_inputs_and_archive,
)
from ._qualification_models import (
    ALLOWED_DELIVERABLE_PURPOSES,
    Candidate,
    CheckResult,
    QualificationContext,
    QualificationProof,
)

__all__ = [
    "check_d08_and_d38",
    "check_exclusion_and_paths",
    "check_format_and_readability",
    "check_purpose_and_item",
    "check_redaction",
    "expand_digest_refs",
    "is_sha256_prefixed",
    "normalize_bare_digest",
    "read_checked_bytes",
    "record_check",
    "resolve_effective_format",
    "validate_pinned_version",
]

_SHA256_RE: Final[re.Pattern[str]] = re.compile(r"^sha256:[a-f0-9]{64}$")
_PINNED_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_HISTORY_DIR_RE: Final[re.Pattern[str]] = re.compile(
    r"^out_(?:\d{8}T\d{6}Z|\d{8}_\d{6}|\d{14})(?:[-_].*)?$", re.IGNORECASE
)
_ROUND_FILE_RE: Final[re.Pattern[str]] = re.compile(
    r"^round_\d+\.json$", re.IGNORECASE
)
_MANIFEST_NAMES: Final[frozenset[str]] = frozenset(
    {".phytomni-artifacts.json", "result_files.json"}
)
_EXCL_TABLE: Final[dict[str, tuple[frozenset[str], tuple[str, ...]]]] = {
    "history_excluded": (
        frozenset(
            {".cache", "__pycache__", "cache", "deps", "home", "snapshots"}
        ),
        (),
    ),
    "draft_excluded": (
        frozenset(
            {
                ".ipynb_checkpoints",
                "draft",
                "drafts",
                "staging",
                "temp",
                "tmp",
                "wip",
            }
        ),
        (".bak", ".draft", ".part", ".partial", ".swo", ".swp", ".tmp"),
    ),
    "raw_log_excluded": (
        frozenset({"log", "logs", "stderr", "stdout"}),
        (".err", ".log", ".stderr", ".stdout", ".trace"),
    ),
    "config_excluded": (
        frozenset(
            {
                ".aws",
                ".kube",
                ".ssh",
                "conf",
                "config",
                "configs",
                "credentials",
                "secrets",
            }
        ),
        (".cfg", ".conf", ".env", ".ini", ".toml", ".yaml", ".yml"),
    ),
}
_CONFIG_EXACT: Final[frozenset[str]] = frozenset(
    {
        ".env",
        ".envrc",
        ".license_key",
        ".netrc",
        "config.json",
        "config.yaml",
        "config.yml",
        "kubeconfig",
        "settings.json",
        "settings.yaml",
        "settings.yml",
    }
)
_BROAD_ROOTS: Final[frozenset[str]] = frozenset(
    {
        *BROAD_PREFIXES,
        "/",
        CONTAINER_WORK_ROOT,
    }
)
_PNG_SIG: Final[bytes] = b"\x89PNG\r\n\x1a\n"
_PNG_IEND: Final[bytes] = b"IEND\xaeB`\x82"
_MAX_SCAN_BYTES: Final[int] = 16 * 1024 * 1024


def record_check(
    checks: list[CheckResult],
    name: str,
    status: str,
    reason_code: str | None = None,
) -> None:
    """Append one structured check result."""
    checks.append(
        CheckResult(name=name, status=status, reason_code=reason_code)
    )


def is_sha256_prefixed(value: object) -> bool:
    """Return True iff ``value`` matches ``sha256:<64-lowercase-hex>``."""
    return isinstance(value, str) and bool(_SHA256_RE.fullmatch(value))


def normalize_bare_digest(value: str) -> str:
    """Strip an optional ``sha256:`` prefix for Task 12/13 digest lookups."""
    return value.removeprefix("sha256:")


def expand_digest_refs(values: Iterable[str]) -> set[str]:
    """Include both raw and bare-hex forms for ``sha256:``-prefixed refs."""
    expanded: set[str] = set()
    for item in values:
        expanded.add(item)
        if item.startswith("sha256:"):
            expanded.add(item.removeprefix("sha256:"))
    return expanded


def validate_pinned_version(value: object) -> bool:
    """Return True iff ``value`` is a non-empty pinned version string."""
    if not isinstance(value, str) or not value or ".." in value:
        return False
    if value.lower() in FORBIDDEN_VERSION_TOKENS:
        return False
    return bool(_PINNED_RE.fullmatch(value))


def _bad_path_text(value: str) -> bool:
    return (
        not value
        or "\\" in value
        or value != value.strip()
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    )


def _valid_rel(value: str) -> bool:
    if (
        _bad_path_text(value)
        or value.startswith("/")
        or value.endswith("/")
        or "//" in value
    ):
        return False
    if any(part in {"", ".", ".."} for part in value.split("/")):
        return False
    return posixpath.normpath(value) == value


def _valid_abs(value: str) -> bool:
    if _bad_path_text(value) or not value.startswith("/") or "//" in value:
        return False
    parts = value.rstrip("/").split("/")[1:] if value != "/" else []
    return not any(part in {".", ".."} for part in parts)


def _classify_exclusion(
    rel: str, full_p: PurePosixPath, hist_p: PurePosixPath | None
) -> str | None:
    parts_low = [seg.lower() for seg in rel.split("/")]
    ancestors, leaf = parts_low[:-1], parts_low[-1]
    in_hist = (
        (
            hist_p is not None
            and (full_p == hist_p or full_p.is_relative_to(hist_p))
        )
        or any(_HISTORY_DIR_RE.fullmatch(s) for s in ancestors)
        or bool(_ROUND_FILE_RE.fullmatch(leaf))
    )
    special = (
        (leaf in _MANIFEST_NAMES and not ancestors, "manifest_excluded"),
        (in_hist, "history_excluded"),
        (
            leaf.startswith("~")
            or ".draft." in leaf
            or leaf in {"draft", "draft.md", "draft.txt"},
            "draft_excluded",
        ),
        (
            leaf in {"execution.log", "run.log", "output.log", "error.log"},
            "raw_log_excluded",
        ),
        (
            leaf in _CONFIG_EXACT
            or leaf.startswith(
                (".env.", "id_rsa", "id_ed25519", "credentials.", "secrets.")
            ),
            "config_excluded",
        ),
    )
    hit = next((code for matched, code in special if matched), None)
    if hit is not None:
        return hit
    table_hit = next(
        (
            code
            for code, (dirs, sfxs) in _EXCL_TABLE.items()
            if any(seg in dirs for seg in ancestors) or leaf.endswith(sfxs)
        ),
        None,
    )
    if table_hit is not None:
        return table_hit
    try:
        validate_inputs_and_archive((rel,), "candidate")
    except WorkspacePolicyError:
        return "config_excluded"
    return None


def _fail_code(
    checks: list[CheckResult],
    hard_reasons: set[str],
    name: str,
    code: str,
) -> None:
    hard_reasons.add(code)
    record_check(checks, name, "fail", code)


def check_exclusion_and_paths(
    file: Candidate,
    expected_output_root: str | None,
    checks: list[CheckResult],
    hard_reasons: set[str],
) -> bool:
    """Validate authorized root confinement and reject excluded files."""
    if not _valid_rel(file.relative_path) or not _valid_abs(file.source_path):
        _fail_code(checks, hard_reasons, "paths", "path_traversal_forbidden")
        return False
    auth_norm = file.authorized_root.rstrip("/") or "/"
    exp_norm = (
        expected_output_root.rstrip("/") or "/"
        if expected_output_root is not None
        else auth_norm
    )
    if (
        not _valid_abs(file.authorized_root)
        or auth_norm.lower() in _BROAD_ROOTS
        or auth_norm != exp_norm
    ):
        _fail_code(checks, hard_reasons, "paths", "unauthorized_root")
        return False
    auth_p = PurePosixPath(auth_norm)
    src_p = PurePosixPath(file.source_path.rstrip("/"))
    if src_p != auth_p / file.relative_path or not src_p.is_relative_to(
        auth_p
    ):
        _fail_code(checks, hard_reasons, "paths", "outside_authorized_root")
        return False
    hist_p = (
        PurePosixPath(file.history_root.rstrip("/") or "/")
        if file.history_root is not None and _valid_abs(file.history_root)
        else None
    )
    hist_bad = file.history_root is not None and (
        hist_p is None or auth_p == hist_p or auth_p.is_relative_to(hist_p)
    )
    excl = (
        "history_excluded"
        if hist_bad
        else _classify_exclusion(file.relative_path, src_p, hist_p)
    )
    if excl is not None:
        _fail_code(checks, hard_reasons, "exclusion", excl)
        return True
    record_check(checks, "paths_and_exclusion", "pass")
    return False


def _resolve_purpose_error(
    file: Candidate, proof: QualificationProof, unmanifested: bool
) -> tuple[str | None, str | None]:
    if unmanifested:
        checks = (
            (
                not proof.allow_unmanifested_recovery,
                "unmanifested_recovery_forbidden",
            ),
            (not proof.delivery_permitted, "delivery_not_permitted"),
            (not proof.authorized_purpose, "missing_independent_purpose"),
        )
        err = next((code for bad, code in checks if bad), None)
        return (None, err) if err else (proof.authorized_purpose, None)
    man_checks = (
        (not proof.authorized_purpose, "missing_independent_purpose"),
        (
            bool(
                file.declared_purpose
                and file.declared_purpose != proof.authorized_purpose
            ),
            "purpose_mismatch",
        ),
        (
            bool(file.declared_item and not proof.deliverable_item),
            "missing_independent_item",
        ),
        (
            bool(
                file.declared_item
                and proof.deliverable_item != file.declared_item
            ),
            "deliverable_item_mismatch",
        ),
        (not proof.delivery_permitted, "delivery_not_permitted"),
    )
    err = next((code for bad, code in man_checks if bad), None)
    return (None, err) if err else (proof.authorized_purpose, None)


def check_purpose_and_item(
    file: Candidate,
    proof: QualificationProof,
    checks: list[CheckResult],
    hard_reasons: set[str],
) -> tuple[str | None, str | None, bool]:
    """Validate declared vs independent purpose and deliverable item."""
    unmanifested = not file.nominated_from_manifest
    purpose, err = _resolve_purpose_error(file, proof, unmanifested)
    if err is None and purpose not in ALLOWED_DELIVERABLE_PURPOSES:
        err = "invalid_purpose"
    if err is not None:
        _fail_code(checks, hard_reasons, "purpose", err)
        return None, None, unmanifested
    record_check(checks, "purpose", "pass")
    return purpose, proof.deliverable_item, unmanifested


def resolve_effective_format(file: Candidate, purpose: str | None) -> str:
    """Determine format validator from explicit format, media type, or role."""
    if file.expected_format:
        return file.expected_format.lower()
    mtype = file.media_type.lower().split(";", maxsplit=1)[0].strip()
    media_map = {
        "text/tab-separated-values": "tsv",
        "text/csv": "csv",
        "application/json": "json",
        "image/png": "png",
        "image/svg+xml": "svg",
        "image/jpeg": "jpeg",
        "application/pdf": "pdf",
        "text/markdown": "markdown",
        "text/plain": "text",
        "text/x-python": "python",
    }
    if mtype in media_map:
        return media_map[mtype]
    suffix = Path(file.relative_path).suffix.lower()
    suffix_map = {
        ".tsv": "tsv",
        ".csv": "csv",
        ".json": "json",
        ".png": "png",
        ".svg": "svg",
        ".jpg": "jpeg",
        ".jpeg": "jpeg",
        ".pdf": "pdf",
        ".md": "markdown",
        ".txt": "text",
        ".py": "python",
        ".fa": "fasta",
        ".fasta": "fasta",
    }
    if suffix in suffix_map:
        return suffix_map[suffix]
    if purpose in {"scientific_report", "scientific_text"}:
        return "text"
    if purpose == "repro_code":
        return "python"
    return "binary"


def _unique_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, val in pairs:
        if key in out:
            raise ValueError("duplicate JSON key")
        out[key] = val
    return out


def _reject_bad_constant(token: str) -> object:
    raise ValueError(f"invalid JSON constant: {token}")


def _validate_delimited(text: str, delimiter: str) -> bool:
    if "\x00" in text or not text.strip():
        return False
    rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    rows = [row for row in rows if row]
    if not rows or not any(cell.strip() for cell in rows[0]):
        return False
    width = len(rows[0])
    return all(len(row) == width for row in rows[1:])


def _validate_svg(text: str) -> bool:
    low = text.lower()
    if "<!doctype" in low or "<!entity" in low:
        return False
    root = ElementTree.fromstring(text)
    return root.tag.split("}")[-1].lower() == "svg"


def _validate_fasta(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return (
        len(lines) >= 2
        and lines[0].startswith(">")
        and len(lines[0]) > 1
        and not lines[1].startswith(">")
    )


def _check_json_text(text: str) -> bool:
    json.loads(
        text,
        object_pairs_hook=_unique_pairs,
        parse_constant=_reject_bad_constant,
    )
    return True


def _check_python_text(text: str) -> bool:
    ast.parse(text)
    return True


_BIN_VALIDATORS: Final[dict[str, object]] = {
    "binary": lambda data: len(data) > 0,
    "png": lambda data: (
        len(data) >= 33
        and data.startswith(_PNG_SIG)
        and data[12:16] == b"IHDR"
        and data.endswith(_PNG_IEND)
    ),
    "jpeg": lambda data: (
        len(data) >= 4
        and data.startswith(b"\xff\xd8\xff")
        and data.endswith(b"\xff\xd9")
    ),
    "pdf": lambda data: data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:],
}
_TEXT_VALIDATORS: Final[dict[str, object]] = {
    "json": _check_json_text,
    "tsv": lambda text: _validate_delimited(text, "\t"),
    "csv": lambda text: _validate_delimited(text, ","),
    "svg": _validate_svg,
    "fasta": _validate_fasta,
    "python": _check_python_text,
}


def _validate_structure(data: bytes, fmt: str) -> bool:
    bin_fn = _BIN_VALIDATORS.get(fmt)
    if callable(bin_fn):
        return bool(bin_fn(data))
    text = data.decode("utf-8")
    if "\x00" in text:
        return False
    text_fn = _TEXT_VALIDATORS.get(fmt)
    return bool(text_fn(text)) if callable(text_fn) else bool(text.strip())


def check_format_and_readability(
    data: bytes,
    file: Candidate,
    purpose: str | None,
    checks: list[CheckResult],
    hard_reasons: set[str],
) -> None:
    """Validate non-empty readability and structural validity for format."""
    if not data:
        hard_reasons.add("empty_file")
        record_check(checks, "structure", "fail", "empty_file")
        return
    fmt = resolve_effective_format(file, purpose)
    try:
        valid = _validate_structure(data, fmt)
    except (
        UnicodeDecodeError,
        ValueError,
        SyntaxError,
        ElementTree.ParseError,
    ):
        hard_reasons.add("invalid_structure")
        record_check(checks, "structure", "fail", "invalid_structure")
        return
    if not valid:
        hard_reasons.add("invalid_structure")
        record_check(checks, "structure", "fail", "invalid_structure")
        return
    record_check(checks, "structure", "pass")


def check_redaction(
    data: bytes,
    extra_markers: tuple[str, ...],
    checks: list[CheckResult],
    hard_reasons: set[str],
) -> None:
    """Scan output bytes for leaked credentials or synthetic canary markers."""
    text = data[:_MAX_SCAN_BYTES].decode("utf-8", errors="ignore")
    hit = any(marker and marker in text for marker in extra_markers)
    if not hit:
        try:
            check_secret_tree(text, "candidate")
        except WorkspacePolicyError:
            hit = True
    if hit:
        hard_reasons.add("secret_marker_detected")
        record_check(checks, "redaction", "fail", "secret_marker_detected")
        return
    record_check(checks, "redaction", "pass")


def read_checked_bytes(path: Path) -> bytes | None:
    """Safely read bytes from a verified non-symlink regular file."""
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(path, flags)
    except OSError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            return None
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def check_d08_and_d38(
    file: Candidate,
    proof: QualificationProof,
    ctx: QualificationContext,
    buckets: tuple[list[CheckResult], set[str], list[str]],
) -> tuple[bool, bool]:
    """Evaluate D08 snapshot-index degradation and D38 repro obligations."""
    checks, hard, warnings = buckets
    degraded = False
    if (
        proof.cross_domain_detected
        or proof.unexplained_writes
        or not proof.isolation_verified
    ):
        _fail_code(checks, hard, "isolation", "isolation_incident_escalated")
    elif proof.snapshot_index_corrupt:
        if file.is_snapshot_artifact or ctx.snapshot_promised:
            _fail_code(
                checks, hard, "snapshot_index", "promised_snapshot_unavailable"
            )
        else:
            degraded = True
            warnings.append(
                "latest_snapshot_index_corrupt: non-snapshot delivery allowed"
            )
            record_check(checks, "snapshot_index", "pass")
    repro_ok = bool(proof.repro_bundle_complete)
    if not repro_ok:
        if file.repro_promised or ctx.repro_promised:
            _fail_code(
                checks,
                hard,
                "repro_materials",
                "promised_repro_material_missing",
            )
        else:
            warnings.append("repro_material_missing")
            record_check(checks, "repro_materials", "pass")
    return degraded, repro_ok
