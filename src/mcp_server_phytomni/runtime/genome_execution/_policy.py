# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal path, secret, and domain validators for workspace views."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Final

from ...contracts.genome_execution import FORBIDDEN_VERSION_TOKENS
from ...storage.path_policy import EXECUTION_WORKSPACES_ROOT

__all__ = [
    "BACKING_DELIVERY_ROOT",
    "BACKING_INPUT_ROOT",
    "BACKING_PROGRAM_ROOT",
    "BROAD_PREFIXES",
    "CONTAINER_WORK_ROOT",
    "CONTAINER_PROGRAM_PREFIX",
    "CONTAINER_INPUT_PREFIX",
    "CONTAINER_DELIVERY_PREFIX",
    "WorkspacePolicyError",
    "check_secret_tree",
    "has_control_or_backslash",
    "is_sensitive_key",
    "is_strict_int",
    "is_within",
    "norm_abs_path",
    "norm_rel_path",
    "paths_overlap",
    "split_source_paths",
    "validate_cli_args",
    "validate_env",
    "validate_inputs_and_archive",
    "validate_pinned",
    "validate_workspace_root",
]

CONTAINER_PROGRAM_PREFIX: Final[str] = "/exec/p"
CONTAINER_INPUT_PREFIX: Final[str] = "/exec/i"
CONTAINER_WORK_ROOT: Final[str] = "/exec/w"
CONTAINER_DELIVERY_PREFIX: Final[str] = "/exec/f"
BACKING_PROGRAM_ROOT: Final[str] = "/runtime-bundles"
BACKING_INPUT_ROOT: Final[str] = "/input-bundles"
BACKING_DELIVERY_ROOT: Final[str] = "/delivery-store"

_HEX64_RE: Final[re.Pattern[str]] = re.compile(r"^[a-f0-9]{64}$")
_PINNED_ID_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$"
)
_CAMEL_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_TOKEN_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9]+")
_SECRET_VALUE_REGEXES: Final[tuple[re.Pattern[str], ...]] = tuple(
    re.compile(pat, flags)
    for pat, flags in (
        (r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----", 0),
        (r"\bbearer\s+\S+", re.IGNORECASE),
        (r"\bsk-[A-Za-z0-9_-]{16,}\b", 0),
        (r"\bAKIA[0-9A-Z]{16}\b", 0),
        (r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b", 0),
        (
            r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?key|"
            r"auth[_-]?token|password)\s*[:=]\s*\S+",
            re.IGNORECASE,
        ),
    )
)

_SINGLE_SECRET_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "ak",
        "apikey",
        "authorization",
        "bearer",
        "credential",
        "credentials",
        "kubeconfig",
        "passwd",
        "password",
        "pem",
        "pwd",
        "secret",
        "secrets",
        "sk",
        "token",
        "tokens",
    }
)
_SENSITIVE_SCOPES: Final[frozenset[str]] = frozenset(
    {
        "access",
        "api",
        "auth",
        "aws",
        "bot",
        "client",
        "iam",
        "license",
        "llm",
        "model",
        "mount",
        "obs",
        "private",
        "publication",
        "publish",
        "publisher",
        "relay",
        "security",
        "service",
        "session",
        "signing",
        "storage",
        "sts",
        "supervision",
        "supervisor",
    }
)
_SENSITIVE_NOUNS: Final[frozenset[str]] = frozenset(
    {
        "account",
        "auth",
        "cert",
        "cred",
        "creds",
        "endpoint",
        "identity",
        "key",
        "keys",
        "password",
        "role",
        "secret",
        "token",
    }
)
_ENV_BLOCK_PREFIXES: Final[tuple[str, ...]] = (
    "ANTHROPIC_",
    "AWS_",
    "GOOGLE_APPLICATION_CREDENTIALS",
    "IAM_",
    "KUBE",
    "MODEL_API_",
    "MODEL_AUTH_",
    "MODEL_CRED",
    "MODEL_IDENTITY",
    "MODEL_KEY",
    "MODEL_SECRET",
    "MODEL_TOKEN",
    "MOUNT_",
    "OBS_",
    "OPENAI_",
    "PHYTOMNI_RELAY_",
    "PUBLICATION_",
    "PUBLISHER_",
    "PUBLISH_",
    "RELAY_",
    "STS_",
    "SUPERVISION_",
    "SUPERVISOR_",
)
_WORKDIR_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {"HOME", "PIP_TARGET", "PYTHONUSERBASE", "TMPDIR", "XDG_CACHE_HOME"}
)
_FORBIDDEN_FILE_SEGMENTS: Final[frozenset[str]] = frozenset(
    {".aws", ".env", ".envrc", ".kube", ".license_key", ".netrc", ".ssh"}
)
_FORBIDDEN_FILE_EXTS: Final[tuple[str, ...]] = (
    ".kdbx",
    ".key",
    ".p12",
    ".pem",
    ".pfx",
)
BROAD_PREFIXES: Final[frozenset[str]] = frozenset(
    {
        "/agent_data",
        "/agent_data/shared",
        "/agent_data/user_data",
        "/exec",
        CONTAINER_PROGRAM_PREFIX,
        CONTAINER_INPUT_PREFIX,
        CONTAINER_DELIVERY_PREFIX,
        BACKING_PROGRAM_ROOT,
        BACKING_INPUT_ROOT,
        BACKING_DELIVERY_ROOT,
        f"/{EXECUTION_WORKSPACES_ROOT}",
        "/home",
        "/tmp",
    }
)


class WorkspacePolicyError(ValueError):
    """Fail-closed workspace isolation or mount-request error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def is_strict_int(value: object) -> bool:
    """Return whether ``value`` is an ``int`` and not a ``bool``."""
    return isinstance(value, int) and not isinstance(value, bool)


def has_control_or_backslash(text: str) -> bool:
    """Return whether text contains backslashes, outer whitespace, or ctl."""
    return (
        "\\" in text
        or text != text.strip()
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in text)
    )


def validate_pinned(value: object, label: str) -> str:
    """Validate a bounded non-floating identifier string."""
    if not isinstance(value, str) or not value:
        raise WorkspacePolicyError("invalid_identifier", f"{label} empty")
    if value.strip().lower() in FORBIDDEN_VERSION_TOKENS:
        raise WorkspacePolicyError("floating_version_forbidden", value)
    if not _PINNED_ID_RE.fullmatch(value) or ".." in value:
        raise WorkspacePolicyError("invalid_identifier", f"{label}={value}")
    return value


def norm_abs_path(value: str | PurePosixPath, label: str) -> PurePosixPath:
    """Validate and normalize an absolute traversal-free POSIX path."""
    raw = value.as_posix() if isinstance(value, PurePosixPath) else value
    if not isinstance(raw, str) or not raw:
        raise WorkspacePolicyError("invalid_path", f"{label} empty")
    if has_control_or_backslash(raw) or not raw.startswith("/"):
        raise WorkspacePolicyError("invalid_path", f"{label}={raw!r}")
    if "//" in raw:
        raise WorkspacePolicyError("invalid_path", f"{label}={raw!r}")
    stripped = "/" if raw == "/" else raw.rstrip("/")
    parts = stripped.split("/")[1:] if stripped != "/" else []
    if any(part in {".", ".."} for part in parts):
        raise WorkspacePolicyError(
            "path_traversal_forbidden", f"{label}={raw}"
        )
    return PurePosixPath(stripped)


def norm_rel_path(value: object, label: str) -> str:
    """Validate a normalized relative POSIX path without traversal."""
    if not isinstance(value, str) or not value:
        raise WorkspacePolicyError("invalid_path", f"{label} empty")
    if (
        has_control_or_backslash(value)
        or value.startswith("/")
        or value.endswith("/")
        or "//" in value
    ):
        raise WorkspacePolicyError("invalid_path", f"{label}={value!r}")
    if any(part in {"", ".", ".."} for part in value.split("/")):
        raise WorkspacePolicyError(
            "path_traversal_forbidden", f"{label}={value}"
        )
    if posixpath.normpath(value) != value:
        raise WorkspacePolicyError("invalid_path", f"{label}={value!r}")
    return value


def split_source_paths(raw: str, label: str) -> tuple[str, ...]:
    """Normalize a backing mount source or URI into comparable POSIX paths."""
    if not isinstance(raw, str) or not raw or has_control_or_backslash(raw):
        raise WorkspacePolicyError("invalid_path", f"{label}={raw!r}")
    if "://" in raw:
        _scheme, rest = raw.split("://", maxsplit=1)
        if not rest or rest.startswith("/"):
            raise WorkspacePolicyError("broad_parent_mount_forbidden", raw)
        parts = rest.rstrip("/").split("/")
        if any(part in {"", ".", ".."} for part in parts):
            raise WorkspacePolicyError("path_traversal_forbidden", raw)
        sub = "/" + "/".join(parts[1:]) if len(parts) > 1 else "/"
        return (f"/{rest.rstrip('/')}", sub)
    if ":/" in raw:
        _scheme, rest = raw.split(":", maxsplit=1)
        return (norm_abs_path(rest, label).as_posix(),)
    return (norm_abs_path(raw, label).as_posix(),)


def is_within(child: PurePosixPath, parent: PurePosixPath) -> bool:
    """Return whether ``child`` equals or lies under ``parent``."""
    return child == parent or child.is_relative_to(parent)


def paths_overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    """Return whether two POSIX paths share an ancestor/descendant relation."""
    return is_within(left, right) or is_within(right, left)


def is_sensitive_key(name: str) -> bool:
    """Return whether a key or filename suggests secrets or identities."""
    spaced = _CAMEL_SPLIT_RE.sub("_", name)
    tokens = {tok.lower() for tok in _TOKEN_SPLIT_RE.split(spaced) if tok}
    return bool(tokens & _SINGLE_SECRET_TOKENS) or (
        bool(tokens & _SENSITIVE_SCOPES) and bool(tokens & _SENSITIVE_NOUNS)
    )


def _check_secret_text(value: str, label: str) -> None:
    if any(pattern.search(value) for pattern in _SECRET_VALUE_REGEXES):
        raise WorkspacePolicyError("forbidden_secret_value", label)


def check_secret_tree(value: object, label: str) -> None:
    """Recursively reject sensitive keys and secret-shaped string values."""
    pending: list[tuple[str, object]] = [(label, value)]
    while pending:
        cur_label, item = pending.pop()
        if isinstance(item, Mapping):
            for key, subval in item.items():
                if not isinstance(key, str) or not key.strip():
                    raise WorkspacePolicyError("invalid_param_key", cur_label)
                if is_sensitive_key(key):
                    raise WorkspacePolicyError(
                        "forbidden_secret_key", f"{cur_label}.{key}"
                    )
                pending.append((f"{cur_label}.{key}", subval))
        elif isinstance(item, (list, tuple)):
            for idx, elem in enumerate(item):
                pending.append((f"{cur_label}[{idx}]", elem))
        elif isinstance(item, str):
            _check_secret_text(item, cur_label)


def validate_inputs_and_archive(
    paths: Sequence[str], label: str
) -> tuple[str, ...]:
    """Validate relative input or downloadable-archive entries."""
    cleaned: list[str] = []
    for entry in paths:
        rel = norm_rel_path(entry, label)
        parts = [seg.lower() for seg in rel.split("/")]
        name = parts[-1]
        if (
            any(seg in _FORBIDDEN_FILE_SEGMENTS for seg in parts)
            or name.startswith((".env.", "id_rsa", "id_ed25519"))
            or name.endswith(_FORBIDDEN_FILE_EXTS)
            or is_sensitive_key(rel)
        ):
            raise WorkspacePolicyError(
                "forbidden_secret_path", f"{label}:{rel}"
            )
        cleaned.append(rel)
    return tuple(sorted(cleaned))


def validate_env(
    env: Mapping[str, str] | None, work_root: PurePosixPath
) -> tuple[str, ...]:
    """Validate task env keys/values and confine workdir vars to ``W``."""
    if env is None:
        return ()
    if not isinstance(env, Mapping):
        raise WorkspacePolicyError("invalid_type", "env must be a mapping")
    for key, val in env.items():
        if not isinstance(key, str) or not key or not isinstance(val, str):
            raise WorkspacePolicyError("invalid_env", repr(key))
        upper = key.upper()
        if upper.startswith(_ENV_BLOCK_PREFIXES) or is_sensitive_key(key):
            raise WorkspacePolicyError("forbidden_secret_env", key)
        _check_secret_text(val, f"env.{key}")
        if upper in _WORKDIR_ENV_KEYS and not is_within(
            norm_abs_path(val, f"env.{key}"), work_root
        ):
            raise WorkspacePolicyError("env_outside_workspace", key)
    return tuple(sorted(env.keys()))


def validate_cli_args(cli_args: Sequence[str]) -> tuple[str, ...]:
    """Reject secret-bearing flags, assignments, and marker strings."""
    for item in cli_args:
        if not isinstance(item, str) or has_control_or_backslash(item):
            raise WorkspacePolicyError("invalid_cli_arg", repr(item))
        _check_secret_text(item, "cli_args")
        if "=" in item:
            lhs, rhs = item.split("=", maxsplit=1)
            if is_sensitive_key(lhs.lstrip("-")):
                raise WorkspacePolicyError("forbidden_secret_cli", lhs)
            _check_secret_text(rhs, "cli_args")
        elif item.startswith("-") and is_sensitive_key(item.lstrip("-")):
            raise WorkspacePolicyError("forbidden_secret_cli", item)
    return tuple(cli_args)


def validate_workspace_root(
    expected_root: str, override: str | None, content_fp: str | None
) -> str:
    """Ensure writable backing root matches ``expected_root`` exclusively."""
    if content_fp is not None and not _HEX64_RE.fullmatch(content_fp):
        raise WorkspacePolicyError("invalid_content_fingerprint", content_fp)
    if override is None:
        if content_fp and content_fp in expected_root:
            raise WorkspacePolicyError(
                "fingerprint_shared_root_forbidden", expected_root
            )
        return expected_root
    candidates = split_source_paths(override, "workspace_backing_root")
    for cand in candidates:
        segs = [part.lower() for part in cand.split("/") if part]
        if "shared" in segs or (content_fp and content_fp in cand):
            raise WorkspacePolicyError(
                "fingerprint_shared_root_forbidden", override
            )
        if cand in BROAD_PREFIXES or cand == "/":
            raise WorkspacePolicyError(
                "broad_parent_mount_forbidden", override
            )
    if candidates[0] != expected_root:
        raise WorkspacePolicyError("workspace_root_mismatch", candidates[0])
    return candidates[0]
