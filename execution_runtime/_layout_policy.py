# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal stdlib-only path and secret policy helpers for runtime layouts."""

from __future__ import annotations

import posixpath
import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any, Final

from .manifest import is_forbidden_token, is_pinned_id

__all__ = [
    "BROAD_ROOTS",
    "DOMAIN_KEYS",
    "LAYOUT_KEYS",
    "MOUNT_KEYS",
    "PATH_FIELDS",
    "REQUIRED_SUBDIRS",
    "START_KEYS",
    "SUBDIR_NAMES",
    "LayoutError",
    "abs_path",
    "bad_text",
    "check_cli",
    "check_env_map",
    "check_file_list",
    "check_params",
    "check_pinned",
    "check_segment",
    "env_key_blocked",
    "overlap",
    "rel_path",
    "sensitive_key",
    "strict_int",
    "within",
]

_SEG_RE: Final[re.Pattern[str]] = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,179}$"
)
_CAMEL_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9]+")
_SECRET_RES: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bbearer\s+\S+", re.I),
    re.compile(
        r"\b(?:api[_-]?key|secret[_-]?key|access[_-]?key|auth[_-]?token|"
        r"password)\s*[:=]\s*\S+",
        re.I,
    ),
)
_SECRET_SOLO: Final[frozenset[str]] = frozenset(
    {
        "token",
        "tokens",
        "secret",
        "secrets",
        "credential",
        "credentials",
        "password",
        "passwd",
        "pwd",
        "apikey",
        "bearer",
        "authorization",
        "kubeconfig",
        "pem",
        "ak",
        "sk",
    }
)
_SECRET_SCOPE: Final[frozenset[str]] = frozenset(
    {
        "supervisor",
        "supervision",
        "publisher",
        "publication",
        "publish",
        "mount",
        "storage",
        "model",
        "llm",
        "obs",
        "aws",
        "iam",
        "sts",
        "relay",
        "bot",
        "license",
        "signing",
        "private",
        "session",
        "service",
        "security",
        "client",
        "auth",
        "api",
        "access",
    }
)
_SECRET_NOUN: Final[frozenset[str]] = frozenset(
    {
        "identity",
        "key",
        "keys",
        "cred",
        "creds",
        "role",
        "cert",
        "endpoint",
        "account",
        "auth",
        "secret",
        "token",
        "password",
    }
)
_ENV_BLOCK_PFX: Final[tuple[str, ...]] = (
    "SUPERVISOR_",
    "MODEL_TOKEN",
    "SUPERVISION_",
    "MODEL_SECRET",
    "PUBLISHER_",
    "MODEL_KEY",
    "PUBLICATION_",
    "MODEL_IDENTITY",
    "PUBLISH_",
    "MODEL_CRED",
    "MOUNT_",
    "MODEL_AUTH_",
    "OBS_",
    "MODEL_API_",
    "AWS_",
    "IAM_",
    "STS_",
    "KUBE",
    "RELAY_",
    "PHYTOMNI_RELAY_",
    "OPENAI_",
    "ANTHROPIC_",
    "GOOGLE_APPLICATION_CREDENTIALS",
)
_WORK_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {"XDG_CACHE_HOME", "TMPDIR", "PYTHONUSERBASE", "PIP_TARGET", "HOME"}
)
_BAD_FILE_SEGS: Final[frozenset[str]] = frozenset(
    {".ssh", ".netrc", ".license_key", ".kube", ".envrc", ".env", ".aws"}
)
_BAD_FILE_EXTS: Final[tuple[str, ...]] = (
    ".pfx",
    ".pem",
    ".p12",
    ".key",
    ".kdbx",
)
BROAD_ROOTS: Final[frozenset[str]] = frozenset(
    {
        "/",
        "/tmp",
        "/home",
        "/isolated_workspaces",
        "/delivery-store",
        "/input-bundles",
        "/runtime-bundles",
        "/exec/f",
        "/exec/i",
        "/exec/p",
        "/exec",
        "/agent_data/user_data",
        "/agent_data/shared",
        "/agent_data",
    }
)
START_KEYS: Final[frozenset[str]] = frozenset(
    {
        "run_id",
        "owner_id",
        "generation",
        "dispatch_key",
        "child_id",
        "attempt_seq",
    }
)
DOMAIN_KEYS: Final[frozenset[str]] = frozenset(
    {
        "version",
        "readonly",
        "publisher_only",
        "mounted_in_execution",
        "initial_empty",
        "domain",
        "container_path",
        "backing_root",
    }
)
MOUNT_KEYS: Final[frozenset[str]] = frozenset(
    {"target", "source", "readonly", "name", "domain"}
)
LAYOUT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "work_root",
        "work_dir",
        "trusted_launcher",
        "tmp_dir",
        "start",
        "schema_version",
        "runtime_version",
        "runtime_manifest_digest",
        "root",
        "program_root",
        "private_alias",
        "param_keys",
        "output",
        "native_cwd",
        "mounts",
        "logs_dir",
        "input_version",
        "input_root",
        "input_paths",
        "home_dir",
        "history_pattern",
        "history",
        "env_keys",
        "domains",
        "digest",
        "deps_dir",
        "delivery_version",
        "delivery_root",
        "contract_name",
        "contract_generation",
        "cli_args",
        "cache_dir",
        "binding_digest",
        "archive_entries",
    }
)
SUBDIR_NAMES: Final[tuple[tuple[str, str], ...]] = (
    ("work_dir", "work"),
    ("output", "out"),
    ("home_dir", "home"),
    ("tmp_dir", "tmp"),
    ("deps_dir", "deps"),
    ("logs_dir", "logs"),
    ("cache_dir", "cache"),
)
REQUIRED_SUBDIRS: Final[tuple[str, ...]] = (
    "output",
    "history",
    "work_dir",
    "home_dir",
    "tmp_dir",
    "deps_dir",
    "logs_dir",
    "cache_dir",
)
PATH_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "native_cwd",
        "cache_dir",
        "logs_dir",
        "deps_dir",
        "tmp_dir",
        "home_dir",
        "history",
        "output",
        "work_dir",
        "trusted_launcher",
        "work_root",
        "input_root",
        "program_root",
    }
)


class LayoutError(ValueError):
    """Fail-closed layout parsing or isolation validation error."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def strict_int(val: object) -> bool:
    """Return whether ``val`` is a plain ``int`` and not a ``bool``."""
    return isinstance(val, int) and not isinstance(val, bool)


def bad_text(text: str) -> bool:
    """Return whether text contains backslashes, outer spaces, or controls."""
    return (
        "\\" in text
        or text != text.strip()
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in text)
    )


def check_segment(value: object, label: str) -> str:
    """Validate one strict traversal-free start-identity segment."""
    if (
        not isinstance(value, str)
        or bad_text(value)
        or "/" in value
        or ".." in value
        or not _SEG_RE.fullmatch(value)
    ):
        raise LayoutError("invalid_identifier", f"{label}={value!r}")
    return value


def check_pinned(value: object, label: str) -> str:
    """Validate a pinned non-floating version or component identifier."""
    if not isinstance(value, str) or not value:
        raise LayoutError("invalid_identifier", label)
    if is_forbidden_token(value):
        raise LayoutError("floating_version_forbidden", value)
    if not is_pinned_id(value) or ".." in value:
        raise LayoutError("invalid_identifier", f"{label}={value}")
    return value


def abs_path(value: object, label: str) -> PurePosixPath:
    """Validate and normalize an absolute traversal-free POSIX path."""
    if not isinstance(value, str) or not value:
        raise LayoutError("invalid_path", label)
    if bad_text(value) or not value.startswith("/") or "//" in value:
        raise LayoutError("invalid_path", f"{label}={value!r}")
    norm = "/" if value == "/" else value.rstrip("/")
    parts = norm.split("/")[1:] if norm != "/" else []
    if any(seg in {".", ".."} for seg in parts):
        raise LayoutError("path_traversal_forbidden", f"{label}={value}")
    return PurePosixPath(norm)


def rel_path(value: object, label: str) -> str:
    """Validate a normalized relative POSIX path without traversal."""
    if not isinstance(value, str) or not value:
        raise LayoutError("invalid_path", label)
    if (
        bad_text(value)
        or value.startswith("/")
        or value.endswith("/")
        or "//" in value
    ):
        raise LayoutError("invalid_path", f"{label}={value!r}")
    if any(seg in {"", ".", ".."} for seg in value.split("/")):
        raise LayoutError("path_traversal_forbidden", f"{label}={value}")
    if posixpath.normpath(value) != value:
        raise LayoutError("invalid_path", f"{label}={value!r}")
    return value


def within(child: PurePosixPath, parent: PurePosixPath) -> bool:
    """Return whether ``child`` equals or lies inside ``parent``."""
    return child == parent or child.is_relative_to(parent)


def overlap(left: PurePosixPath, right: PurePosixPath) -> bool:
    """Return whether either POSIX path encloses the other."""
    return within(left, right) or within(right, left)


def sensitive_key(name: str) -> bool:
    """Return whether a key or path token suggests secrets or identities."""
    tokens = {
        tok.lower() for tok in _SPLIT_RE.split(_CAMEL_RE.sub("_", name)) if tok
    }
    return bool(tokens & _SECRET_SOLO) or (
        bool(tokens & _SECRET_SCOPE) and bool(tokens & _SECRET_NOUN)
    )


def env_key_blocked(key: str) -> bool:
    """Return whether an environment variable name is forbidden in tasks."""
    return key.upper().startswith(_ENV_BLOCK_PFX) or sensitive_key(key)


def _scan_secret_text(text: str, label: str) -> None:
    if any(pattern.search(text) for pattern in _SECRET_RES):
        raise LayoutError("forbidden_secret_value", label)


def check_file_list(paths: tuple[str, ...], label: str) -> tuple[str, ...]:
    """Validate relative input or downloadable-archive path lists."""
    for entry in paths:
        rel = rel_path(entry, label)
        segs = [part.lower() for part in rel.split("/")]
        leaf = segs[-1]
        if (
            any(part in _BAD_FILE_SEGS for part in segs)
            or leaf.startswith((".env.", "id_rsa", "id_ed25519"))
            or leaf.endswith(_BAD_FILE_EXTS)
            or sensitive_key(rel)
        ):
            raise LayoutError("forbidden_secret_path", f"{label}:{rel}")
    return tuple(sorted(paths))


def check_params(params: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Recursively validate task parameter keys and string values."""
    if params is None:
        return ()
    if not isinstance(params, Mapping):
        raise LayoutError("invalid_type", "params must be an object")
    stack: list[tuple[str, object]] = [("params", params)]
    while stack:
        label, node = stack.pop()
        if isinstance(node, Mapping):
            for key, sub in node.items():
                if not isinstance(key, str) or not key.strip():
                    raise LayoutError("invalid_param_key", label)
                if sensitive_key(key):
                    raise LayoutError("forbidden_secret_key", f"{label}.{key}")
                stack.append((f"{label}.{key}", sub))
        elif isinstance(node, (list, tuple)):
            for idx, elem in enumerate(node):
                stack.append((f"{label}[{idx}]", elem))
        elif isinstance(node, str):
            _scan_secret_text(node, label)
    return tuple(sorted(params.keys()))


def check_env_map(
    env: Mapping[str, str] | None, work_root: PurePosixPath
) -> tuple[str, ...]:
    """Validate task env entries and keep workdir variables inside ``W``."""
    if env is None:
        return ()
    if not isinstance(env, Mapping):
        raise LayoutError("invalid_type", "env must be an object")
    for key, val in env.items():
        if not isinstance(key, str) or not key or not isinstance(val, str):
            raise LayoutError("invalid_env", repr(key))
        if env_key_blocked(key):
            raise LayoutError("forbidden_secret_env", key)
        _scan_secret_text(val, f"env.{key}")
        if key.upper() in _WORK_ENV_KEYS and not within(
            abs_path(val, f"env.{key}"), work_root
        ):
            raise LayoutError("env_outside_workspace", key)
    return tuple(sorted(env.keys()))


def check_cli(cli_args: Sequence[str]) -> tuple[str, ...]:
    """Reject secret-bearing CLI flags, assignments, and marker strings."""
    for item in cli_args:
        if not isinstance(item, str) or bad_text(item):
            raise LayoutError("invalid_cli_arg", repr(item))
        _scan_secret_text(item, "cli_args")
        if "=" in item:
            lhs, rhs = item.split("=", maxsplit=1)
            if sensitive_key(lhs.lstrip("-")):
                raise LayoutError("forbidden_secret_cli", lhs)
            _scan_secret_text(rhs, "cli_args")
        elif item.startswith("-") and sensitive_key(item.lstrip("-")):
            raise LayoutError("forbidden_secret_cli", item)
    return tuple(cli_args)
