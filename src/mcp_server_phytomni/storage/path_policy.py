# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared runtime ID and path construction helpers.

Classes: PathPolicyError, IdFactory, RunIdentity, StartKey.
Functions: resolve_user_id, safe_path_segment, run_root_key, task_root_key,
    task_output_key, shared_output_key, shared_job_output_key, task_tmp_key,
    task_downloads_key, create_start_key, private_workspace_root_key.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from secrets import token_hex

from ..config.relay_mode import relay_mode_enabled

__all__ = [
    "AGENT_DATA_ROOT",
    "DEFAULT_USER_ID",
    "EXECUTION_WORKSPACES_ROOT",
    "USER_DATA_ROOT",
    "IdFactory",
    "PathPolicyError",
    "RunIdentity",
    "StartKey",
    "create_start_key",
    "private_workspace_root_key",
    "resolve_user_id",
    "run_root_key",
    "safe_path_segment",
    "shared_job_output_key",
    "shared_output_key",
    "task_downloads_key",
    "task_output_key",
    "task_root_key",
    "task_tmp_key",
]

DEFAULT_USER_ID = "anonymous"
AGENT_DATA_ROOT = "agent_data"
USER_DATA_ROOT = f"{AGENT_DATA_ROOT}/user_data"
EXECUTION_WORKSPACES_ROOT = "isolated_workspaces"

_SAFE_SEGMENT_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")
_START_SEGMENT_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,179}$")
_START_KEY_FIELDS = frozenset(
    {
        "attempt_seq",
        "child_id",
        "dispatch_key",
        "generation",
        "owner_id",
        "run_id",
    }
)


class PathPolicyError(ValueError):
    """Raised when a runtime ID or path segment is unsafe."""


class IdFactory:
    """Factory for traceable runtime IDs without UUID-shaped path segments.

    Attributes:
        _now: Callable returning the current datetime.
        _token_factory: Callable returning random token text.
    """

    def __init__(
        self,
        now: Callable[[], datetime] | None = None,
        token_factory: Callable[[int], str] = token_hex,
    ) -> None:
        """Initialize the factory with injectable clocks for tests.

        Args:
            now: Optional callable returning current datetime
                (default uses system clock).
            token_factory: Callable returning random token string
                (default uses token_hex).
        """
        self._now = now or (lambda: datetime.now(UTC))
        self._token_factory = token_factory

    def current_utc(self) -> datetime:
        """Return the current time normalized to UTC.

        Returns:
            datetime: Current time in UTC timezone.
        """
        current = self._now()
        if current.tzinfo is None:
            return current.replace(tzinfo=UTC)
        return current.astimezone(UTC)

    def date_stamp(self, current: datetime | None = None) -> str:
        """Return a compact UTC date stamp.

        Args:
            current: Optional datetime to use instead of now (for testing).

        Returns:
            str: Date stamp in format YYYYMMDD.
        """
        return self._utc(current).strftime("%Y%m%d")

    def new_id(
        self,
        kind: str,
        *parts: object,
        current: datetime | None = None,
    ) -> str:
        """Return a timestamped ID with optional readable context parts.

        Args:
            kind: ID kind/scope (e.g., 'run', 'task').
            *parts: Optional path-safe string parts for readability.
            current: Optional datetime to use instead of now (for testing).

        Returns:
            str: Timestamp-based ID in format
                YYYYMMDDTHHMMSSZ-kind-parts-token.
        """
        timestamp = self._utc(current).strftime("%Y%m%dT%H%M%SZ")
        safe_parts = [safe_path_segment(kind, "id")]
        safe_parts.extend(
            safe_path_segment(part, "part")
            for part in parts
            if str(part or "").strip()
        )
        safe_parts.append(safe_path_segment(self._token_factory(4), "token"))
        return "-".join([timestamp, *safe_parts])

    def run_id(
        self,
        scope: str = "run",
        user_id: str | None = None,
        current: datetime | None = None,
    ) -> str:
        """Return a run ID suitable for task and temporary paths.

        Args:
            scope: ID scope (default 'run').
            user_id: Optional user ID to include in the run ID.
            current: Optional datetime to use instead of now (for testing).

        Returns:
            str: Run ID string.
        """
        if user_id:
            return self.new_id(scope, user_id, current=current)
        return self.new_id(scope, current=current)

    @staticmethod
    def _utc(current: datetime | None = None) -> datetime:
        """Return a provided timestamp normalized to UTC."""
        if current is None:
            return datetime.now(UTC)
        if current.tzinfo is None:
            return current.replace(tzinfo=UTC)
        return current.astimezone(UTC)


@dataclass(frozen=True)
class RunIdentity:
    """Identity shared by all generated paths for one workflow run.

    Attributes:
        user_id: Sanitized user identifier used in run paths.
        run_id: Traceable run identifier shared across workflow outputs.
        created_at: UTC timestamp used for date-stamped path layout.
    """

    user_id: str
    run_id: str
    created_at: datetime

    @classmethod
    def create(
        cls,
        user_id: str | None = None,
        scope: str = "run",
        id_factory: IdFactory | None = None,
    ) -> RunIdentity:
        """Create a sanitized user identity and matching run ID.

        Args:
            user_id: Optional user identifier
                (uses anonymous fallback if None).
            scope: ID scope string (default 'run').
            id_factory: Optional IdFactory instance (creates new one if None).

        Returns:
            RunIdentity: New identity with user_id, run_id, and created_at.
        """
        factory = id_factory or IdFactory()
        created_at = factory.current_utc()
        safe_user_id = resolve_user_id(user_id)
        return cls(
            user_id=safe_user_id,
            run_id=factory.run_id(scope, safe_user_id, current=created_at),
            created_at=created_at,
        )

    @property
    def date_stamp(self) -> str:
        """Return the UTC date stamp for this run.

        Returns:
            str: Date stamp in format YYYYMMDD.
        """
        return self.created_at.strftime("%Y%m%d")

    def scoped_id(self, kind: str, *parts: object) -> str:
        """Return a readable ID scoped under this run.

        Args:
            kind: ID kind/scope (e.g., 'task', 'output').
            *parts: Optional path-safe string parts for readability.

        Returns:
            str: Scoped ID string in format kind-parts-run_id.
        """
        safe_parts = [safe_path_segment(kind, "id")]
        safe_parts.extend(
            safe_path_segment(part, "part")
            for part in parts
            if str(part or "").strip()
        )
        return "-".join([*safe_parts, self.run_id])


def resolve_user_id(user_id: str | None) -> str:
    """Return a safe user ID, falling back to the shared anonymous user.

    In relay mode a configured ``RELAY_USER_ID`` (the operator-assigned
    tenant id) overrides the passed user id, because the server-side OBS
    relay confines every object key to ``agent_data/{user_data,uploads}/
    <key.user_id>/`` and the child must produce keys under that same
    tenant segment. The env is read directly (like ``relay_mode_enabled``)
    to avoid building a ``ServerConfig`` in this leaf path helper.

    Args:
        user_id: Raw user ID string (None or empty uses 'anonymous').

    Returns:
        str: Sanitized user ID string safe for path usage.
    """
    if relay_mode_enabled():
        relay_user = os.environ.get(
            "PHYTOMNI_RELAY_USER_ID"
        ) or os.environ.get("RELAY_USER_ID")
        if relay_user:
            return safe_path_segment(relay_user, DEFAULT_USER_ID)
    return safe_path_segment(user_id or DEFAULT_USER_ID, DEFAULT_USER_ID)


def safe_path_segment(value: object, fallback: str) -> str:
    """Return one path-safe segment or raise on traversal-like input.

    Args:
        value: Object to convert to path-safe string.
        fallback: Fallback string if value is empty or None.

    Returns:
        str: Path-safe segment string.

    Raises:
        PathPolicyError: If value or fallback contains path
            separators or traversal.
    """
    raw_value = str(value or "").strip()
    candidate = raw_value or fallback
    if _contains_path_separator(candidate) or candidate in {".", ".."}:
        raise PathPolicyError(f"Unsafe path segment: {value!r}")

    safe_value = _SAFE_SEGMENT_PATTERN.sub("-", candidate).strip("._-")
    if safe_value:
        return safe_value
    if fallback in {".", ".."} or _contains_path_separator(fallback):
        raise PathPolicyError(f"Unsafe fallback segment: {fallback!r}")
    return _SAFE_SEGMENT_PATTERN.sub("-", fallback).strip("._-")


def run_root_key(identity: RunIdentity) -> str:
    """Return the OBS object-key prefix for one workflow run.

    Args:
        identity: RunIdentity instance with user_id, run_id, date_stamp.

    Returns:
        str: OBS object-key prefix for the run directory.
    """
    return (
        f"{USER_DATA_ROOT}/{identity.user_id}/runs/"
        f"{identity.date_stamp}/{identity.run_id}/"
    )


def task_root_key(identity: RunIdentity, task: str) -> str:
    """Return the OBS object-key prefix for one task in a run.

    Args:
        identity: RunIdentity instance with user_id, run_id, date_stamp.
        task: Task identifier string.

    Returns:
        str: OBS object-key prefix for the task directory.
    """
    return f"{run_root_key(identity)}{safe_path_segment(task, 'task')}/"


def task_output_key(identity: RunIdentity, task: str) -> str:
    """Return the OBS object-key prefix for task outputs.

    Args:
        identity: RunIdentity instance with user_id, run_id, date_stamp.
        task: Task identifier string.

    Returns:
        str: OBS object-key prefix for task output directory.
    """
    return f"{task_root_key(identity, task)}output/"


def shared_output_key(fingerprint: str) -> str:
    """Return the content-addressed OBS output prefix for a fingerprint.

    The path carries no ``user_id`` so an identical analysis dedupes
    across tenants without leaking the prior submitter's namespace. Read
    access is gated at the relay by possession of the fingerprint (it is
    a sha256 of the canonical inputs, so it is unguessable).

    Args:
        fingerprint: ``analyst_task_fingerprint`` hex digest.

    Returns:
        str: ``agent_data/shared/<fingerprint>/output/`` object-key prefix.
    """
    return f"{AGENT_DATA_ROOT}/shared/{fingerprint}/output/"


def shared_job_output_key(fingerprint: str, job_id: str) -> str:
    """Return one isolated job directory under a shared fingerprint.

    Cross-user public-data cache stays keyed by ``fingerprint``. Each
    new EI submission writes under ``jobs/<job_id>/`` so harvest lists
    only that job, not leftover objects from earlier hits on the same
    digest.
    """
    return (
        f"{AGENT_DATA_ROOT}/shared/{safe_path_segment(fingerprint, 'fp')}/"
        f"jobs/{safe_path_segment(job_id, 'job')}/output/"
    )


def task_tmp_key(
    identity: RunIdentity,
    task: str,
    object_name: str | None = None,
) -> str:
    """Return a task temporary prefix, optionally with a safe object name.

    Args:
        identity: RunIdentity instance with user_id, run_id, date_stamp.
        task: Task identifier string.
        object_name: Optional object name to append to the prefix.

    Returns:
        str: OBS object-key prefix for task temporary directory or object.
    """
    tmp_key = f"{task_root_key(identity, task)}tmp/"
    if object_name is None:
        return tmp_key
    return f"{tmp_key}{safe_path_segment(object_name, 'object')}"


def task_downloads_key(identity: RunIdentity, task: str) -> str:
    """Return the OBS object-key prefix for per-run downloaded artifacts.

    Args:
        identity: RunIdentity instance with user_id, run_id, date_stamp.
        task: Task identifier string.

    Returns:
        str: OBS object-key prefix for task download directory.
    """
    return f"{task_root_key(identity, task)}downloads/"


def _contains_path_separator(value: str) -> bool:
    """Return whether a value contains path separators."""
    return "/" in value or "\\" in value


def _validate_start_segment(value: object, field_name: str) -> str:
    """Validate one strict, traversal-free execution start segment."""
    if not isinstance(value, str):
        raise PathPolicyError(f"{field_name} must be a string")
    if (
        not value
        or value != value.strip()
        or _contains_path_separator(value)
        or ".." in value
        or not _START_SEGMENT_PATTERN.fullmatch(value)
    ):
        raise PathPolicyError(f"Unsafe {field_name}: {value!r}")
    return value


def _validate_positive_int(value: object, field_name: str) -> int:
    """Validate a strict positive integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise PathPolicyError(
            f"{field_name} must be a positive int, got {value!r}"
        )
    return value


@dataclass(frozen=True, slots=True)
class StartKey:
    """Immutable, non-rebindable identity for one actual execution start.

    Attributes:
        owner_id: Sanitized tenant/user identifier owning this execution.
        run_id: Traceable parent workflow run identifier.
        child_id: Traceable logical child-task identifier under ``run_id``.
        attempt_seq: Strict positive execution attempt sequence number.
        generation: Strict positive authorization generation number.
        dispatch_key: Unique per-start dispatch token preventing reuse.
    """

    owner_id: str
    run_id: str
    child_id: str
    attempt_seq: int
    generation: int
    dispatch_key: str

    def __post_init__(self) -> None:
        """Validate every field eagerly so instances stay canonical."""
        _validate_start_segment(self.owner_id, "owner_id")
        _validate_start_segment(self.run_id, "run_id")
        _validate_start_segment(self.child_id, "child_id")
        _validate_positive_int(self.attempt_seq, "attempt_seq")
        _validate_positive_int(self.generation, "generation")
        _validate_start_segment(self.dispatch_key, "dispatch_key")

    def to_dict(self) -> dict[str, str | int]:
        """Serialize this start key to a neutral JSON-compatible dict."""
        return {
            "attempt_seq": self.attempt_seq,
            "child_id": self.child_id,
            "dispatch_key": self.dispatch_key,
            "generation": self.generation,
            "owner_id": self.owner_id,
            "run_id": self.run_id,
        }

    @classmethod
    def from_dict(cls, raw: object) -> StartKey:
        """Strictly parse a neutral mapping into an immutable StartKey."""
        if not isinstance(raw, Mapping) or not all(
            isinstance(key, str) for key in raw
        ):
            raise PathPolicyError("StartKey payload must be a JSON object")
        keys = set(raw.keys())
        missing = sorted(_START_KEY_FIELDS - keys)
        if missing:
            raise PathPolicyError(f"StartKey missing field: {missing[0]}")
        extra = sorted(keys - _START_KEY_FIELDS)
        if extra:
            raise PathPolicyError(f"StartKey unknown field: {extra[0]}")
        return cls(
            owner_id=_validate_start_segment(raw["owner_id"], "owner_id"),
            run_id=_validate_start_segment(raw["run_id"], "run_id"),
            child_id=_validate_start_segment(raw["child_id"], "child_id"),
            attempt_seq=_validate_positive_int(
                raw["attempt_seq"], "attempt_seq"
            ),
            generation=_validate_positive_int(raw["generation"], "generation"),
            dispatch_key=_validate_start_segment(
                raw["dispatch_key"], "dispatch_key"
            ),
        )

    @classmethod
    def create(
        cls,
        identity: RunIdentity,
        *,
        child_label: str = "child",
        attempt_seq: int = 1,
        generation: int = 1,
        id_factory: IdFactory | None = None,
    ) -> StartKey:
        """Derive a traceable start key from ``RunIdentity`` and ``IdFactory``.

        Args:
            identity: Parent workflow run identity.
            child_label: Readable label used when minting a new child ID.
            attempt_seq: Strict positive attempt sequence number.
            generation: Strict positive authorization generation number.
            id_factory: Optional factory for deterministic test IDs.

        Returns:
            StartKey: New immutable, non-rebindable start identity.
        """
        factory = id_factory or IdFactory()
        safe_label = safe_path_segment(child_label, "child")
        resolved_child = identity.scoped_id("child", safe_label)
        attempt_val = _validate_positive_int(attempt_seq, "attempt_seq")
        gen_val = _validate_positive_int(generation, "generation")
        dispatch_key = factory.new_id(
            "dispatch",
            safe_label,
            f"a{attempt_val}",
            f"g{gen_val}",
        )
        return cls(
            owner_id=identity.user_id,
            run_id=identity.run_id,
            child_id=resolved_child,
            attempt_seq=attempt_val,
            generation=gen_val,
            dispatch_key=dispatch_key,
        )

    def next_attempt(
        self,
        *,
        generation: int | None = None,
        id_factory: IdFactory | None = None,
    ) -> StartKey:
        """Mint a fresh replacement start key preserving logical child scope.

        Increments ``attempt_seq``, optionally advances ``generation``, and
        generates a new unique ``dispatch_key`` so replacement instances never
        reuse the prior execution's backing root.
        """
        factory = id_factory or IdFactory()
        next_seq = self.attempt_seq + 1
        next_gen = (
            self.generation + 1
            if generation is None
            else _validate_positive_int(generation, "generation")
        )
        dispatch_key = factory.new_id(
            "dispatch",
            f"a{next_seq}",
            f"g{next_gen}",
        )
        return StartKey(
            owner_id=self.owner_id,
            run_id=self.run_id,
            child_id=self.child_id,
            attempt_seq=next_seq,
            generation=next_gen,
            dispatch_key=dispatch_key,
        )


def create_start_key(
    identity: RunIdentity,
    *,
    child_label: str = "child",
    attempt_seq: int = 1,
    generation: int = 1,
    id_factory: IdFactory | None = None,
) -> StartKey:
    """Create a traceable, non-rebindable execution :class:`StartKey`."""
    return StartKey.create(
        identity,
        child_label=child_label,
        attempt_seq=attempt_seq,
        generation=generation,
        id_factory=id_factory,
    )


def private_workspace_root_key(start: StartKey) -> str:
    """Return the unique private writable backing root key for ``start``.

    Includes every identity component so initial attempts, replacements,
    sibling children, and independent requests sharing a content fingerprint
    never collide on underlying backing storage.
    """
    if not isinstance(start, StartKey):
        raise PathPolicyError("start must be a StartKey instance")
    return (
        f"{EXECUTION_WORKSPACES_ROOT}/{start.owner_id}/{start.run_id}/"
        f"{start.child_id}/"
        f"attempt-{start.attempt_seq}-gen-{start.generation}-"
        f"{start.dispatch_key}"
    )
