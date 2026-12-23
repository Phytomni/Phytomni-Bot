# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Shared offline test fixtures for GenomeAgent execution isolation tests."""

from __future__ import annotations

import hashlib
import sqlite3
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

import pytest

__all__ = [
    "ConcurrencyBarrier",
    "FakeClock",
    "FakePlatform",
    "FakeTempStorage",
    "PlatformBinding",
    "PlatformCreatePost",
    "StorageOp",
]


@dataclass(frozen=True, slots=True)
class StorageOp:
    """One recorded operation against :class:`FakeTempStorage`."""

    op: str
    rel_path: str
    sha256: str | None
    allowed: bool
    reason: str = ""


class PlatformCreatePost(NamedTuple):
    """One recorded create-task POST received by :class:`FakePlatform`."""

    seq: int
    payload: dict[str, Any]
    channel: str
    app_id: str
    routing_mode: str
    origin: str
    job_id: str
    instance_id: str
    outcome: str


@dataclass(frozen=True, slots=True)
class PlatformBinding:
    """One recorded app/spec binding observed by :class:`FakePlatform`."""

    job_id: str
    channel: str
    app_id: str
    compute_resource: str | None
    automatic: bool


class FakeClock:
    """Deterministic injectable clock with UTC integer-second precision."""

    def __init__(
        self,
        initial_epoch: int = 1_766_534_400,
        initial_monotonic: float = 0.0,
    ) -> None:
        self._utc_epoch = float(initial_epoch)
        self._monotonic = float(initial_monotonic)

    def now_epoch(self) -> int:
        """Return current synthetic UTC time as integer seconds."""
        return int(self._utc_epoch)

    def now_utc(self) -> datetime:
        """Return current synthetic UTC time as a timezone-aware datetime."""
        return datetime.fromtimestamp(self.now_epoch(), tz=UTC)

    def monotonic(self) -> float:
        """Return current synthetic monotonic clock seconds."""
        return self._monotonic

    def advance(self, seconds: float) -> float:
        """Advance both UTC and monotonic clocks without sleeping."""
        if seconds < 0:
            raise ValueError("seconds must be non-negative")
        self._utc_epoch += seconds
        self._monotonic += seconds
        return self._monotonic


class FakeTempStorage:
    """Root-confined temporary storage stub with digest and write tracking."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._readonly: set[str] = set()
        self.operations: list[StorageOp] = []

    def _resolve(self, rel_path: str) -> tuple[str, Path]:
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ValueError(f"absolute path forbidden: {rel_path}")
        resolved = (self.root / candidate).resolve()
        try:
            normalized = resolved.relative_to(self.root).as_posix()
        except ValueError as exc:
            raise ValueError(f"path escapes storage root: {rel_path}") from exc
        if normalized in ("", "."):
            raise ValueError(f"invalid relative path: {rel_path}")
        return normalized, resolved

    def _digest_bytes(self, data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def mark_readonly(self, rel_path: str) -> None:
        """Mark one relative path immutable against writes and deletes."""
        normalized, _target = self._resolve(rel_path)
        self._readonly.add(normalized)

    def write_bytes(self, rel_path: str, data: bytes) -> Path:
        """Write bytes under the confined root unless marked read-only."""
        normalized, target = self._resolve(rel_path)
        if normalized in self._readonly:
            self.operations.append(
                StorageOp("write", normalized, None, False, "readonly")
            )
            raise PermissionError(f"read-only path: {normalized}")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        self.operations.append(
            StorageOp("write", normalized, self._digest_bytes(data), True)
        )
        return target

    def read_bytes(self, rel_path: str) -> bytes:
        """Read bytes from the confined root and log the access."""
        normalized, target = self._resolve(rel_path)
        data = target.read_bytes()
        self.operations.append(
            StorageOp("read", normalized, self._digest_bytes(data), True)
        )
        return data

    def delete(self, rel_path: str) -> None:
        """Delete one file under the confined root unless read-only."""
        normalized, target = self._resolve(rel_path)
        if normalized in self._readonly:
            self.operations.append(
                StorageOp("delete", normalized, None, False, "readonly")
            )
            raise PermissionError(f"read-only path: {normalized}")
        target.unlink()
        self.operations.append(StorageOp("delete", normalized, None, True))

    def exists(self, rel_path: str) -> bool:
        """Return whether a confined relative path currently exists."""
        _normalized, target = self._resolve(rel_path)
        return target.exists()

    def digest(self, rel_path: str) -> str:
        """Return the SHA-256 hex digest of a confined file."""
        return self._digest_bytes(self.read_bytes(rel_path))

    def snapshot_digests(self) -> dict[str, str]:
        """Return SHA-256 digests for all files currently under root."""
        digests: dict[str, str] = {}
        for item in sorted(self.root.rglob("*")):
            if item.is_file():
                rel = item.relative_to(self.root).as_posix()
                digests[rel] = self._digest_bytes(item.read_bytes())
        return digests


@dataclass
class FakePlatform:
    """Fault-injectable platform stub recording creates, bindings, exits."""

    create_posts: list[PlatformCreatePost] = field(default_factory=list)
    bindings: list[PlatformBinding] = field(default_factory=list)
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    instances: list[dict[str, Any]] = field(default_factory=list)
    exits: list[dict[str, Any]] = field(default_factory=list)
    _fault_queue: deque[str] = field(default_factory=deque)
    _counters: list[int] = field(default_factory=lambda: [0, 0])

    @property
    def create_post_count(self) -> int:
        """Return total number of recorded create POST attempts."""
        return len(self.create_posts)

    def inject_fault(self, outcome: str) -> None:
        """Queue one fault outcome for the next submit call."""
        allowed = {"ok", "timeout", "error_500", "drop_ack", "recreate"}
        if outcome not in allowed:
            raise ValueError(f"unsupported fault outcome: {outcome}")
        self._fault_queue.append(outcome)

    def _next_ids(self) -> tuple[int, str, str]:
        self._counters[0] += 1
        self._counters[1] += 1
        return (
            self._counters[0],
            f"job-{self._counters[0]:04d}",
            f"inst-{self._counters[1]:04d}",
        )

    def _record_job_state(
        self,
        job_id: str,
        instance_id: str,
        meta: tuple[str, str, bool, str],
    ) -> dict[str, Any]:
        app_id, origin, automatic, outcome = meta
        state: dict[str, Any] = {
            "id": job_id,
            "status": "RUNNING",
            "app_id": app_id,
            "instance_id": instance_id,
            "automatic": automatic,
        }
        self.jobs[job_id] = state
        self.instances.append(
            {"job_id": job_id, "instance_id": instance_id, "origin": origin}
        )
        if outcome == "recreate":
            self._counters[1] += 1
            recreated_id = f"inst-{self._counters[1]:04d}"
            self.instances.append(
                {
                    "job_id": job_id,
                    "instance_id": recreated_id,
                    "origin": "platform_recreate",
                }
            )
            state["instance_id"] = recreated_id
        return state

    def submit_job(
        self,
        payload: dict[str, Any],
        *,
        channel: str = "direct",
        app_id: str = "",
        routing_mode: str = "manual",
        origin: str = "initial",
    ) -> dict[str, Any]:
        """Record one job submission and apply any queued fault."""
        seq, job_id, instance_id = self._next_ids()
        outcome = self._fault_queue.popleft() if self._fault_queue else "ok"
        resolved_app = app_id or str(payload.get("tool_id") or "")
        compute_raw = payload.get("compute_resource")
        automatic = bool(payload.get("automatic", False))
        self.create_posts.append(
            PlatformCreatePost(
                seq=seq,
                payload=dict(payload),
                channel=channel,
                app_id=resolved_app,
                routing_mode=routing_mode,
                origin=origin,
                job_id=job_id,
                instance_id=instance_id,
                outcome=outcome,
            )
        )
        self.bindings.append(
            PlatformBinding(
                job_id=job_id,
                channel=channel,
                app_id=resolved_app,
                compute_resource=(
                    str(compute_raw) if compute_raw is not None else None
                ),
                automatic=automatic,
            )
        )
        if outcome == "timeout":
            raise TimeoutError(f"injected timeout for {job_id}")
        if outcome == "error_500":
            raise RuntimeError(f"injected HTTP 500 for {job_id}")
        state = self._record_job_state(
            job_id, instance_id, (resolved_app, origin, automatic, outcome)
        )
        if outcome == "drop_ack":
            raise ConnectionError(f"injected dropped ack for {job_id}")
        return dict(state)

    def record_exit(
        self,
        job_id: str,
        instance_id: str,
        exit_code: int,
        reason: str,
    ) -> None:
        """Record a terminal exit event for one simulated job instance."""
        self.exits.append(
            {
                "job_id": job_id,
                "instance_id": instance_id,
                "exit_code": exit_code,
                "reason": reason,
            }
        )
        if job_id in self.jobs:
            self.jobs[job_id]["status"] = (
                "SUCCEEDED" if exit_code == 0 else "FAILED"
            )


class ConcurrencyBarrier:
    """Deterministic barrier and SQLite connection-pair helper for races."""

    def __init__(self, parties: int = 2, timeout: float = 5.0) -> None:
        self._barrier = threading.Barrier(parties, timeout=timeout)
        self.timeout = timeout

    def wait(self) -> int:
        """Block until all parties arrive or timeout expires."""
        return self._barrier.wait()

    def reset(self) -> None:
        """Reset the barrier for a subsequent synchronization round."""
        self._barrier.reset()

    @contextmanager
    def sqlite_pair(
        self, db_path: Path
    ) -> Iterator[tuple[sqlite3.Connection, sqlite3.Connection]]:
        """Yield two independent autocommit SQLite connections to db_path."""
        conn_a = sqlite3.connect(
            str(db_path),
            timeout=self.timeout,
            isolation_level=None,
            check_same_thread=False,
        )
        conn_b = sqlite3.connect(
            str(db_path),
            timeout=self.timeout,
            isolation_level=None,
            check_same_thread=False,
        )
        try:
            yield conn_a, conn_b
        finally:
            conn_a.close()
            conn_b.close()


@pytest.fixture
def fake_clock() -> FakeClock:
    """Provide a deterministic UTC/monotonic synthetic clock."""
    return FakeClock()


@pytest.fixture
def fake_storage(tmp_path: Path) -> FakeTempStorage:
    """Provide a root-confined temporary storage stub."""
    return FakeTempStorage(tmp_path / "storage")


@pytest.fixture
def fake_platform() -> FakePlatform:
    """Provide a fault-injectable platform stub."""
    return FakePlatform()


@pytest.fixture
def concurrency_barrier() -> ConcurrencyBarrier:
    """Provide a deterministic two-party barrier for concurrency tests."""
    return ConcurrencyBarrier(parties=2, timeout=5.0)
