# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Join Research admission and its Runtime root without reserving replays."""

from __future__ import annotations

import sqlite3
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from ..runtime.execution_entrypoint_v2 import (
    CanonicalReservationIdentity,
    bind_execution_worker,
    invoke_public_agent,
)
from ..runtime.execution_journal_v2 import ExecutionStatus
from ..runtime.execution_reservation_v2 import (
    ExecutionReservationConflictError,
    ExecutionReservationRecord,
    SQLiteExecutionReservationRepository,
)
from ..runtime.execution_runtime_contracts import (
    ExecutionCommand,
    ExecutionRuntimeError,
)
from ..runtime.run_registry import RunRegistry
from .agent_run_support import running_agent_run_response
from .lifecycle_contract import SafeApiError

__all__ = ["ResearchExecution", "research_execution_conflict"]


def research_execution_conflict() -> SafeApiError:
    """Report an occupied execution without exposing the other run."""
    return SafeApiError(
        status_code=409,
        code="execution_identity_conflict",
        message="Execution identity conflicts with this request.",
        stage="execution_admission",
        retryable=False,
    )


@dataclass(frozen=True, slots=True)
class ResearchExecution:
    """Prepared execution identity; only a fresh domain claim may start it."""

    repository: SQLiteExecutionReservationRepository
    identity: CanonicalReservationIdentity
    command: ExecutionCommand
    transport: str
    run_id: str

    def reserve(self, connection: sqlite3.Connection) -> None:
        """Join the Research write transaction after its replay check."""
        identity = self.identity
        record = self.repository.reserve_in_transaction(
            connection,
            owner=identity.owner,
            execution_id=identity.execution_id,
            command=identity.command,
            fingerprint_version=identity.fingerprint_version,
            fingerprint=identity.fingerprint,
        )
        if (
            record.run_id != self.run_id
            or record.status != ExecutionStatus.ADMITTED
        ):
            raise ExecutionReservationConflictError(identity.execution_id)

    def _original(self, run_id: str) -> ExecutionReservationRecord:
        """Resolve the durable owner even if a retry changed transport ID."""
        owner = self.identity.owner
        run = RunRegistry(self.repository.db_path).get_run(run_id, owner=owner)
        if run is None or not run.request_info.execution_id:
            raise ExecutionReservationConflictError(self.identity.execution_id)
        record = self.repository.get(
            owner=owner, execution_id=run.request_info.execution_id
        )
        if record.run_id != run_id or record.agent_slug != "research":
            raise ExecutionReservationConflictError(record.execution_id)
        return record

    async def dispatch(
        self,
        run_id: str,
        launch: Callable[[], Awaitable[None]],
        *,
        retry: bool,
    ) -> None:
        """Only a START winner or a reclaimed Research lease may launch."""
        record = self._original(run_id)
        if not retry:
            if record.status != ExecutionStatus.ADMITTED:
                return
            try:
                await self._start(record)
            except ExecutionRuntimeError as exc:
                if exc.code != "execution_result_requires_projection":
                    raise
                # A concurrent starter won claim_start after our read.
                if self._original(run_id).status == ExecutionStatus.ADMITTED:
                    raise
                return
            record = self._original(run_id)
        if record.status == ExecutionStatus.RUNNING:
            with bind_execution_worker(
                self.repository, record, self.transport
            ):
                await launch()

    async def _start(self, record: ExecutionReservationRecord) -> None:
        """Report the durable admission before its retryable handoff."""

        async def accepted() -> tuple[dict[str, Any], int]:
            return running_agent_run_response(
                run_id=record.run_id, agent="research"
            )

        await invoke_public_agent(
            db_path=self.repository.db_path,
            owner=record.owner,
            execution_id=record.execution_id,
            agent_slug="research",
            arguments=dict(self.command.arguments),
            transport=self.transport,
            call=accepted,
            fingerprint_version=record.fingerprint_version,
            fingerprint=record.fingerprint,
            run_id=record.run_id,
        )
