# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Execution, verdict, and accounting types for C3 claim checking."""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

from ....contracts.claim_evidence import (
    EvidenceRelation,
    SourceChannel,
    SourceScope,
    VerificationOrigin,
    VersionSource,
)

CheckTaskKind = Literal["original_citation", "screened_passage"]
CheckTaskState = Literal[
    "completed",
    "inaccessible",
    "timed_out",
    "transient_failure",
    "invalid_response",
    "cancelled",
    "unexecuted",
]
CheckBatchState = Literal["completed", "incomplete", "cancelled", "unexecuted"]
VerifierRelation = Literal["supports", "contradicts", "related_only", "none"]


class MaterialInaccessibleError(PermissionError):
    """Confirmed access denial or unavailable material version (D32)."""

    def __init__(self, reason: str, message: str | None = None) -> None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a non-blank string")
        cleaned = reason.strip()
        super().__init__(message or cleaned)
        self.reason: str = cleaned


@dataclass(frozen=True, slots=True)
class CheckExecutionOptions:
    """Concurrency, batching, timeout, retry, and redaction controls."""

    batch_size: int = 16
    passages_per_task: int = 8
    max_concurrency: int = 4
    timeout_seconds: float = 30.0
    max_retries: int = 1
    cancel_event: asyncio.Event | None = None
    redact_restricted_snippets: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("batch_size", self.batch_size),
            ("passages_per_task", self.passages_per_task),
            ("max_concurrency", self.max_concurrency),
        ):
            if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                raise ValueError(f"{name} must be an integer >= 1")
        if (
            not isinstance(self.max_retries, int)
            or isinstance(self.max_retries, bool)
            or self.max_retries < 0
        ):
            raise ValueError("max_retries must be an integer >= 0")
        if (
            not isinstance(self.timeout_seconds, (int, float))
            or isinstance(self.timeout_seconds, bool)
            or not math.isfinite(self.timeout_seconds)
            or self.timeout_seconds <= 0
        ):
            raise ValueError("timeout_seconds must be positive and finite")
        if not isinstance(self.redact_restricted_snippets, bool):
            raise TypeError("redact_restricted_snippets must be a bool")


@dataclass(frozen=True, slots=True)
class PassageMetadata:
    """Version, channel, and redaction metadata for one authorized passage."""

    version_source: VersionSource | None
    version_byte_length: int | None
    channel: SourceChannel
    handle_id: str
    doc_title: str | None = None
    restricted: bool = False


@dataclass(frozen=True, slots=True)
class PassageContext:
    """Authorized passage with full text and adjacent segment context."""

    doc_id: str
    version: str | None
    locator: str
    text: str
    metadata: PassageMetadata
    previous_text: str | None = None
    next_text: str | None = None

    @property
    def version_source(self) -> VersionSource | None:
        """Return version source for this passage."""
        return self.metadata.version_source

    @property
    def version_byte_length(self) -> int | None:
        """Return full-version byte length when content_hash is used."""
        return self.metadata.version_byte_length

    @property
    def channel(self) -> SourceChannel:
        """Return source channel of the authorized handle."""
        return self.metadata.channel

    @property
    def handle_id(self) -> str:
        """Return controlled handle identifier."""
        return self.metadata.handle_id

    @property
    def doc_title(self) -> str | None:
        """Return optional document title when known."""
        return self.metadata.doc_title

    @property
    def restricted(self) -> bool:
        """Return whether the underlying channel handle is restricted."""
        return self.metadata.restricted


@dataclass(frozen=True, slots=True)
class VerificationTaskMeta:
    """Claim and target identity metadata attached to one verifier task."""

    qualifiers: tuple[str, ...]
    occurrence_id: str | None
    occurrence_quote: str | None
    occurrence_context: str | None
    citation_ref: str | None
    doc_id: str
    version: str | None


@dataclass(frozen=True, slots=True)
class VerificationTaskInput:
    """One claim-to-passage or original-citation verification task."""

    task_id: str
    claim_id: str
    claim_text: str
    task_kind: CheckTaskKind
    source_scope: SourceScope
    passages: tuple[PassageContext, ...]
    meta: VerificationTaskMeta

    @property
    def qualifiers(self) -> tuple[str, ...]:
        """Return claim qualifiers preserved from inventory."""
        return self.meta.qualifiers

    @property
    def occurrence_id(self) -> str | None:
        """Return associated occurrence identifier, if scoped to one."""
        return self.meta.occurrence_id

    @property
    def occurrence_quote(self) -> str | None:
        """Return raw answer occurrence quote, if scoped to one."""
        return self.meta.occurrence_quote

    @property
    def occurrence_context(self) -> str | None:
        """Return raw answer occurrence context, if scoped to one."""
        return self.meta.occurrence_context

    @property
    def citation_ref(self) -> str | None:
        """Return original citation reference token, if applicable."""
        return self.meta.citation_ref

    @property
    def doc_id(self) -> str:
        """Return target document identifier."""
        return self.meta.doc_id

    @property
    def version(self) -> str | None:
        """Return target document version, if known."""
        return self.meta.version


@dataclass(frozen=True, slots=True)
class VerdictMeta:
    """Optional origin, comparability, title, and reason for one verdict."""

    verification_origin: VerificationOrigin = "auto_suggested"
    comparable: bool = True
    doc_title: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationVerdict:
    """Verifier proposal validated server-side before acceptance."""

    task_id: str
    doc_id: str
    version: str | None
    locator: str
    relation: VerifierRelation
    snippet: str | None = None
    meta: VerdictMeta = field(default_factory=VerdictMeta)

    @property
    def verification_origin(self) -> VerificationOrigin:
        """Return proposed verification origin."""
        return self.meta.verification_origin

    @property
    def comparable(self) -> bool:
        """Return whether conditions are comparable for D05 conflict."""
        return self.meta.comparable

    @property
    def doc_title(self) -> str | None:
        """Return optional proposed document title."""
        return self.meta.doc_title

    @property
    def reason(self) -> str | None:
        """Return optional controlled explanation code."""
        return self.meta.reason


@dataclass(frozen=True, slots=True)
class CheckResponseCounts:
    """Outcome and anomaly counters shared across batches and run totals."""

    cancelled: int = 0
    unexecuted: int = 0
    late: int = 0
    missing: int = 0
    duplicate: int = 0
    invalid: int = 0


class CheckTaskDetail(NamedTuple):
    """Target identity, outcome details, and anomaly counts for one task."""

    target: tuple[str, str | None, str | None]
    occurrence_id: str | None
    source_scope: SourceScope
    citation_ref: str | None = None
    relation: EvidenceRelation | None = None
    reason: str | None = None
    response_counts: tuple[int, int, int] = (0, 0, 0)
    handle_id: str | None = None


@dataclass(frozen=True, slots=True)
class CheckTaskRecord:
    """Auditable per-task execution record with retry and anomaly counts."""

    task_id: str
    batch_id: str
    claim_id: str
    task_kind: CheckTaskKind
    state: CheckTaskState
    attempts: int
    detail: CheckTaskDetail

    @property
    def doc_id(self) -> str:
        """Return target document identifier."""
        return self.detail.target[0]

    @property
    def version(self) -> str | None:
        """Return target document version, if known."""
        return self.detail.target[1]

    @property
    def locator(self) -> str | None:
        """Return target passage locator, if single-passage."""
        return self.detail.target[2]

    @property
    def relation(self) -> EvidenceRelation | None:
        """Return accepted relation when completed, else ``None``."""
        return self.detail.relation

    @property
    def reason(self) -> str | None:
        """Return controlled failure or denial reason, if any."""
        return self.detail.reason

    @property
    def duplicate_count(self) -> int:
        """Return duplicate verdict count observed for this task."""
        return self.detail.response_counts[0]

    @property
    def late_response_count(self) -> int:
        """Return late verdict count observed for this task."""
        return self.detail.response_counts[1]

    @property
    def missing_response_count(self) -> int:
        """Return missing verdict count observed for this task."""
        return self.detail.response_counts[2]


@dataclass(frozen=True, slots=True)
class CheckBatchRecord:
    """Completion and response-anomaly summary for one execution batch."""

    batch_id: str
    status: CheckBatchState
    task_count: int
    completed_count: int
    inaccessible_count: int
    failed_count: int
    response_counts: CheckResponseCounts = field(
        default_factory=CheckResponseCounts
    )

    @property
    def cancelled_count(self) -> int:
        """Return cancelled task count in this batch."""
        return self.response_counts.cancelled

    @property
    def unexecuted_count(self) -> int:
        """Return unexecuted task count in this batch."""
        return self.response_counts.unexecuted

    @property
    def late_response_count(self) -> int:
        """Return late verdict count attributed to this batch."""
        return self.response_counts.late

    @property
    def missing_response_count(self) -> int:
        """Return missing verdict count attributed to this batch."""
        return self.response_counts.missing

    @property
    def duplicate_response_count(self) -> int:
        """Return duplicate verdict count attributed to this batch."""
        return self.response_counts.duplicate


@dataclass(frozen=True, slots=True)
class CheckAccounting:
    """Run-wide D07 execution ordering, batch summaries, and task ledger."""

    totals: tuple[int, int, int, int] = (0, 0, 0, 0)
    response_counts: CheckResponseCounts = field(
        default_factory=CheckResponseCounts
    )
    priority_order: tuple[str, ...] = ()
    screened_segment_count: int = 0
    batches: tuple[CheckBatchRecord, ...] = ()
    task_records: tuple[CheckTaskRecord, ...] = ()
    anomalies: tuple[str, ...] = ()

    @property
    def total_tasks(self) -> int:
        """Return total scheduled check tasks."""
        return self.totals[0]

    @property
    def completed_tasks(self) -> int:
        """Return tasks completed cleanly."""
        return self.totals[1]

    @property
    def inaccessible_tasks(self) -> int:
        """Return confirmed inaccessible citation tasks (D32)."""
        return self.totals[2]

    @property
    def failed_tasks(self) -> int:
        """Return failed, timed-out, or invalid-response tasks."""
        return self.totals[3]

    @property
    def cancelled_tasks(self) -> int:
        """Return tasks cancelled before completion."""
        return self.response_counts.cancelled

    @property
    def unexecuted_tasks(self) -> int:
        """Return tasks never started due to cancellation."""
        return self.response_counts.unexecuted

    @property
    def late_responses(self) -> int:
        """Return late verdicts observed outside active batches."""
        return self.response_counts.late

    @property
    def missing_responses(self) -> int:
        """Return missing expected task or passage verdicts."""
        return self.response_counts.missing

    @property
    def duplicate_responses(self) -> int:
        """Return duplicate verdicts observed across batches."""
        return self.response_counts.duplicate

    @property
    def invalid_responses(self) -> int:
        """Return rejected invalid or incomplete verdicts."""
        return self.response_counts.invalid
