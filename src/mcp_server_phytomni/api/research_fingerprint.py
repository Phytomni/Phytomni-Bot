# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
"""Request-value adapter for Research idempotency and replay identities.

Client content fingerprints remain scoped to legacy idempotency validation;
isolated GenomeAgent execution additionally binds explicit owner scope and
business identity through :class:`RequestReplayIdentity` so identical content
never merges independent logical requests into shared in-flight work.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal

from ..agents.research.input_contracts import ResearchInteropMode
from ..runtime.locale import SupportedLocale

if TYPE_CHECKING:
    from .research_input import (
        ResearchAdmissionRequest,
        ResearchHttpAdmissionInput,
    )

__all__ = [
    "RequestReplayIdentity",
    "ResearchClientFingerprintInput",
    "compute_request_replay_digest",
    "compute_research_client_fingerprint",
    "research_client_fingerprint_for_http_input",
    "shares_request_replay_identity",
]

_FINGERPRINT_VERSION = "research-client-fingerprint/v1"
_REPLAY_IDENTITY_VERSION = "research-request-replay/v1"


@dataclass(frozen=True, slots=True)
class _ResearchFingerprintQuery:
    """Query and managed-asset fields in the client fingerprint."""

    original_query_digest: str
    original_query_length: int
    managed_asset_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ResearchFingerprintOptions(_ResearchFingerprintQuery):
    """Locale, interop, and conversation fields in the fingerprint."""

    locale: SupportedLocale
    interop_mode: ResearchInteropMode
    interop_targets: tuple[str, ...]
    conversation_identity_digest: str | None


@dataclass(frozen=True, slots=True)
class ResearchClientFingerprintInput(_ResearchFingerprintOptions):
    """The versioned caller-owned semantics bound to one idempotency key."""

    protocol_version: Literal[1] = 1
    delegated_owner: str | None = None

    @classmethod
    def from_request(
        cls,
        request: ResearchHttpAdmissionInput | ResearchAdmissionRequest,
        conversation_digest: str | None,
    ) -> ResearchClientFingerprintInput:
        """Bind the same file authority at admission and on every replay."""
        return cls(
            original_query_digest=hashlib.sha256(
                request.original_query.encode("utf-8")
            ).hexdigest(),
            original_query_length=len(request.original_query),
            managed_asset_ids=request.managed_asset_ids,
            locale=request.locale or "en-US",
            interop_mode=request.interop_mode,
            interop_targets=request.interop_targets,
            conversation_identity_digest=conversation_digest,
            delegated_owner=request.delegated_owner,
        )


def compute_research_client_fingerprint(
    value: ResearchClientFingerprintInput,
) -> str:
    """Hash precisely the versioned caller-owned semantic inputs."""
    fields = asdict(value)
    if value.delegated_owner is None:
        del fields["delegated_owner"]
    fields["version"] = _FINGERPRINT_VERSION
    encoded = json.dumps(
        fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def research_client_fingerprint_for_http_input(
    request: ResearchHttpAdmissionInput,
    conversation_identity_digest: str | None,
) -> str:
    """Hash one validated HTTP input through the typed contract."""
    return compute_research_client_fingerprint(
        ResearchClientFingerprintInput.from_request(
            request, conversation_identity_digest
        )
    )


@dataclass(frozen=True, slots=True)
class _ReplayScope:
    """Owner scope and content fingerprint fields for replay identity."""

    owner_id: str
    request_key: str
    content_fingerprint: str
    force_recompute: bool = False
    intent_rule_version: str = ""


@dataclass(frozen=True, slots=True)
class RequestReplayIdentity(_ReplayScope):
    """Owner-scoped replay identity distinct from content fingerprinting."""

    submission_id: str = ""
    attempt_index: int = 0
    execution_id: str = ""
    run_id: str = ""


def compute_request_replay_digest(identity: RequestReplayIdentity) -> str:
    """Hash owner-scoped replay identity without conflating content."""
    fields = asdict(identity)
    fields["version"] = _REPLAY_IDENTITY_VERSION
    encoded = json.dumps(
        fields, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def shares_request_replay_identity(
    left: RequestReplayIdentity, right: RequestReplayIdentity
) -> bool:
    """Return True only when owner, request key, and full identity match."""
    return (
        left.owner_id == right.owner_id
        and left.request_key == right.request_key
        and compute_request_replay_digest(left)
        == compute_request_replay_digest(right)
    )
