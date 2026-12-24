# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Immutable models, validation, and equivalence helpers for output groups."""

from __future__ import annotations

import hmac
from typing import Final, NamedTuple

from ...contracts.canonical_json import canonical_sha256
from ._qualification_models import (
    DISPOSITION_QUALIFIED,
    REPORT_PURPOSES,
    Checked,
)
from ._selection_models import (
    CHOICE_STATUS_LOCKED,
    Choice,
    compute_lock_digest,
)
from .records import (
    deterministic_id,
    require_non_empty_text,
    require_strict_non_neg_int,
)

__all__ = [
    "GROUP_CATEGORIES",
    "GROUP_CATEGORY_FORMAL",
    "GROUP_CATEGORY_SUPPLEMENTAL",
    "GROUP_SCHEMA_VERSION",
    "Group",
    "GroupDigestInput",
    "GroupError",
    "GroupMember",
    "GroupSummary",
    "GroupTransferState",
    "MemberProvenance",
    "MemberTransfer",
    "MissingMemberRef",
    "build_group_member",
    "compute_group_digest",
    "derive_group_id",
    "equivalence_key",
    "is_eligible_checked",
    "member_provenance_from_checked",
    "summarize_groups",
    "validate_locked_choice",
]

GROUP_SCHEMA_VERSION: Final[int] = 1
GROUP_CATEGORY_FORMAL: Final[str] = "formal"
GROUP_CATEGORY_SUPPLEMENTAL: Final[str] = "supplemental"
GROUP_CATEGORIES: Final[frozenset[str]] = frozenset(
    {GROUP_CATEGORY_FORMAL, GROUP_CATEGORY_SUPPLEMENTAL}
)


class GroupError(ValueError):
    """Fail-closed error raised when freezing or publishing output groups."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


class MemberProvenance(NamedTuple):
    """Source provenance retained for a member or collapsed duplicate."""

    owner_id: str
    parent_id: str
    child_id: str
    attempt_seq: int
    generation: int
    dispatch_key: str
    candidate_id: str
    relative_path: str
    content_version: str
    digest: str
    equivalency_basis: str | None


class GroupMember(NamedTuple):
    """One verified immutable artifact bound inside a frozen group."""

    candidate_id: str
    relative_path: str
    purpose: str
    deliverable_item: str | None
    content_version: str
    digest: str
    size_bytes: int
    finalized_at: int
    attempt_seq: int
    generation: int
    dispatch_key: str
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    equivalency_basis: str | None
    grounding_digests: tuple[str, ...]
    frozen_path: str | None
    staged_path: str | None
    frozen_digest: str | None
    staged_digest: str | None
    provenance: tuple[MemberProvenance, ...]


class GroupDigestInput(NamedTuple):
    """Immutable own-member specification hashed into ``group_digest``."""

    category: str
    group_revision: int
    manifest_digest: str
    source: int
    source_id: str
    generation: int
    dispatch_key: str
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    required_items: tuple[str, ...]
    optional_items: tuple[str, ...]
    covered_required: tuple[str, ...]
    covered_optional: tuple[str, ...]
    missing: frozenset[str]
    members: tuple[GroupMember, ...]


class Group(NamedTuple):
    """Immutable single-source formal or supplemental output group revision."""

    id: str
    category: str
    group_revision: int
    manifest_digest: str
    source: int
    source_id: str
    owner_id: str
    parent_id: str
    child_id: str
    execution_id: str
    generation: int
    dispatch_key: str
    sources: frozenset[int]
    collapsed_sources: frozenset[int]
    required_items: tuple[str, ...]
    optional_items: tuple[str, ...]
    covered_required: tuple[str, ...]
    covered_optional: tuple[str, ...]
    missing: frozenset[str]
    covered: int
    members: tuple[GroupMember, ...]
    member_digests: tuple[tuple[str, str, str], ...]
    ready: bool
    transfer_complete: bool
    visible: bool
    group_digest: str

    @property
    def still_visible(self) -> bool:
        """Return whether this immutable group revision remains visible."""
        return self.visible


class MemberTransfer(NamedTuple):
    """Observed transfer or staging receipt for one bound group member."""

    child_id: str
    group_id: str
    candidate_id: str
    content_version: str
    digest: str
    size_bytes: int
    ok: bool
    staged_path: str | None = None
    staged_digest: str | None = None
    error: str | None = None


class MissingMemberRef(NamedTuple):
    """Per-member recovery reference when atomic group transfer fails."""

    child_id: str
    group_id: str
    candidate_id: str
    relative_path: str
    content_version: str
    digest: str
    reason: str


class GroupTransferState(NamedTuple):
    """Outcome of atomic transfer verification or member recovery."""

    group: Group
    verified_members: tuple[MemberTransfer, ...]
    missing_members: tuple[MissingMemberRef, ...]
    visible_group: Group | None
    previous_group: Group | None
    half_visible: bool
    published: bool
    replayed_receipt: bool
    previous_still_visible: bool


class GroupSummary(NamedTuple):
    """Structured view over formal and supplemental groups for one child."""

    formal: Group | None
    supplemental: tuple[Group, ...]
    sources: frozenset[int]
    supplemental_sources: frozenset[int]
    collapsed_sources: frozenset[int]


def _check_text(value: object, label: str, code: str) -> str:
    try:
        return require_non_empty_text(value, label)
    except ValueError as exc:
        raise GroupError(code, str(exc)) from exc


def _check_non_neg_int(value: object, label: str, code: str) -> int:
    try:
        return require_strict_non_neg_int(value, label)
    except ValueError as exc:
        raise GroupError(code, str(exc)) from exc


def validate_locked_choice(choice: Choice) -> None:
    """Validate that ``choice`` is a reliably locked formal source choice."""
    if not isinstance(choice, Choice):
        raise GroupError("invalid_choice", "expected Choice")
    if (
        not choice.locked
        or choice.status != CHOICE_STATUS_LOCKED
        or choice.waiting
        or choice.needs_choice
        or choice.has_gap
    ):
        raise GroupError(
            "unreliable_choice",
            f"status={choice.status} locked={choice.locked}",
        )
    for val, label in (
        (choice.owner_id, "owner_id"),
        (choice.parent_id, "parent_id"),
        (choice.child_id, "child_id"),
        (choice.execution_id, "execution_id"),
        (choice.manifest_digest, "manifest_digest"),
    ):
        _check_text(val, label, "invalid_choice_identity")
    _check_text(choice.source, "source", "unreliable_choice")
    _check_non_neg_int(
        choice.selected_attempt_seq,
        "selected_attempt_seq",
        "unreliable_choice",
    )
    _check_non_neg_int(
        choice.selected_generation, "selected_generation", "unreliable_choice"
    )
    _check_non_neg_int(choice.deadline, "deadline", "invalid_choice_timing")
    if not isinstance(choice.lock_digest, str) or not choice.lock_digest:
        raise GroupError("missing_lock_digest", "locked choice lacks digest")
    if not hmac.compare_digest(
        compute_lock_digest(choice), choice.lock_digest
    ):
        raise GroupError("lock_digest_mismatch", "choice lock digest tampered")


def _strict_non_neg_int(value: object) -> bool:
    return (
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
    )


def _has_valid_file_meta(file: Checked, deadline: int) -> bool:
    texts = (
        file.digest,
        file.content_version,
        file.candidate_id,
        file.relative_path,
        file.purpose,
    )
    ints_ok = _strict_non_neg_int(file.size_bytes) and _strict_non_neg_int(
        file.finalized_at
    )
    digests_ok = (
        file.frozen_digest is None or file.frozen_digest == file.digest
    ) and (file.staged_digest is None or file.staged_digest == file.digest)
    is_report = (
        file.purpose in REPORT_PURPOSES or file.deliverable_item == "report"
    )
    ground_ok = not is_report or (
        bool(file.grounding_digests)
        and all(
            isinstance(ref, str) and bool(ref)
            for ref in file.grounding_digests
        )
    )
    return (
        all(isinstance(val, str) and bool(val) for val in texts)
        and ints_ok
        and file.finalized_at is not None
        and file.finalized_at <= deadline
        and digests_ok
        and ground_ok
    )


def is_eligible_checked(file: Checked, choice: Choice) -> bool:
    """Return True only when ``file`` qualifies for ``choice``'s scope."""
    if not isinstance(file, Checked):
        return False
    scope_ok = (
        file.owner_id,
        file.parent_id,
        file.child_id,
        file.execution_id,
    ) == (
        choice.owner_id,
        choice.parent_id,
        choice.child_id,
        choice.execution_id,
    )
    flags_ok = all(
        (
            file.allowed,
            file.disposition == DISPOSITION_QUALIFIED,
            not file.is_draft_or_excluded,
            file.contamination_free,
            file.writers_drained,
            file.writebacks_flushed,
            file.eligible_before_deadline,
            file.eligible_before_cutoff,
        )
    )
    return (
        scope_ok and flags_ok and _has_valid_file_meta(file, choice.deadline)
    )


def equivalence_key(
    purpose: str | None,
    digest: str | None,
    basis: str | None,
) -> tuple[str, str, str] | None:
    """Return an equivalence key only when purpose, digest, and basis exist."""
    parts = (purpose, digest, basis)
    if all(isinstance(part, str) and bool(part) for part in parts):
        return (str(purpose), str(digest), str(basis))
    return None


def member_provenance_from_checked(file: Checked) -> MemberProvenance:
    """Build an immutable provenance record from one qualified ``Checked``."""
    return MemberProvenance(
        owner_id=file.owner_id,
        parent_id=file.parent_id,
        child_id=file.child_id,
        attempt_seq=file.attempt_seq,
        generation=file.generation,
        dispatch_key=file.dispatch_key,
        candidate_id=file.candidate_id,
        relative_path=file.relative_path,
        content_version=file.content_version or "",
        digest=file.digest,
        equivalency_basis=file.equivalency_basis,
    )


def build_group_member(file: Checked) -> GroupMember:
    """Convert one eligible ``Checked`` record into a ``GroupMember``."""
    prov = member_provenance_from_checked(file)
    return GroupMember(
        candidate_id=file.candidate_id,
        owner_id=file.owner_id,
        parent_id=file.parent_id,
        child_id=file.child_id,
        execution_id=file.execution_id,
        attempt_seq=file.attempt_seq,
        generation=file.generation,
        dispatch_key=file.dispatch_key,
        relative_path=file.relative_path,
        purpose=file.purpose or "",
        deliverable_item=file.deliverable_item,
        content_version=file.content_version or "",
        digest=file.digest,
        size_bytes=file.size_bytes if file.size_bytes is not None else 0,
        finalized_at=file.finalized_at if file.finalized_at is not None else 0,
        equivalency_basis=file.equivalency_basis,
        grounding_digests=tuple(sorted(set(file.grounding_digests))),
        frozen_path=file.frozen_path,
        staged_path=file.staged_path,
        frozen_digest=file.frozen_digest,
        staged_digest=file.staged_digest,
        provenance=(prov,),
    )


def _members_digest_payload(
    members: tuple[GroupMember, ...],
) -> list[dict[str, object]]:
    """Serialize own bound member fields without external duplicate notes."""
    return [
        {
            "candidate_id": member.candidate_id,
            "content_version": member.content_version,
            "deliverable_item": member.deliverable_item,
            "digest": member.digest,
            "equivalency_basis": member.equivalency_basis,
            "purpose": member.purpose,
            "relative_path": member.relative_path,
            "size_bytes": member.size_bytes,
        }
        for member in members
    ]


def compute_group_digest(spec: GroupDigestInput) -> str:
    """Compute canonical SHA-256 locking all own immutable group fields.

    External collapsed duplicate provenance is kept on ``GroupMember`` and
    ``Group.collapsed_sources`` without altering the formal group's digest.
    """
    member_digests = sorted(
        (m.relative_path, m.content_version, m.digest) for m in spec.members
    )
    return canonical_sha256(
        {
            "category": spec.category,
            "child_id": spec.child_id,
            "covered_optional": list(spec.covered_optional),
            "covered_required": list(spec.covered_required),
            "dispatch_key": spec.dispatch_key,
            "execution_id": spec.execution_id,
            "generation": spec.generation,
            "group_revision": spec.group_revision,
            "manifest_digest": spec.manifest_digest,
            "member_digests": [list(item) for item in member_digests],
            "members": _members_digest_payload(spec.members),
            "missing": sorted(spec.missing),
            "optional_items": list(spec.optional_items),
            "owner_id": spec.owner_id,
            "parent_id": spec.parent_id,
            "required_items": list(spec.required_items),
            "source": spec.source,
            "source_id": spec.source_id,
        }
    )


def derive_group_id(
    spec: GroupDigestInput,
    member_digests: tuple[tuple[str, str, str], ...],
) -> str:
    """Derive a deterministic immutable identifier for one group revision."""
    prefix = "grp-f" if spec.category == GROUP_CATEGORY_FORMAL else "grp-s"
    return deterministic_id(
        prefix,
        {
            "category": spec.category,
            "child_id": spec.child_id,
            "group_revision": spec.group_revision,
            "member_digests": [list(item) for item in member_digests],
            "owner_id": spec.owner_id,
            "parent_id": spec.parent_id,
            "source": spec.source,
        },
    )


def summarize_groups(groups: tuple[Group, ...]) -> GroupSummary:
    """Summarize formal, supplemental, and collapsed sources in ``groups``."""
    formal: Group | None = None
    supplemental: list[Group] = []
    all_sources: set[int] = set()
    supp_sources: set[int] = set()
    collapsed: set[int] = set()
    for group in groups:
        all_sources.update(group.sources)
        collapsed.update(group.collapsed_sources)
        if group.category == GROUP_CATEGORY_FORMAL:
            formal = group
        else:
            supplemental.append(group)
            supp_sources.update(group.sources)
    ordered_supp = tuple(
        sorted(
            supplemental,
            key=lambda grp: (grp.source, grp.generation, grp.dispatch_key),
        )
    )
    return GroupSummary(
        formal=formal,
        supplemental=ordered_supp,
        sources=frozenset(all_sources),
        supplemental_sources=frozenset(supp_sources),
        collapsed_sources=frozenset(collapsed),
    )
