# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Freeze single-source formal and supplemental groups with atomic visibility.

Implements D04, D15, D16, R6, A11, and A15: formal output comes exclusively
from ``choice``'s locked source; independently qualified outputs from other
sources are grouped separately as supplemental; display collapsing requires
matching purpose, digest, AND equivalency basis while retaining provenance;
partial-source delivery is allowed, whereas bound-member transfer failures
keep the entire group hidden and preserve any prior visible revision.
"""

from __future__ import annotations

from typing import NamedTuple

from ._groups_models import (
    GROUP_CATEGORIES,
    GROUP_CATEGORY_FORMAL,
    GROUP_CATEGORY_SUPPLEMENTAL,
    GROUP_SCHEMA_VERSION,
    Group,
    GroupDigestInput,
    GroupError,
    GroupMember,
    GroupSummary,
    GroupTransferState,
    MemberProvenance,
    MemberTransfer,
    MissingMemberRef,
    build_group_member,
    compute_group_digest,
    derive_group_id,
    equivalence_key,
    is_eligible_checked,
    member_provenance_from_checked,
    summarize_groups,
    validate_locked_choice,
)
from ._qualification_models import Checked
from ._selection_models import Choice

__all__ = [
    "freeze",
    "publish_group_atomically",
    "recover_group_members",
    "summarize_groups",
    "Group",
    "GROUP_CATEGORIES",
    "GroupError",
    "GROUP_CATEGORY_FORMAL",
    "GroupSummary",
    "GROUP_CATEGORY_SUPPLEMENTAL",
    "GroupMember",
    "GROUP_SCHEMA_VERSION",
    "MemberTransfer",
    "MemberProvenance",
    "MissingMemberRef",
    "GroupTransferState",
]


class _GroupTarget(NamedTuple):
    owner_id: str
    parent_id: str
    child_id: str
    category: str
    source: int | None = None
    generation: int | None = None


class _GroupBuildSpec(NamedTuple):
    category: str
    source: int
    source_id: str
    generation: int
    dispatch_key: str
    members: tuple[GroupMember, ...]
    collapsed_sources: frozenset[int]
    prev: Group | None


class _SuppAccum(NamedTuple):
    buckets: dict[tuple[int, int, str], tuple[list[GroupMember], set[int]]]
    supp_eq: dict[tuple[str, str, str], tuple[tuple[int, int, str], int]]
    formal_members: list[GroupMember]
    formal_eq: dict[tuple[str, str, str], int]
    formal_collapsed: set[int]


def _member_sort_key(file: Checked) -> tuple[int, int, str, str, str, str]:
    return (
        file.attempt_seq,
        file.generation,
        file.relative_path,
        file.content_version or "",
        file.digest,
        file.candidate_id,
    )


def _member_identity(member: GroupMember) -> tuple[str, str, str]:
    return (member.relative_path, member.content_version, member.digest)


def _merge_provenance(
    member: GroupMember, extra: MemberProvenance
) -> GroupMember:
    if extra in member.provenance:
        return member
    return member._replace(
        provenance=tuple(sorted((*member.provenance, extra)))
    )


def _collect_formal_members(
    files: list[Checked],
) -> tuple[list[GroupMember], dict[tuple[str, str, str], int]]:
    members: list[GroupMember] = []
    seen_ident: dict[tuple[str, str, str], int] = {}
    eq_index: dict[tuple[str, str, str], int] = {}
    for file in sorted(files, key=_member_sort_key):
        ident = (file.relative_path, file.content_version or "", file.digest)
        prov = member_provenance_from_checked(file)
        if ident in seen_ident:
            idx = seen_ident[ident]
            members[idx] = _merge_provenance(members[idx], prov)
            continue
        member = build_group_member(file)
        idx = len(members)
        members.append(member)
        seen_ident[ident] = idx
        eq = equivalence_key(
            member.purpose, member.digest, member.equivalency_basis
        )
        if eq is not None and eq not in eq_index:
            eq_index[eq] = idx
    return members, eq_index


def _find_previous_group(
    previous: tuple[Group, ...], target: _GroupTarget
) -> Group | None:
    for group in previous:
        key_match = (
            group.owner_id,
            group.parent_id,
            group.child_id,
            group.category,
        ) == (
            target.owner_id,
            target.parent_id,
            target.child_id,
            target.category,
        )
        if key_match and (
            target.source is None or group.source == target.source
        ):
            return group
    return None


def _resolve_revision_and_id(
    prev: Group | None,
    target: _GroupTarget,
    digest_input: GroupDigestInput,
    member_digests: tuple[tuple[str, str, str], ...],
) -> tuple[int, str]:
    if prev is None:
        return 1, derive_group_id(digest_input, member_digests)
    if prev.source != target.source or prev.generation != target.generation:
        raise GroupError(
            "formal_source_changed",
            f"cannot switch {target.child_id} from {prev.source} "
            f"to {target.source}",
        )
    prev_set = set(prev.member_digests)
    new_set = set(member_digests)
    if not prev_set.issubset(new_set):
        raise GroupError(
            "group_shrink_forbidden",
            f"previously bound members missing for {target.child_id} "
            f"src {target.source}",
        )
    if prev_set == new_set:
        return prev.group_revision, prev.id
    next_rev = prev.group_revision + 1
    new_id = derive_group_id(
        digest_input._replace(group_revision=next_rev), member_digests
    )
    return (
        next_rev,
        f"{new_id}-r{next_rev}" if new_id == prev.id else new_id,
    )


def _compute_coverage(
    category: str,
    members: tuple[GroupMember, ...],
    choice: Choice,
) -> tuple[tuple[str, ...], tuple[str, ...], frozenset[str], int]:
    if category != GROUP_CATEGORY_FORMAL:
        return (), (), frozenset(), len(members)
    req_set = set(choice.required_items)
    opt_set = set(choice.optional_items)
    cov_req = tuple(
        sorted(
            {
                m.deliverable_item
                for m in members
                if m.deliverable_item in req_set
            }
        )
    )
    cov_opt = tuple(
        sorted(
            {
                m.deliverable_item
                for m in members
                if m.deliverable_item in opt_set
            }
        )
    )
    return cov_req, cov_opt, frozenset(req_set - set(cov_req)), len(cov_req)


def _build_group(choice: Choice, spec: _GroupBuildSpec) -> Group:
    ordered_members = tuple(
        sorted(
            spec.members,
            key=lambda m: (
                m.relative_path,
                m.content_version,
                m.digest,
                m.candidate_id,
            ),
        )
    )
    member_digests = tuple(_member_identity(m) for m in ordered_members)
    cov_req, cov_opt, missing, covered = _compute_coverage(
        spec.category, ordered_members, choice
    )
    digest_base = GroupDigestInput(
        owner_id=choice.owner_id,
        parent_id=choice.parent_id,
        child_id=choice.child_id,
        execution_id=choice.execution_id,
        manifest_digest=choice.manifest_digest,
        source=spec.source,
        source_id=spec.source_id,
        generation=spec.generation,
        dispatch_key=spec.dispatch_key,
        category=spec.category,
        group_revision=1,
        required_items=choice.required_items,
        optional_items=choice.optional_items,
        covered_required=cov_req,
        covered_optional=cov_opt,
        missing=missing,
        members=ordered_members,
    )
    target = _GroupTarget(
        choice.owner_id,
        choice.parent_id,
        choice.child_id,
        spec.category,
        spec.source,
        spec.generation,
    )
    rev, group_id = _resolve_revision_and_id(
        spec.prev, target, digest_base, member_digests
    )
    digest_input = digest_base._replace(group_revision=rev)
    sources = frozenset({spec.source} | set(spec.collapsed_sources))
    return Group(
        id=group_id,
        owner_id=choice.owner_id,
        parent_id=choice.parent_id,
        child_id=choice.child_id,
        execution_id=choice.execution_id,
        manifest_digest=choice.manifest_digest,
        source=spec.source,
        source_id=spec.source_id,
        generation=spec.generation,
        dispatch_key=spec.dispatch_key,
        category=spec.category,
        group_revision=rev,
        sources=sources,
        collapsed_sources=spec.collapsed_sources,
        required_items=choice.required_items,
        optional_items=choice.optional_items,
        covered_required=cov_req,
        covered_optional=cov_opt,
        missing=missing,
        covered=covered,
        members=ordered_members,
        member_digests=member_digests,
        ready=bool(ordered_members),
        transfer_complete=bool(ordered_members),
        visible=False,
        group_digest=compute_group_digest(digest_input),
    )


def _attach_supp_file(acc: _SuppAccum, file: Checked) -> None:
    eq = equivalence_key(file.purpose, file.digest, file.equivalency_basis)
    prov = member_provenance_from_checked(file)
    if eq is not None and eq in acc.formal_eq:
        idx = acc.formal_eq[eq]
        acc.formal_members[idx] = _merge_provenance(
            acc.formal_members[idx], prov
        )
        acc.formal_collapsed.add(file.attempt_seq)
        return
    if eq is not None and eq in acc.supp_eq:
        anchor_key, anchor_idx = acc.supp_eq[eq]
        anchor_members, anchor_collapsed = acc.buckets[anchor_key]
        anchor_members[anchor_idx] = _merge_provenance(
            anchor_members[anchor_idx], prov
        )
        anchor_collapsed.add(file.attempt_seq)
        return
    bucket_key = (file.attempt_seq, file.generation, file.dispatch_key)
    b_members, _collapsed = acc.buckets.setdefault(bucket_key, ([], set()))
    ident = (file.relative_path, file.content_version or "", file.digest)
    existing_idx = next(
        (i for i, m in enumerate(b_members) if _member_identity(m) == ident),
        None,
    )
    if existing_idx is not None:
        b_members[existing_idx] = _merge_provenance(
            b_members[existing_idx], prov
        )
        return
    new_idx = len(b_members)
    b_members.append(build_group_member(file))
    if eq is not None:
        acc.supp_eq[eq] = (bucket_key, new_idx)


def _build_supplemental_groups(
    choice: Choice,
    buckets: dict[tuple[int, int, str], tuple[list[GroupMember], set[int]]],
    previous: tuple[Group, ...],
) -> tuple[Group, ...]:
    supp_groups: list[Group] = []
    for bucket_key in sorted(buckets):
        attempt_seq, generation, dispatch_key = bucket_key
        b_members, b_collapsed = buckets[bucket_key]
        target = _GroupTarget(
            choice.owner_id,
            choice.parent_id,
            choice.child_id,
            GROUP_CATEGORY_SUPPLEMENTAL,
            attempt_seq,
        )
        supp_groups.append(
            _build_group(
                choice,
                _GroupBuildSpec(
                    category=GROUP_CATEGORY_SUPPLEMENTAL,
                    source=attempt_seq,
                    source_id=f"attempt-{attempt_seq}",
                    generation=generation,
                    dispatch_key=dispatch_key,
                    members=tuple(b_members),
                    collapsed_sources=frozenset(b_collapsed),
                    prev=_find_previous_group(previous, target),
                ),
            )
        )
    return tuple(supp_groups)


def _is_formal_source_file(file: Checked, choice: Choice) -> bool:
    if (
        file.attempt_seq != choice.selected_attempt_seq
        or file.generation != choice.selected_generation
    ):
        return False
    return (
        choice.selected_dispatch_key is None
        or file.dispatch_key == choice.selected_dispatch_key
    )


def freeze(
    choice: Choice,
    files: tuple[Checked, ...],
    *,
    previous: tuple[Group, ...] = (),
) -> tuple[Group, ...]:
    """Freeze one single-source formal group plus per-source supplementals.

    Args:
        choice: Locked formal source selection from ``selection.select``.
        files: Candidate qualification outcomes evaluated for the child.
        previous: Optional previously frozen groups used to reject shrinking
            and to bump ``group_revision`` on same-source late verification.

    Returns:
        Tuple containing the formal group followed by supplemental groups in
        deterministic source order.

    Raises:
        GroupError: If ``choice`` is unreliable, no formal files qualify,
            formal source switches, or a previously bound group would shrink.
    """
    validate_locked_choice(choice)
    eligible = [file for file in files if is_eligible_checked(file, choice)]
    formal_files = [f for f in eligible if _is_formal_source_file(f, choice)]
    if not formal_files:
        raise GroupError(
            "no_eligible_formal_files",
            f"{choice.child_id}: source {choice.selected_attempt_seq}",
        )
    formal_members, formal_eq = _collect_formal_members(formal_files)
    acc = _SuppAccum(
        buckets={},
        supp_eq={},
        formal_members=formal_members,
        formal_eq=formal_eq,
        formal_collapsed=set(),
    )
    for file in sorted(
        (f for f in eligible if not _is_formal_source_file(f, choice)),
        key=_member_sort_key,
    ):
        _attach_supp_file(acc, file)
    assert choice.selected_attempt_seq is not None
    assert choice.selected_generation is not None
    assert choice.source is not None
    formal_target = _GroupTarget(
        choice.owner_id,
        choice.parent_id,
        choice.child_id,
        GROUP_CATEGORY_FORMAL,
    )
    formal_group = _build_group(
        choice,
        _GroupBuildSpec(
            category=GROUP_CATEGORY_FORMAL,
            source=choice.selected_attempt_seq,
            source_id=choice.source,
            generation=choice.selected_generation,
            dispatch_key=(
                choice.selected_dispatch_key or formal_members[0].dispatch_key
            ),
            members=tuple(acc.formal_members),
            collapsed_sources=frozenset(acc.formal_collapsed),
            prev=_find_previous_group(previous, formal_target),
        ),
    )
    return (
        formal_group,
        *_build_supplemental_groups(choice, acc.buckets, previous),
    )


def _validate_previous_group(group: Group, previous: Group | None) -> None:
    if previous is None:
        return
    if (
        previous.owner_id,
        previous.parent_id,
        previous.child_id,
        previous.category,
    ) != (group.owner_id, group.parent_id, group.child_id, group.category):
        raise GroupError(
            "previous_group_mismatch",
            f"{previous.id} incompatible with {group.id}",
        )


def _verify_transfer_receipt(
    member: GroupMember,
    group_id: str,
    receipt: MemberTransfer | None,
) -> tuple[bool, str]:
    if receipt is None:
        return False, "missing_transfer_receipt"
    checks = (
        (
            receipt.child_id == member.child_id
            and receipt.group_id == group_id
            and receipt.candidate_id == member.candidate_id,
            "receipt_binding_mismatch",
        ),
        (
            receipt.content_version == member.content_version,
            "version_mismatch",
        ),
        (receipt.digest == member.digest, "digest_mismatch"),
        (receipt.size_bytes == member.size_bytes, "size_mismatch"),
        (receipt.ok, receipt.error or "transfer_failed"),
        (bool(receipt.staged_path), "missing_staged_path"),
        (receipt.staged_digest == member.digest, "staged_digest_mismatch"),
    )
    for ok, err_code in checks:
        if not ok:
            return False, err_code
    return True, ""


def _collect_transfer_results(
    group: Group, transfers: tuple[MemberTransfer, ...]
) -> tuple[tuple[MemberTransfer, ...], tuple[MissingMemberRef, ...]]:
    receipt_map: dict[tuple[str, str], MemberTransfer] = {}
    for receipt in transfers:
        key = (receipt.candidate_id, receipt.digest)
        existing = receipt_map.get(key)
        if existing is None or (not existing.ok and receipt.ok):
            receipt_map[key] = receipt
    verified: list[MemberTransfer] = []
    missing: list[MissingMemberRef] = []
    for member in group.members:
        matched = receipt_map.get((member.candidate_id, member.digest))
        ok, reason = _verify_transfer_receipt(member, group.id, matched)
        if ok and matched is not None:
            verified.append(matched)
        else:
            missing.append(
                MissingMemberRef(
                    child_id=member.child_id,
                    group_id=group.id,
                    candidate_id=member.candidate_id,
                    relative_path=member.relative_path,
                    content_version=member.content_version,
                    digest=member.digest,
                    reason=reason,
                )
            )
    return tuple(verified), tuple(missing)


def publish_group_atomically(
    group: Group,
    transfers: tuple[MemberTransfer, ...],
    *,
    previous: Group | None = None,
) -> GroupTransferState:
    """Atomically verify all bound members before flipping group visibility.

    Never shrinks a frozen group or exposes partial transferred members. If
    any bound member fails verification, ``half_visible`` is ``False`` and
    ``previous`` remains visible unchanged.
    """
    _validate_previous_group(group, previous)
    prev_vis = (
        previous if (previous is not None and previous.visible) else None
    )
    if not group.ready or not group.members:
        hidden = group._replace(transfer_complete=False, visible=False)
        return GroupTransferState(
            hidden,
            (),
            (),
            prev_vis,
            previous,
            False,
            False,
            False,
            prev_vis is not None,
        )
    verified, missing = _collect_transfer_results(group, transfers)
    if missing:
        hidden = group._replace(transfer_complete=False, visible=False)
        return GroupTransferState(
            hidden,
            verified,
            missing,
            prev_vis,
            previous,
            False,
            False,
            False,
            prev_vis is not None,
        )
    is_replay = (
        prev_vis is not None
        and prev_vis.id == group.id
        and prev_vis.group_digest == group.group_digest
    )
    if is_replay and prev_vis is not None:
        return GroupTransferState(
            prev_vis, verified, (), prev_vis, previous, False, True, True, True
        )
    visible_group = group._replace(transfer_complete=True, visible=True)
    return GroupTransferState(
        visible_group,
        verified,
        (),
        visible_group,
        previous,
        False,
        True,
        False,
        prev_vis is not None,
    )


def recover_group_members(
    state: GroupTransferState,
    recovered_transfers: tuple[MemberTransfer, ...],
) -> GroupTransferState:
    """Recover missing members and re-verify the entire bound group."""
    expected_keys = {
        (
            ref.child_id,
            ref.group_id,
            ref.candidate_id,
            ref.content_version,
            ref.digest,
        )
        for ref in state.missing_members
    }
    accepted = [
        receipt
        for receipt in recovered_transfers
        if (
            receipt.child_id,
            receipt.group_id,
            receipt.candidate_id,
            receipt.content_version,
            receipt.digest,
        )
        in expected_keys
    ]
    return publish_group_atomically(
        state.group,
        (*state.verified_members, *accepted),
        previous=state.previous_group,
    )
