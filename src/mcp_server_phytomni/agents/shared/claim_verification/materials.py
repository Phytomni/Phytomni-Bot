# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Freeze pre-renumbering verification corpus and material identities.

Material identities deduplicate only when both ``doc_id`` and a non-null
``version`` match. Same-version uploads and retrievals share one manifest
entry while preserving distinct per-channel access handles so retrieval
access never unlocks private upload slices.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Protocol, runtime_checkable

from ....contracts.claim_evidence import (
    ID_PATTERN,
    SHA256_PATTERN,
    AcquisitionScope,
    MaterialSummaryEntry,
    MaterialType,
    SourceChannel,
    VersionSource,
)
from ....mcp.formatting.cited import citation_order_for, resolve_stable_doc_id
from .types import (
    AccessContext,
    ChannelMaterialHandle,
    CitationMaterialBinding,
    ContentFingerprint,
    Corpus,
    FrozenAnswer,
    HandleAccessPolicy,
    MaterialRecord,
    MaterialSegment,
)

_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_SHA256_RE: Final[re.Pattern[str]] = re.compile(SHA256_PATTERN)
_ROOT_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^[/\\]")
_PATH_SCHEME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[A-Za-z]:[\\/]|(?:obs|s3|gs|az|hdfs|https?|ftp)://|file:/+)",
    re.IGNORECASE,
)
_CONTROL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
_TRAVERSAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[/\\])\.\.(?:$|[/\\])"
)
_MATERIAL_TYPE_ALIASES: Final[dict[str, MaterialType]] = {
    "paper": "paper",
    "article": "paper",
    "journal": "paper",
    "journal_article": "paper",
    "preprint": "preprint",
    "arxiv": "preprint",
    "biorxiv": "preprint",
    "medrxiv": "preprint",
    "patent": "patent",
    "book": "book",
    "monograph": "book",
    "textbook": "book",
    "academic_book": "book",
    "database_annotation": "database_annotation",
    "db_annotation": "database_annotation",
    "annotation": "database_annotation",
    "database": "database_annotation",
    "uploaded_document": "uploaded_document",
    "upload": "uploaded_document",
    "uploaded": "uploaded_document",
    "user_upload": "uploaded_document",
}
_CHANNEL_ALIASES: Final[dict[str, SourceChannel]] = {
    "retrieval": "retrieval",
    "upload": "upload",
    "uploaded": "upload",
    "user_upload": "upload",
    "uploaded_document": "upload",
    "database": "database",
    "db_annotation": "database",
    "annotation": "database",
    "database_annotation": "database",
    "supplement": "supplement",
}
_SCOPE_ALIASES: Final[dict[str, AcquisitionScope]] = {
    "full_text": "full_text",
    "fulltext": "full_text",
    "full": "full_text",
    "excerpt": "excerpt",
    "snippet": "excerpt",
    "chunk": "excerpt",
    "partial": "excerpt",
    "abstract": "excerpt",
    "metadata_only": "metadata_only",
    "metadata": "metadata_only",
}
_SPECIFIC_LIT_TYPES: Final[frozenset[MaterialType]] = frozenset(
    {"paper", "preprint", "patent", "book"}
)
_SCOPE_RANK: Final[dict[AcquisitionScope, int]] = {
    "metadata_only": 0,
    "excerpt": 1,
    "full_text": 2,
}
_RESTRICTED_LABELS: Final[frozenset[str]] = frozenset(
    {"restricted", "private", "confidential"}
)
_UPSTREAM_VERSION_KEYS: Final[tuple[str, ...]] = (
    "doc_version",
    "version",
    "document_version",
    "data_version",
)
_RICH_TEXT_KEYS: Final[tuple[str, ...]] = (
    "big_content",
    "full_text",
    "content",
    "chunk_text",
    "text",
    "answer",
)
_MAX_ID_LEN: Final[int] = 256
_MAX_LOCATOR_LEN: Final[int] = 512


@runtime_checkable
class MaterialAccess(Protocol):
    """Caller-supplied authorized reader adapter for controlled materials."""

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Return whether the caller is authorized to read ``handle``."""
        ...

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Yield all authorized segments for ``handle`` in original order."""
        ...


@dataclass(frozen=True, slots=True)
class _VersionInfo:
    version: str | None
    version_source: VersionSource | None
    version_byte_length: int | None
    content_hash: str | None
    handle_byte_length: int | None = None


@dataclass(frozen=True, slots=True)
class _ResolvedDoc:
    doc_id: str
    material_type: MaterialType
    channel: SourceChannel
    acquisition_scope: AcquisitionScope
    version_info: _VersionInfo
    handle: ChannelMaterialHandle
    authorized: bool


@dataclass(slots=True)
class _MaterialGroup:
    material_id: str
    doc_id: str
    material_type: MaterialType
    channels: set[SourceChannel]
    version_info: _VersionInfo
    handles: dict[str, ChannelMaterialHandle]
    authorized_scope: AcquisitionScope | None = None


def _first_str(doc: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = doc.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _lookup_alias[T](raw: str, aliases: Mapping[str, T], field_name: str) -> T:
    token = re.sub(r"[\s-]+", "_", raw.strip().lower())
    mapped = aliases.get(token)
    if mapped is None:
        raise ValueError(f"unsupported {field_name}: {raw}")
    return mapped


def _validate_safe_ref(value: object, field_name: str, max_len: int) -> str:
    if (
        not isinstance(value, str)
        or not value
        or _CONTROL_CHAR_RE.search(value)
    ):
        raise ValueError(f"{field_name} must be a safe non-path identifier")
    has_bad_path = (
        _ROOT_PATH_RE.search(value)
        or _PATH_SCHEME_RE.search(value)
        or _TRAVERSAL_RE.search(value)
    )
    if value.strip() != value or len(value) > max_len or has_bad_path:
        raise ValueError(f"{field_name} must be a safe non-path identifier")
    return value


def _validate_version_str(raw: str) -> str:
    if (
        "\x00" in raw
        or raw.strip() != raw
        or not raw
        or len(raw) > _MAX_ID_LEN
    ):
        raise ValueError("version must be a valid non-blank string")
    return raw


def _resolve_doc_id(doc: Mapping[str, Any], fallback_index: int) -> str:
    raw = _first_str(doc, ("source_doc_id", "doc_id", "file_id", "chunk_id"))
    if raw is None:
        raw = resolve_stable_doc_id(doc, fallback_index=fallback_index)
    return _validate_safe_ref(raw, "doc_id", _MAX_ID_LEN)


def _resolve_channel(
    doc: Mapping[str, Any], explicit_type: MaterialType | None
) -> SourceChannel:
    raw = _first_str(doc, ("source_channel", "channel"))
    if raw is not None:
        return _lookup_alias(raw, _CHANNEL_ALIASES, "source_channel")
    raw_seq = doc.get("source_channels")
    if isinstance(raw_seq, Sequence) and not isinstance(raw_seq, (str, bytes)):
        if len(raw_seq) > 1:
            raise ValueError("each document must declare one source_channel")
        if len(raw_seq) == 1 and isinstance(raw_seq[0], str):
            return _lookup_alias(
                raw_seq[0], _CHANNEL_ALIASES, "source_channel"
            )
    if explicit_type == "uploaded_document":
        return "upload"
    if (
        explicit_type == "database_annotation"
        or doc.get("is_database_annotation") is True
    ):
        return "database"
    return "retrieval"


def _has_rich_text(doc: Mapping[str, Any]) -> bool:
    if _first_str(doc, _RICH_TEXT_KEYS) is not None:
        return True
    return any(
        isinstance(raw, Sequence)
        and not isinstance(raw, (str, bytes))
        and bool(raw)
        for raw in (doc.get("segments"), doc.get("sections"))
    )


def _extract_full_bytes(doc: Mapping[str, Any]) -> bytes | None:
    if (
        doc.get("is_full_version") is False
        or doc.get("full_version_boundary_known") is False
        or doc.get("is_excerpt") is True
    ):
        return None
    raw_full = doc.get("full_version_bytes")
    if isinstance(raw_full, bytes):
        return raw_full or None
    raw_content = doc.get("content_bytes")
    if isinstance(raw_content, bytes) and (
        doc.get("is_full_version") is True
        or doc.get("full_version_boundary_known") is True
    ):
        return raw_content or None
    return None


def _resolve_scope(doc: Mapping[str, Any]) -> AcquisitionScope:
    raw = _first_str(doc, ("acquisition_scope",))
    if raw is not None:
        scope = _lookup_alias(raw, _SCOPE_ALIASES, "acquisition_scope")
        if scope == "full_text":
            if doc.get("is_excerpt") is True:
                raise ValueError("excerpt cannot be classified as full_text")
            if (
                doc.get("is_full_version") is False
                or doc.get("full_version_boundary_known") is False
            ):
                raise ValueError("partial doc cannot be full_text")
            if (
                _extract_full_bytes(doc) is None
                and doc.get("is_full_version") is not True
                and not _has_rich_text(doc)
                and _first_str(doc, ("snippet",)) is not None
            ):
                return "excerpt"
        return scope
    if doc.get("is_full_version") is True and (
        _extract_full_bytes(doc) is not None or _has_rich_text(doc)
    ):
        return "full_text"
    if _has_rich_text(doc) or _first_str(doc, ("snippet",)) is not None:
        return "excerpt"
    return "metadata_only"


def _is_restricted(doc: Mapping[str, Any], channel: SourceChannel) -> bool:
    if any(
        doc.get(k) is True for k in ("restricted", "is_restricted", "private")
    ):
        return True
    vis = _first_str(doc, ("visibility",))
    lvl = _first_str(doc, ("access_level",))
    if any(
        lb is not None and lb.lower() in _RESTRICTED_LABELS
        for lb in (vis, lvl)
    ):
        return True
    if channel == "upload":
        return not (
            doc.get("restricted") is False
            and vis is not None
            and vis.lower() == "public"
        )
    return False


def _resolve_safe_opt_id(
    doc: Mapping[str, Any], keys: tuple[str, ...], fallback: str
) -> str:
    raw = _first_str(doc, keys)
    return raw if raw is not None and _ID_RE.fullmatch(raw) else fallback


def _validate_content_hash(
    version: str,
    byte_length: object,
    scope: AcquisitionScope,
    doc: Mapping[str, Any],
    full_bytes: bytes | None,
) -> int:
    if scope != "full_text":
        raise ValueError("content_hash requires full_text acquisition_scope")
    if (
        doc.get("is_full_version") is False
        or doc.get("full_version_boundary_known") is False
    ):
        raise ValueError("content_hash requires known full-version boundary")
    if not _SHA256_RE.fullmatch(version):
        raise ValueError("content_hash version must be 64-hex lowercase")
    if (
        not isinstance(byte_length, int)
        or isinstance(byte_length, bool)
        or byte_length < 1
    ):
        raise ValueError("content_hash requires version_byte_length >= 1")
    if full_bytes is not None:
        actual = hashlib.sha256(full_bytes).hexdigest()
        if actual != version or len(full_bytes) != byte_length:
            raise ValueError("content_hash does not match full_version_bytes")
    return byte_length


def _resolve_version(
    doc: Mapping[str, Any],
    scope: AcquisitionScope,
    *,
    allow_full_bytes: bool,
) -> _VersionInfo:
    raw_ver = _first_str(doc, _UPSTREAM_VERSION_KEYS)
    raw_src = _first_str(doc, ("version_source",))
    raw_len = doc.get("version_byte_length")
    if raw_src is not None and raw_src not in ("upstream", "content_hash"):
        raise ValueError(f"unsupported version_source: {raw_src}")
    full_bytes = (
        _extract_full_bytes(doc)
        if allow_full_bytes and scope == "full_text"
        else None
    )
    if raw_ver is None:
        if raw_src is not None:
            raise ValueError("version and version_source must be co-present")
        if raw_len is not None:
            raise ValueError("version_byte_length requires content_hash")
        if full_bytes is None:
            return _VersionInfo(None, None, None, None)
        digest = hashlib.sha256(full_bytes).hexdigest()
        length = len(full_bytes)
        return _VersionInfo(digest, "content_hash", length, digest, length)
    version = _validate_version_str(raw_ver)
    if raw_src == "content_hash":
        length = _validate_content_hash(
            version, raw_len, scope, doc, full_bytes
        )
        if not allow_full_bytes:
            return _VersionInfo(None, None, None, None)
        return _VersionInfo(version, "content_hash", length, version, length)
    if raw_len is not None:
        raise ValueError("upstream version forbids version_byte_length")
    full_digest = (
        hashlib.sha256(full_bytes).hexdigest() if full_bytes else None
    )
    full_len = len(full_bytes) if full_bytes else None
    return _VersionInfo(version, "upstream", None, full_digest, full_len)


def _iter_verified_segments(
    handle: ChannelMaterialHandle, access: MaterialAccess
) -> Iterator[MaterialSegment]:
    for segment in access.iter_segments(handle):
        if (
            segment.channel != handle.channel
            or segment.handle_id != handle.handle_id
            or segment.doc_id != handle.doc_id
            or segment.version != handle.version
        ):
            raise PermissionError(
                "segment metadata violates per-channel handle isolation"
            )
        _validate_safe_ref(segment.locator, "locator", _MAX_LOCATOR_LEN)
        yield segment


def _make_handle_id(
    doc: Mapping[str, Any],
    identity: tuple[str, str | None, SourceChannel],
    index: int,
) -> str:
    doc_id, version, channel = identity
    seed = f"{doc_id}:{version or ''}:{channel}:{index}"
    fallback = f"hdl-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
    return _resolve_safe_opt_id(
        doc, ("handle_id", "material_handle"), fallback
    )


def classify_doc_identity(
    doc: Mapping[str, Any],
) -> tuple[MaterialType, SourceChannel]:
    """Resolve canonical ``(material_type, source_channel)`` from raw doc."""
    raw_type = _first_str(
        doc, ("material_type", "doc_type", "document_type", "source_type")
    )
    explicit = (
        _lookup_alias(raw_type, _MATERIAL_TYPE_ALIASES, "material_type")
        if raw_type is not None
        else None
    )
    channel = _resolve_channel(doc, explicit)
    mat_type: MaterialType = explicit or (
        "database_annotation"
        if doc.get("is_database_annotation") is True or channel == "database"
        else "uploaded_document" if channel == "upload" else "paper"
    )
    return mat_type, channel


def _classify_doc(
    doc: Mapping[str, Any],
) -> tuple[MaterialType, SourceChannel, AcquisitionScope]:
    mat_type, channel = classify_doc_identity(doc)
    return mat_type, channel, _resolve_scope(doc)


def _build_denied_handle(
    doc: Mapping[str, Any],
    probe: ChannelMaterialHandle,
    version: str | None,
    index: int,
) -> ChannelMaterialHandle:
    denied_id = (
        probe.handle_id
        if version == probe.version
        else _make_handle_id(
            doc, (probe.doc_id, version, probe.channel), index
        )
    )
    return replace(
        probe,
        handle_id=denied_id,
        version=version,
        policy=replace(probe.policy, acquisition_scope="metadata_only"),
        fingerprint=ContentFingerprint(),
    )


def _finalize_handle(
    doc: Mapping[str, Any],
    probe: ChannelMaterialHandle,
    ver_info: _VersionInfo,
    access: MaterialAccess,
    index: int,
) -> tuple[ChannelMaterialHandle, _VersionInfo, bool]:
    bound_id = (
        probe.handle_id
        if ver_info.version == probe.version
        else _make_handle_id(
            doc, (probe.doc_id, ver_info.version, probe.channel), index
        )
    )
    bound = replace(
        probe,
        handle_id=bound_id,
        version=ver_info.version,
        fingerprint=ContentFingerprint(
            content_hash=ver_info.content_hash,
            version_byte_length=ver_info.handle_byte_length,
        ),
    )
    if (
        bound.handle_id != probe.handle_id or bound.version != probe.version
    ) and not access.can_access(bound):
        cleared = _VersionInfo(None, None, None, None)
        return _build_denied_handle(doc, probe, None, index), cleared, False
    locators = tuple(
        seg.locator for seg in _iter_verified_segments(bound, access)
    )
    return replace(bound, locator_ids=locators), ver_info, True


def _resolve_doc(
    doc: Mapping[str, Any], index: int, access: MaterialAccess
) -> _ResolvedDoc:
    doc_id = _resolve_doc_id(doc, index)
    mat_type, channel, scope = _classify_doc(doc)
    raw_ver = _first_str(doc, _UPSTREAM_VERSION_KEYS)
    tentative_ver = _validate_version_str(raw_ver) if raw_ver else None
    default_perm = "private_upload" if channel == "upload" else channel
    policy = HandleAccessPolicy(
        permission_scope=_resolve_safe_opt_id(
            doc, ("permission_scope",), default_perm
        ),
        restricted=_is_restricted(doc, channel),
        acquisition_scope=scope,
    )
    probe = ChannelMaterialHandle(
        handle_id=_make_handle_id(
            doc, (doc_id, tentative_ver, channel), index
        ),
        doc_id=doc_id,
        version=tentative_ver,
        channel=channel,
        policy=policy,
    )
    authorized = bool(access.can_access(probe))
    ver_info = _resolve_version(doc, scope, allow_full_bytes=authorized)
    if authorized:
        handle, ver_info, authorized = _finalize_handle(
            doc, probe, ver_info, access, index
        )
    else:
        handle = _build_denied_handle(doc, probe, ver_info.version, index)
    return _ResolvedDoc(
        doc_id=doc_id,
        material_type=mat_type,
        channel=channel,
        acquisition_scope=scope,
        version_info=ver_info,
        handle=handle,
        authorized=authorized,
    )


def _merge_material_type(
    existing: MaterialType, incoming: MaterialType
) -> MaterialType:
    if existing == incoming:
        return existing
    if existing == "uploaded_document" and incoming in _SPECIFIC_LIT_TYPES:
        return incoming
    if incoming == "uploaded_document" and existing in _SPECIFIC_LIT_TYPES:
        return existing
    raise ValueError("conflicting material_type for same doc_id and version")


def _merge_into_group(group: _MaterialGroup, item: _ResolvedDoc) -> None:
    group.material_type = _merge_material_type(
        group.material_type, item.material_type
    )
    g_ver, i_ver = group.version_info, item.version_info
    if (
        g_ver.version_source != i_ver.version_source
        or g_ver.version_byte_length != i_ver.version_byte_length
    ):
        raise ValueError("conflicting version metadata for material identity")
    if (
        g_ver.content_hash is not None
        and i_ver.content_hash is not None
        and g_ver.content_hash != i_ver.content_hash
    ):
        raise ValueError("conflicting full_version_bytes content_hash")
    group.version_info = replace(
        g_ver, content_hash=g_ver.content_hash or i_ver.content_hash
    )
    group.channels.add(item.channel)
    if item.authorized and (
        group.authorized_scope is None
        or _SCOPE_RANK[item.acquisition_scope]
        > _SCOPE_RANK[group.authorized_scope]
    ):
        group.authorized_scope = item.acquisition_scope
    inc = item.handle
    prev = group.handles.get(inc.handle_id)
    if prev is None:
        group.handles[inc.handle_id] = inc
        return
    if prev.channel != inc.channel:
        raise ValueError("handle_id conflict across distinct channels")
    if prev.permission_scope != inc.permission_scope:
        raise ValueError("permission_scope conflict for duplicate handle_id")
    best_scope = (
        inc.acquisition_scope
        if item.authorized
        and _SCOPE_RANK[inc.acquisition_scope]
        > _SCOPE_RANK[prev.acquisition_scope]
        else prev.acquisition_scope
    )
    group.handles[inc.handle_id] = replace(
        prev,
        policy=HandleAccessPolicy(
            permission_scope=prev.permission_scope,
            restricted=prev.restricted or inc.restricted,
            acquisition_scope=best_scope,
        ),
        locator_ids=tuple(
            dict.fromkeys((*prev.locator_ids, *inc.locator_ids))
        ),
        fingerprint=ContentFingerprint(
            content_hash=prev.content_hash or inc.content_hash,
            version_byte_length=(
                prev.version_byte_length or inc.version_byte_length
            ),
        ),
    )


def _collect_raw_bindings(
    answer: FrozenAnswer, ordered_doc_ids: Sequence[str | None]
) -> tuple[tuple[str, str], ...]:
    raw_bindings: list[tuple[str, str]] = []
    seen_refs: set[str] = set()
    for ref, doc_id in answer.raw_citation_map:
        if (
            isinstance(ref, str)
            and ref.strip()
            and isinstance(doc_id, str)
            and doc_id.strip()
        ):
            safe_doc_id = _validate_safe_ref(doc_id, "doc_id", _MAX_ID_LEN)
            raw_bindings.append((ref, safe_doc_id))
            seen_refs.add(ref)
            seen_refs.add(
                ref[1:-1].strip()
                if ref.startswith("[") and ref.endswith("]")
                else f"[{ref}]"
            )
    for number in citation_order_for(answer.text):
        token = f"[{number}]"
        if (
            token not in seen_refs
            and str(number) not in seen_refs
            and 1 <= number <= len(ordered_doc_ids)
        ):
            target = ordered_doc_ids[number - 1]
            if target is not None:
                raw_bindings.append((token, target))
                seen_refs.add(token)
    return tuple(raw_bindings)


def _map_bindings_to_records(
    raw_bindings: Sequence[tuple[str, str]],
    base_records: Sequence[MaterialRecord],
) -> tuple[tuple[CitationMaterialBinding, ...], dict[str, list[str]]]:
    by_doc_id: dict[str, list[MaterialRecord]] = {}
    for record in base_records:
        by_doc_id.setdefault(record.entry.doc_id, []).append(record)
    mappings: list[CitationMaterialBinding] = []
    refs_by_mat: dict[str, list[str]] = {}
    for ref, doc_id in raw_bindings:
        matched = by_doc_id.get(doc_id, [])
        single = matched[0] if len(matched) == 1 else None
        mappings.append(
            CitationMaterialBinding(
                citation_ref=ref,
                doc_id=doc_id,
                version=single.entry.version if single is not None else None,
                material_ids=tuple(rec.material_id for rec in matched),
                ambiguous=len(matched) > 1,
            )
        )
        for rec in matched:
            refs_by_mat.setdefault(rec.material_id, [])
            if ref not in refs_by_mat[rec.material_id]:
                refs_by_mat[rec.material_id].append(ref)
    return tuple(mappings), refs_by_mat


def _new_material_group(resolved: _ResolvedDoc, index: int) -> _MaterialGroup:
    ver = resolved.version_info.version
    seed = (
        f"{resolved.doc_id}@{ver}"
        if ver is not None
        else f"{resolved.doc_id}@<unversioned:{index}>"
    )
    mat_id = f"mat-{hashlib.sha256(seed.encode('utf-8')).hexdigest()[:24]}"
    scope: AcquisitionScope | None = (
        resolved.acquisition_scope if resolved.authorized else None
    )
    return _MaterialGroup(
        material_id=mat_id,
        doc_id=resolved.doc_id,
        material_type=resolved.material_type,
        channels={resolved.channel},
        version_info=resolved.version_info,
        handles={resolved.handle.handle_id: resolved.handle},
        authorized_scope=scope,
    )


def _group_to_record(group: _MaterialGroup) -> MaterialRecord:
    ver = group.version_info
    return MaterialRecord(
        material_id=group.material_id,
        entry=MaterialSummaryEntry(
            doc_id=group.doc_id,
            material_type=group.material_type,
            source_channels=tuple(sorted(group.channels)),
            acquisition_scope=group.authorized_scope or "metadata_only",
            version=ver.version,
            version_source=ver.version_source,
            version_byte_length=ver.version_byte_length,
        ),
        channel_handles=tuple(group.handles.values()),
        is_checkable_literature=(group.material_type != "database_annotation"),
        content_hash=ver.content_hash,
    )


def _collect_material_groups(
    documents: Sequence[Mapping[str, Any]],
    access: MaterialAccess,
) -> tuple[list[_MaterialGroup], list[str | None]]:
    groups: list[_MaterialGroup] = []
    by_identity: dict[tuple[str, str], _MaterialGroup] = {}
    handle_owner: dict[str, tuple[str, SourceChannel]] = {}
    ordered_doc_ids: list[str | None] = []
    for index, doc in enumerate(documents, start=1):
        resolved = _resolve_doc(doc, index, access)
        ordered_doc_ids.append(
            resolved.doc_id
            if resolved.material_type != "database_annotation"
            else None
        )
        ver = resolved.version_info.version
        key = (resolved.doc_id, ver) if ver is not None else None
        group = by_identity.get(key) if key is not None else None
        if group is None:
            group = _new_material_group(resolved, index)
            groups.append(group)
            if key is not None:
                by_identity[key] = group
        else:
            _merge_into_group(group, resolved)
        owner = handle_owner.get(resolved.handle.handle_id)
        current = (group.material_id, resolved.channel)
        if owner is not None and owner != current:
            raise ValueError(
                "handle_id conflict across distinct materials or channels"
            )
        handle_owner[resolved.handle.handle_id] = current
    return groups, ordered_doc_ids


def freeze_corpus(
    answer: FrozenAnswer,
    documents: Sequence[Mapping[str, Any]],
    access: MaterialAccess,
    *,
    access_scope: AccessContext | None = None,
) -> Corpus:
    """Freeze pre-renumbering materials, versions, and authorized handles.

    Captures all pre-renumbering citation bindings and every acquired segment
    locator (with no segment cap) without copying raw document text or
    internal storage paths into the returned ``Corpus``.
    """
    groups, ordered_doc_ids = _collect_material_groups(documents, access)
    base_records = tuple(_group_to_record(grp) for grp in groups)
    raw_bindings = _collect_raw_bindings(answer, ordered_doc_ids)
    mappings, refs_by_mat = _map_bindings_to_records(
        raw_bindings, base_records
    )
    records = tuple(
        replace(rec, citation_refs=tuple(refs_by_mat.get(rec.material_id, ())))
        for rec in base_records
    )
    return Corpus(
        materials=tuple(rec.entry for rec in records),
        raw_citation_bindings=raw_bindings,
        access_scope=access_scope,
        records=records,
        citation_mappings=mappings,
    )


def corpus_to_material_summary(
    corpus: Corpus,
) -> tuple[MaterialSummaryEntry, ...]:
    """Serialize ``corpus`` to public-safe ``MaterialSummaryEntry`` items."""
    source = (
        (record.entry for record in corpus.records)
        if corpus.records
        else corpus.materials
    )
    return tuple(
        MaterialSummaryEntry(
            doc_id=entry.doc_id,
            material_type=entry.material_type,
            source_channels=entry.source_channels,
            acquisition_scope=entry.acquisition_scope,
            version=entry.version,
            version_source=entry.version_source,
            version_byte_length=entry.version_byte_length,
        )
        for entry in source
    )


def iter_authorized_segments(
    corpus: Corpus,
    access: MaterialAccess,
    *,
    material_id: str | None = None,
    doc_id: str | None = None,
    channel: SourceChannel | None = None,
) -> Iterator[MaterialSegment]:
    """Yield all authorized segments for matching handles without caps."""
    for record in corpus.records:
        if material_id is not None and record.material_id != material_id:
            continue
        if doc_id is not None and record.entry.doc_id != doc_id:
            continue
        for handle in record.channel_handles:
            if channel is not None and handle.channel != channel:
                continue
            if not access.can_access(handle):
                continue
            yield from _iter_verified_segments(handle, access)
