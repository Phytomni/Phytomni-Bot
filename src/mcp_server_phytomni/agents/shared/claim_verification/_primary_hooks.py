# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Internal primary-answer verification hooks for Knowledge and BriefGene."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Final, cast

from ....contracts.claim_evidence import (
    ID_PATTERN,
    AnswerIdentity,
    AnswerIdentityNonV2,
    AnswerIdentityV2,
    SourceChannel,
)
from ....mcp.formatting.cited import citation_order_for
from ....storage.path_policy import IdFactory
from . import service as _service
from ._service_support import (
    is_nested_verification_scope,
    nested_verification_scope,
)
from .materials import (
    _RICH_TEXT_KEYS,
    _UPSTREAM_VERSION_KEYS,
    _extract_full_bytes,
    _first_str,
    _is_restricted,
    _make_handle_id,
    _resolve_doc_id,
    _resolve_safe_opt_id,
    classify_doc_identity,
    freeze_corpus,
)
from .request import (
    extract_verification_intent,
    resolve_request,
    sanitize_brief_gene_identifier,
)
from .service import VerifyAnswerKwargs
from .types import (
    AccessContext,
    AdmissionOptions,
    ChannelMaterialHandle,
    FrozenAnswer,
    MaterialSegment,
    VerificationAgent,
    VerificationPlan,
    VerificationRun,
)

_ID_FACTORY: Final[IdFactory] = IdFactory()
_ID_RE: Final[re.Pattern[str]] = re.compile(ID_PATTERN)
_PARAGRAPH_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"\n(?:[ \t]*\n)+")
_SAFE_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^A-Za-z0-9._:-]+")
_NO_ANNOTATION_SENTINEL: Final[str] = "No annotation available."
_TEXT_KEYS: Final[tuple[str, ...]] = (*_RICH_TEXT_KEYS, "snippet")
_PUBLIC_DEFAULT_SCOPES: Final[frozenset[str]] = frozenset(
    {"public", "retrieval", "database", "supplement"}
)
_BRIEF_GENE_ANNOTATION_FIELDS: Final[tuple[tuple[str, str, str], ...]] = (
    ("description_string", "description", "Description"),
    ("go_string", "go", "Core GO Annotations"),
    ("kegg_string", "kegg", "KEGG / MapMan Pathways"),
    ("interpro_string", "interpro", "InterPro Domains"),
    ("gene_structure_string", "structure", "Gene Structure"),
)

_PRIMARY_CTX: ContextVar[PrimaryVerificationContext | None] = ContextVar(
    "phytomni_c3_primary_verification_ctx",
    default=None,
)


def _empty_verify_kwargs() -> VerifyAnswerKwargs:
    return {}


@dataclass(slots=True)
class PrimaryVerificationContext:
    """Server-internal runtime inputs and run sink for primary verification."""

    plan: VerificationPlan | None = None
    answer_id: str | None = None
    v2_identity: tuple[str, str, int] | None = None
    verify_kwargs: VerifyAnswerKwargs = field(
        default_factory=_empty_verify_kwargs
    )
    recorded_runs: list[VerificationRun] = field(default_factory=list)


@contextmanager
def primary_verification_scope(
    context: PrimaryVerificationContext,
) -> Iterator[PrimaryVerificationContext]:
    """Bind server-internal C3 verification context for one top-level run."""
    token = _PRIMARY_CTX.set(context)
    try:
        yield context
    finally:
        _PRIMARY_CTX.reset(token)


@contextmanager
def refine_primary_verification_scope(
    plan: VerificationPlan | None = None,
    *,
    access: AccessContext | None = None,
) -> Iterator[PrimaryVerificationContext]:
    """Bind ``plan``/``access`` while preserving any outer V2 identity."""
    active = _PRIMARY_CTX.get()
    if active is None:
        vk: VerifyAnswerKwargs = (
            {"access_context": access} if access is not None else {}
        )
        with primary_verification_scope(
            PrimaryVerificationContext(plan=plan, verify_kwargs=vk)
        ) as created:
            yield created
        return
    prev_plan = active.plan
    had_access = "access_context" in active.verify_kwargs
    prev_access = active.verify_kwargs.get("access_context")
    if active.plan is None and plan is not None:
        active.plan = plan
    if access is not None and not had_access:
        active.verify_kwargs["access_context"] = access
    try:
        yield active
    finally:
        active.plan = prev_plan
        if had_access:
            active.verify_kwargs["access_context"] = prev_access
        elif access is not None:
            active.verify_kwargs.pop("access_context", None)


def current_primary_verification() -> PrimaryVerificationContext | None:
    """Return the active primary verification context, if any."""
    return _PRIMARY_CTX.get()


@dataclass(frozen=True, slots=True)
class _IndexedDoc:
    handle_meta: tuple[str, str, bool]
    doc_id: str
    channel: SourceChannel
    policy: tuple[str, bool]
    version: str | None
    content_hash: str | None
    segments: tuple[tuple[str, str], ...]

    @property
    def handle_id(self) -> str:
        """Return pre-promotion handle ID."""
        return self.handle_meta[0]

    @property
    def promoted_handle_id(self) -> str:
        """Return handle ID after optional ``content_hash`` promotion."""
        return self.handle_meta[1]

    @property
    def explicit_handle_id(self) -> bool:
        """Return whether the source document provided an explicit ID."""
        return self.handle_meta[2]

    @property
    def permission_scope(self) -> str:
        """Return resolved safe permission scope label."""
        return self.policy[0]

    @property
    def restricted(self) -> bool:
        """Return whether the source document is restricted."""
        return self.policy[1]


def _safe_locator(raw: object, fallback: str) -> str:
    if isinstance(raw, str) and raw.strip():
        cleaned = _SAFE_SLUG_RE.sub("-", raw.strip()).strip("-")
        if cleaned and len(cleaned) <= 512:
            return cleaned
    return fallback


def _extract_doc_segments(
    doc: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    raw_seq = doc.get("segments")
    if not isinstance(raw_seq, Sequence) or isinstance(raw_seq, (str, bytes)):
        raw_seq = doc.get("sections")
    if isinstance(raw_seq, Sequence) and not isinstance(raw_seq, (str, bytes)):
        out: list[tuple[str, str]] = []
        for idx, item in enumerate(raw_seq, start=1):
            if isinstance(item, Mapping):
                text = _first_str(item, ("text", "content", "snippet"))
                if text is not None:
                    loc = _safe_locator(item.get("locator"), f"p{idx}")
                    out.append((loc, text))
            elif (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[1], str)
                and item[1].strip()
            ):
                loc = _safe_locator(item[0], f"p{idx}")
                out.append((loc, item[1]))
        if out:
            return tuple(out)
    text = _first_str(doc, _TEXT_KEYS)
    if text is None:
        return ()
    parts = [
        part.strip()
        for part in _PARAGRAPH_SPLIT_RE.split(text)
        if part.strip()
    ]
    if not parts:
        return ()
    return tuple((f"p{idx}", part) for idx, part in enumerate(parts, start=1))


def _index_doc(doc: Mapping[str, Any], index: int) -> _IndexedDoc:
    doc_id = _resolve_doc_id(doc, index)
    _, channel = classify_doc_identity(doc)
    version = _first_str(doc, _UPSTREAM_VERSION_KEYS)
    full_bytes = _extract_full_bytes(doc)
    content_hash = (
        hashlib.sha256(full_bytes).hexdigest()
        if full_bytes is not None
        else None
    )
    explicit = _first_str(doc, ("handle_id", "material_handle"))
    explicit_ok = explicit is not None and bool(_ID_RE.fullmatch(explicit))
    default_perm = "private_upload" if channel == "upload" else channel
    perm_scope = _resolve_safe_opt_id(doc, ("permission_scope",), default_perm)
    restricted = _is_restricted(doc, channel)
    handle_id = _make_handle_id(doc, (doc_id, version, channel), index)
    promoted_version = version or content_hash
    promoted_id = (
        handle_id
        if promoted_version == version
        else _make_handle_id(doc, (doc_id, promoted_version, channel), index)
    )
    return _IndexedDoc(
        handle_meta=(handle_id, promoted_id, explicit_ok),
        doc_id=doc_id,
        channel=channel,
        policy=(perm_scope, restricted),
        version=version,
        content_hash=content_hash,
        segments=_extract_doc_segments(doc),
    )


class DocumentMaterialAccess:
    """In-memory ``MaterialAccess`` enforcing fail-closed handle access."""

    def __init__(
        self,
        documents: Sequence[Mapping[str, Any]],
        *,
        access_context: AccessContext | None = None,
    ) -> None:
        self._access_context = access_context
        self._docs = tuple(
            _index_doc(doc, idx) for idx, doc in enumerate(documents, start=1)
        )
        self._by_handle: dict[str, list[_IndexedDoc]] = {}
        for item in self._docs:
            self._by_handle.setdefault(item.handle_id, []).append(item)
            if item.promoted_handle_id != item.handle_id:
                self._by_handle.setdefault(item.promoted_handle_id, []).append(
                    item
                )

    def _has_permission(self, handle: ChannelMaterialHandle) -> bool:
        if self._access_context is None:
            return False
        perms = self._access_context.material_permissions
        return any(
            token in perms
            for token in (
                handle.permission_scope,
                handle.handle_id,
                handle.doc_id,
            )
        )

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Allow explicit public/default unrestricted handles only."""
        if handle.restricted or handle.channel == "upload":
            return self._has_permission(handle)
        if handle.permission_scope not in _PUBLIC_DEFAULT_SCOPES:
            return self._has_permission(handle)
        return True

    def _matching_docs(
        self, handle: ChannelMaterialHandle
    ) -> list[_IndexedDoc]:
        direct = self._by_handle.get(handle.handle_id)
        if direct:
            return [
                item
                for item in direct
                if item.doc_id == handle.doc_id
                and item.channel == handle.channel
                and item.permission_scope == handle.permission_scope
                and item.restricted == handle.restricted
            ]
        return [
            item
            for item in self._docs
            if not item.explicit_handle_id
            and item.doc_id == handle.doc_id
            and item.channel == handle.channel
            and item.permission_scope == handle.permission_scope
            and item.restricted == handle.restricted
            and handle.version in (item.version, item.content_hash)
        ]

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Yield all authorized segments for ``handle`` without truncation."""
        if not self.can_access(handle):
            return
        seen: set[str] = set()
        for item in self._matching_docs(handle):
            for locator, text in item.segments:
                if locator in seen:
                    continue
                seen.add(locator)
                meta = (
                    handle.doc_id,
                    handle.version,
                    handle.channel,
                    handle.handle_id,
                )
                yield MaterialSegment(*meta, locator, text)


_DOC_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"\[(?:document|doc)[:\s]*(\d+)\]",
    re.IGNORECASE,
)


def extract_raw_citation_bindings(
    text: str,
    docs: Sequence[Mapping[str, Any]],
) -> tuple[tuple[str, str], ...]:
    """Capture pre-renumbering citation token -> ``doc_id`` bindings."""
    if not text or not docs:
        return ()
    doc_tags_by_num: dict[int, list[str]] = {}
    for match in _DOC_TAG_RE.finditer(text):
        num = int(match.group(1))
        tag = match.group(0)
        bucket = doc_tags_by_num.setdefault(num, [])
        if tag not in bucket:
            bucket.append(tag)
    bindings: list[tuple[str, str]] = []
    seen_tags: set[str] = set()
    for number in citation_order_for(text):
        if not 1 <= number <= len(docs):
            continue
        doc = docs[number - 1]
        mat_type, _ = classify_doc_identity(doc)
        if mat_type == "database_annotation":
            continue
        doc_id = _resolve_doc_id(doc, number)
        matched_tags = doc_tags_by_num.get(number)
        if matched_tags:
            for tag in matched_tags:
                if tag not in seen_tags:
                    seen_tags.add(tag)
                    bindings.append((tag, doc_id))
        else:
            tag = f"[{number}]"
            if tag not in seen_tags:
                seen_tags.add(tag)
                bindings.append((tag, doc_id))
    return tuple(bindings)


def build_brief_gene_db_docs(state: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Project BriefGene BI annotation strings as non-literature records."""
    raw_gene = str(
        state.get("gene_id") or state.get("user_query") or "unknown"
    ).strip()
    safe_gene = _SAFE_SLUG_RE.sub("-", raw_gene).strip("-") or "unknown"
    safe_gene = safe_gene[:80]
    docs: list[dict[str, Any]] = []
    for key, slug, label in _BRIEF_GENE_ANNOTATION_FIELDS:
        raw_val = state.get(key)
        if not isinstance(raw_val, str):
            continue
        cleaned = raw_val.strip()
        if not cleaned or cleaned == _NO_ANNOTATION_SENTINEL:
            continue
        docs.append(
            {
                "doc_id": f"db-ann-{safe_gene}-{slug}",
                "material_type": "database_annotation",
                "source_channel": "database",
                "acquisition_scope": "excerpt",
                "is_database_annotation": True,
                "title": f"Database annotation ({label})",
                "content": cleaned,
            }
        )
    return docs


def build_brief_gene_section_spans(
    content: str,
    state: Mapping[str, Any],
    basic_info_block: str,
) -> tuple[tuple[str, int, int], ...]:
    """Locate sorted non-overlapping code-point spans in a BriefGene report."""
    candidates = (
        ("introduction", str(state.get("introduction_report") or "")),
        ("basic_info", basic_info_block),
        ("section_1", str(state.get("section1_markdown") or "")),
        ("section_2", str(state.get("section2_markdown") or "")),
        ("section_3", str(state.get("section3_markdown") or "")),
        ("section_4", str(state.get("section4_markdown") or "")),
    )
    spans: list[tuple[str, int, int]] = []
    cursor = 0
    for section_id, chunk in candidates:
        if not chunk:
            continue
        pos = content.find(chunk, cursor)
        if pos < 0:
            continue
        end = pos + len(chunk)
        spans.append((section_id, pos, end))
        cursor = end
    return tuple(spans)


def _coalesce_chunk_group(
    entries: Sequence[tuple[Mapping[str, Any], _IndexedDoc]],
) -> Mapping[str, Any]:
    if len(entries) == 1:
        return entries[0][0]
    merged = dict(entries[0][0])
    segments: list[dict[str, str]] = []
    seen_texts: set[str] = set()
    chunk_num = 0
    for _, indexed in entries:
        chunk_segments = [
            (loc, seg_text)
            for loc, seg_text in indexed.segments
            if seg_text not in seen_texts
        ]
        if not chunk_segments:
            continue
        chunk_num += 1
        for loc, seg_text in chunk_segments:
            seen_texts.add(seg_text)
            segments.append(
                {"locator": f"chunk{chunk_num}#{loc}", "text": seg_text}
            )
    if segments:
        merged["segments"] = segments
    return merged


def _doc_dedupe_meta(
    doc: Mapping[str, Any], indexed: _IndexedDoc
) -> tuple[tuple[Any, ...], tuple[Any, ...] | None]:
    mat_type, _ = classify_doc_identity(doc)
    perm = _first_str(doc, ("permission_scope",)) or ""
    vis = _first_str(doc, ("visibility",)) or ""
    level = _first_str(doc, ("access_level",)) or ""
    restricted = bool(
        doc.get("restricted") or doc.get("is_restricted") or doc.get("private")
    )
    explicit_id = indexed.handle_id if indexed.explicit_handle_id else ""
    dedupe_key = (
        indexed.doc_id,
        indexed.version,
        mat_type,
        indexed.channel,
        perm,
        vis,
        level,
        restricted,
        explicit_id,
        indexed.content_hash,
        indexed.segments,
    )
    can_coalesce = (
        indexed.version is None
        and indexed.content_hash is None
        and indexed.channel == "retrieval"
        and mat_type != "database_annotation"
        and not indexed.restricted
        and not restricted
        and not indexed.explicit_handle_id
        and bool(indexed.segments)
    )
    group_key = (
        (indexed.doc_id, mat_type, indexed.channel, perm, vis, level)
        if can_coalesce
        else None
    )
    return dedupe_key, group_key


def _dedupe_corpus_docs(
    docs: Sequence[Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Collapse duplicate fan-out docs and same-paper unversioned chunks."""
    seen: set[tuple[Any, ...]] = set()
    order: list[tuple[str, Any]] = []
    chunk_groups: dict[
        tuple[Any, ...], list[tuple[Mapping[str, Any], _IndexedDoc]]
    ] = {}
    for idx, doc in enumerate(docs, start=1):
        indexed = _index_doc(doc, idx)
        dedupe_key, group_key = _doc_dedupe_meta(doc, indexed)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        if group_key is not None:
            if group_key not in chunk_groups:
                chunk_groups[group_key] = []
                order.append(("group", group_key))
            chunk_groups[group_key].append((doc, indexed))
        else:
            order.append(("doc", doc))
    return [
        (
            _coalesce_chunk_group(chunk_groups[payload])
            if kind == "group"
            else payload
        )
        for kind, payload in order
    ]


def _build_answer_identity(
    answer_sha256: str,
    ctx: PrimaryVerificationContext | None,
) -> AnswerIdentity:
    if ctx is not None and ctx.v2_identity is not None:
        exec_id, msg_id, rev = ctx.v2_identity
        return AnswerIdentityV2(
            kind="v2",
            execution_id=exec_id,
            message_id=msg_id,
            output_revision=rev,
            answer_sha256=answer_sha256,
        )
    answer_id = (
        ctx.answer_id
        if ctx is not None and ctx.answer_id is not None
        else _ID_FACTORY.new_id("ans")
    )
    return AnswerIdentityNonV2(
        kind="non_v2",
        answer_id=answer_id,
        answer_sha256=answer_sha256,
    )


def _has_explicit_plan(ctx: PrimaryVerificationContext | None) -> bool:
    return bool(
        ctx is not None
        and ctx.plan is not None
        and (
            ctx.plan.mode != "auto"
            or ctx.plan.supplement_requested
            or ctx.plan.recheck_of is not None
        )
    )


def validate_brief_gene_entry(user_query: str) -> None:
    """Reject option-polluted BriefGene IDs before BI or LLM execution."""
    if _has_explicit_plan(_PRIMARY_CTX.get()):
        sanitize_brief_gene_identifier(user_query, None)


def _resolve_plan(
    agent: VerificationAgent,
    user_query: str,
    ctx: PrimaryVerificationContext | None,
    access_context: AccessContext | None,
) -> VerificationPlan:
    if ctx is not None and ctx.plan is not None:
        if agent == "brief_gene" and _has_explicit_plan(ctx):
            sanitize_brief_gene_identifier(user_query, None)
        return ctx.plan
    intent = (
        extract_verification_intent(user_query)
        if agent == "knowledge"
        else None
    )
    return resolve_request(
        agent,
        intent,
        None,
        options=AdmissionOptions(access=access_context),
    )


@dataclass(frozen=True, slots=True)
class PrimaryRunRequest:
    """Inputs frozen before invoking ``verify_primary_answer``."""

    agent: VerificationAgent
    user_query: str
    answer_text: str
    docs: Sequence[Mapping[str, Any]]
    raw_citation_bindings: tuple[tuple[str, str], ...]
    section_spans: tuple[tuple[str, int, int], ...] = ()


async def run_primary_verification(
    request: PrimaryRunRequest,
) -> VerificationRun:
    """Freeze answer + corpus and run ``verify_primary_answer`` once."""
    if is_nested_verification_scope():
        raise RuntimeError(
            "run_primary_verification cannot run inside a nested subgraph"
        )
    ctx = _PRIMARY_CTX.get()
    vk: VerifyAnswerKwargs = (
        cast(VerifyAnswerKwargs, dict(ctx.verify_kwargs))
        if ctx is not None
        else {}
    )
    access_context = vk.get("access_context")
    plan = _resolve_plan(
        request.agent, request.user_query, ctx, access_context
    )
    digest = hashlib.sha256(request.answer_text.encode("utf-8")).hexdigest()
    frozen = FrozenAnswer(
        answer_identity=_build_answer_identity(digest, ctx),
        text=request.answer_text,
        answer_sha256=digest,
        agent=request.agent,
        section_spans=request.section_spans,
        raw_citation_map=request.raw_citation_bindings,
    )
    caller_access = vk.get("access")
    corpus_docs = (
        request.docs
        if caller_access is not None
        else _dedupe_corpus_docs(request.docs)
    )
    access = (
        caller_access
        if caller_access is not None
        else DocumentMaterialAccess(corpus_docs, access_context=access_context)
    )
    corpus = freeze_corpus(
        frozen, corpus_docs, access, access_scope=access_context
    )
    vk["access"] = access
    run = await _service.verify_primary_answer(frozen, corpus, plan, **vk)
    if ctx is not None:
        ctx.recorded_runs.append(run)
    return run


__all__ = [
    "DocumentMaterialAccess",
    "PrimaryRunRequest",
    "PrimaryVerificationContext",
    "build_brief_gene_db_docs",
    "build_brief_gene_section_spans",
    "current_primary_verification",
    "extract_raw_citation_bindings",
    "is_nested_verification_scope",
    "nested_verification_scope",
    "primary_verification_scope",
    "refine_primary_verification_scope",
    "run_primary_verification",
    "validate_brief_gene_entry",
]
