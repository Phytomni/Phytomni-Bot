# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Unit tests for C3 corpus freezing, material identity, and segment access."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from typing import Any, cast

import pytest

from mcp_server_phytomni.agents.shared.claim_verification import (
    ChannelMaterialHandle,
    Corpus,
    FrozenAnswer,
    MaterialAccess,
    MaterialSegment,
    corpus_to_material_summary,
    freeze_corpus,
    iter_authorized_segments,
)
from mcp_server_phytomni.contracts.claim_evidence import (
    AnswerIdentityNonV2,
    EvidenceBundle,
    MaterialSummaryEntry,
    SourceChannel,
)
from mcp_server_phytomni.mcp.formatting.cited import normalize_citations

_PUBLIC_MANIFEST_KEYS = frozenset(
    {
        "doc_id",
        "material_type",
        "source_channels",
        "acquisition_scope",
        "version",
        "version_source",
        "version_byte_length",
    }
)


class _StubMaterialAccess:
    """In-memory authorized segment reader keyed strictly by handle_id."""

    def __init__(
        self,
        segments_by_handle: Mapping[str, list[tuple[str, str]]],
        *,
        allowed_handles: set[str] | None = None,
        allowed_channels: set[str] | None = None,
        spoof_channel: str | None = None,
    ) -> None:
        self._segments_by_handle = segments_by_handle
        self._allowed_handles = allowed_handles
        self._allowed_channels = allowed_channels
        self._spoof_channel = spoof_channel
        self.access_checks: list[tuple[str, str]] = []
        self.segment_reads: list[tuple[str, str]] = []

    def can_access(self, handle: ChannelMaterialHandle) -> bool:
        """Return whether the stub grants access to ``handle``."""
        self.access_checks.append((handle.handle_id, handle.channel))
        if (
            self._allowed_channels is not None
            and handle.channel not in self._allowed_channels
        ):
            return False
        if self._allowed_handles is not None:
            return handle.handle_id in self._allowed_handles
        return True

    def iter_segments(
        self, handle: ChannelMaterialHandle
    ) -> Iterable[MaterialSegment]:
        """Yield synthetic segments for an authorized ``handle``."""
        self.segment_reads.append((handle.handle_id, handle.channel))
        if not self.can_access(handle):
            raise PermissionError(f"denied handle {handle.handle_id}")
        out_channel = cast(
            SourceChannel, self._spoof_channel or handle.channel
        )
        for locator, text in self._segments_by_handle.get(
            handle.handle_id, ()
        ):
            yield MaterialSegment(
                doc_id=handle.doc_id,
                version=handle.version,
                channel=out_channel,
                handle_id=handle.handle_id,
                locator=locator,
                text=text,
            )


def _freeze_answer(
    text: str,
    raw_citation_map: tuple[tuple[str, str], ...] = (),
) -> FrozenAnswer:
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return FrozenAnswer(
        answer_identity=AnswerIdentityNonV2(
            kind="non_v2", answer_id="ans-mat-001", answer_sha256=digest
        ),
        text=text,
        answer_sha256=digest,
        agent="review",
        raw_citation_map=raw_citation_map,
    )


def _full_bytes_doc(
    doc_id: str,
    raw_bytes: bytes,
    handle_id: str,
    material_type: str = "paper",
) -> dict[str, Any]:
    return {
        "doc_id": doc_id,
        "handle_id": handle_id,
        "title": f"Title {doc_id}",
        "material_type": material_type,
        "source_channel": "retrieval",
        "acquisition_scope": "full_text",
        "full_version_bytes": raw_bytes,
    }


def _assert_denied_manifest(
    corpus_denied: Corpus,
    restricted_access: _StubMaterialAccess,
    patent_bytes: bytes,
) -> int:
    assert ("hdl-up-same", "upload") not in restricted_access.segment_reads
    summary = corpus_to_material_summary(corpus_denied)
    assert all(isinstance(item, MaterialSummaryEntry) for item in summary)
    merged = [m for m in summary if m.doc_id == "paper-same"]
    assert len(merged) == 1
    assert merged[0].source_channels == ("retrieval", "upload")
    assert merged[0].material_type == "paper"
    assert merged[0].acquisition_scope == "excerpt"
    assert merged[0].version == "v2025.04"
    assert merged[0].version_source == "upstream"
    assert merged[0].version_byte_length is None
    v_entries = [m for m in summary if m.doc_id == "paper-same-title-a"]
    assert {m.version for m in v_entries} == {"v1", "v2"}
    nover = [m for m in summary if m.doc_id == "paper-no-ver"]
    assert len(nover) == 2
    for entry in nover:
        assert (
            entry.version,
            entry.version_source,
            entry.version_byte_length,
        ) == (None, None, None)
        assert entry.acquisition_scope == "excerpt"
    patents = [m for m in summary if m.doc_id == "paper-cited-3"]
    assert len(patents) == 1
    assert patents[0].material_type == "patent"
    assert patents[0].version == hashlib.sha256(patent_bytes).hexdigest()
    assert patents[0].version_source == "content_hash"
    assert patents[0].version_byte_length == len(patent_bytes)
    db_recs = [
        r for r in corpus_denied.records if r.entry.doc_id == "db-uniprot-001"
    ]
    assert len(db_recs) == 1
    assert db_recs[0].entry.material_type == "database_annotation"
    assert db_recs[0].entry.source_channels == ("database",)
    assert db_recs[0].is_checkable_literature is False
    return len(summary)


def _assert_manifest_safe(
    corpus_full: Corpus, docs: list[dict[str, Any]]
) -> None:
    dumped = [
        item.model_dump(mode="json")
        for item in corpus_to_material_summary(corpus_full)
    ]
    for row in dumped:
        assert set(row.keys()) == _PUBLIC_MANIFEST_KEYS
    manifest_json = json.dumps(dumped, ensure_ascii=False)
    corpus_repr = repr(corpus_full)
    for forbidden in (
        "file_path",
        "obs_key",
        "storage_key",
        "/home/",
        "obs://",
        "s3://",
        docs[1]["content"],
        docs[0]["content"],
    ):
        assert forbidden not in manifest_json
        assert forbidden not in corpus_repr


def _assert_full_and_redacted(
    answer: FrozenAnswer,
    corpus_full: Corpus,
    segments: Mapping[str, list[tuple[str, str]]],
    docs: list[dict[str, Any]],
) -> None:
    merged = next(
        r for r in corpus_full.records if r.entry.doc_id == "paper-same"
    )
    assert merged.entry.source_channels == ("retrieval", "upload")
    assert merged.entry.acquisition_scope == "full_text"
    up_hdl = next(h for h in merged.channel_handles if h.channel == "upload")
    assert up_hdl.restricted is True
    assert (
        up_hdl.content_hash
        == hashlib.sha256(docs[1]["full_version_bytes"]).hexdigest()
    )
    assert up_hdl.version_byte_length == len(docs[1]["full_version_bytes"])
    pub_reader = _StubMaterialAccess(segments, allowed_channels={"retrieval"})
    visible = list(
        iter_authorized_segments(
            corpus_full, pub_reader, material_id=merged.material_id
        )
    )
    assert [(s.channel, s.locator, s.text) for s in visible] == [
        ("retrieval", "section:abstract#p1", docs[0]["content"])
    ]
    assert ("hdl-up-same", "upload") not in pub_reader.segment_reads
    renumbered, _refs = normalize_citations(answer.text, docs)
    assert "<sup>2</sup>" in renumbered
    assert corpus_full.raw_citation_bindings == (
        ("[1]", "paper-same"),
        ("[3]", "paper-cited-3"),
    )
    by_ref = {b.citation_ref: b for b in corpus_full.citation_mappings}
    assert by_ref["[3]"].doc_id == "paper-cited-3"
    assert (
        by_ref["[3]"].version
        == hashlib.sha256(docs[6]["full_version_bytes"]).hexdigest()
    )
    assert len(by_ref["[3]"].material_ids) == 1
    _assert_manifest_safe(corpus_full, docs)


def test_material_identity() -> None:
    """Verify dedup, version separation, hashing, DB separation, redaction."""
    answer = _freeze_answer(
        "OsSYN1 regulates drought [1]. OsSYN2 alters root [3].",
        raw_citation_map=(("[1]", "paper-same"), ("[3]", "paper-cited-3")),
    )
    full_bytes = (
        b"OsSYN1 promotes drought tolerance in rice seedlings. "
        b"Private annex: internal plot yields."
    )
    patent_bytes = b"Full patent text bytes for deterministic version hash."
    secret_body = "TOP_SECRET_UPLOAD_SLICE_TEXT_DO_NOT_COPY"
    retrieval_body = "PUBLIC_RETRIEVAL_EXCERPT_TEXT_DO_NOT_COPY"
    docs: list[dict[str, Any]] = [
        {
            "doc_id": "paper-same",
            "handle_id": "hdl-ret-same",
            "title": "OsSYN1 Drought Paper",
            "material_type": "paper",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "version": "v2025.04",
            "file_path": "/home/secret/public.pdf",
            "obs_key": "private/bucket/public.pdf",
            "storage_key": "s3://internal-bucket/public.pdf",
            "content": retrieval_body,
        },
        {
            "doc_id": "paper-same",
            "handle_id": "hdl-up-same",
            "title": "OsSYN1 Drought Paper",
            "material_type": "uploaded_document",
            "source_channel": "upload",
            "acquisition_scope": "full_text",
            "version": "v2025.04",
            "full_version_bytes": full_bytes,
            "file_path": "/home/secret/private_upload.pdf",
            "obs_key": "obs://secret-bucket/private_upload.pdf",
            "storage_key": "s3://secret-bucket/private_upload.pdf",
            "content": secret_body,
        },
        {
            "doc_id": "paper-same-title-a",
            "handle_id": "hdl-title-v1",
            "title": "Shared Title Study",
            "material_type": "preprint",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "version": "v1",
        },
        {
            "doc_id": "paper-same-title-a",
            "handle_id": "hdl-title-v2",
            "title": "Shared Title Study",
            "material_type": "preprint",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "version": "v2",
        },
        {
            "doc_id": "paper-no-ver",
            "handle_id": "hdl-nover-1",
            "title": "Unversioned Study",
            "material_type": "paper",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "content": "Excerpt one without upstream version.",
        },
        {
            "doc_id": "paper-no-ver",
            "handle_id": "hdl-nover-2",
            "title": "Unversioned Study",
            "material_type": "paper",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "content": "Excerpt two without upstream version.",
        },
        _full_bytes_doc(
            "paper-cited-3",
            patent_bytes,
            handle_id="hdl-patent-3",
            material_type="patent",
        ),
        {
            "doc_id": "db-uniprot-001",
            "handle_id": "hdl-db-1",
            "title": "UniProt Annotation Q9XXX1",
            "source_channel": "database",
            "acquisition_scope": "metadata_only",
            "version": "2025_02",
        },
    ]
    segments = {
        "hdl-ret-same": [("section:abstract#p1", retrieval_body)],
        "hdl-up-same": [("section:private#p1", secret_body)],
        "hdl-title-v1": [("section:results#p1", "v1 result")],
        "hdl-title-v2": [("section:results#p1", "v2 result")],
        "hdl-nover-1": [("section:body#p1", "unversioned excerpt 1")],
        "hdl-nover-2": [("section:body#p1", "unversioned excerpt 2")],
        "hdl-patent-3": [("claim:1", "patent claim text")],
    }
    restricted = _StubMaterialAccess(segments, allowed_channels={"retrieval"})
    assert isinstance(restricted, MaterialAccess)
    corpus_denied = freeze_corpus(answer, docs, restricted)
    count = _assert_denied_manifest(corpus_denied, restricted, patent_bytes)
    corpus_full = freeze_corpus(answer, docs, _StubMaterialAccess(segments))
    _assert_full_and_redacted(answer, corpus_full, segments, docs)
    bundle = EvidenceBundle(
        schema_version=2,
        answer_identity=answer.answer_identity,
        verification_id="ver-mat-001",
        record_kind="initial",
        parent_verification_id=None,
        scope_summary="all_key_claims",
        material_summary=corpus_to_material_summary(corpus_full),
        inventory_status="complete",
        verification_status="not_requested",
        incomplete_reason=None,
        claim_count=0,
        row_count=0,
        claim_inventory=(),
        claim_evidence=(),
    )
    assert len(bundle.material_summary) == count


def test_segments_after_eight() -> None:
    """Counter-evidence at segment 9 (and segment 20) must remain reachable."""
    answer = _freeze_answer(
        "OsSYN1 promotes elongation under drought by 20% [1].",
        raw_citation_map=(("[1]", "paper-long-12"),),
    )
    segs_12 = [
        (
            f"section:body#p{idx}",
            (
                "OsSYN1 inhibits elongation under drought by 20%."
                if idx == 9
                else f"Neutral background observation {idx}."
            ),
        )
        for idx in range(1, 13)
    ]
    segs_20 = [
        (
            f"section:appendix#p{idx}",
            (
                "Independent trial refuted OsSYN1 elongation effect."
                if idx == 20
                else f"Appendix paragraph {idx}."
            ),
        )
        for idx in range(1, 21)
    ]
    docs = [
        {
            "doc_id": "paper-long-12",
            "handle_id": "hdl-long-12",
            "title": "Long Paper 12 Segments",
            "material_type": "paper",
            "source_channel": "retrieval",
            "acquisition_scope": "full_text",
            "version": "v2025.01",
        },
        {
            "doc_id": "paper-long-20",
            "handle_id": "hdl-long-20",
            "title": "Same Round Long Paper 20 Segments",
            "material_type": "book",
            "source_channel": "retrieval",
            "acquisition_scope": "full_text",
            "version": "v2025.02",
        },
    ]
    access = _StubMaterialAccess(
        {"hdl-long-12": segs_12, "hdl-long-20": segs_20}
    )

    corpus = freeze_corpus(answer, docs, access)
    rec_12 = next(
        r for r in corpus.records if r.entry.doc_id == "paper-long-12"
    )
    assert len(rec_12.channel_handles[0].locator_ids) == 12
    assert rec_12.channel_handles[0].locator_ids[8] == "section:body#p9"

    discovered_12 = list(
        iter_authorized_segments(corpus, access, doc_id="paper-long-12")
    )
    assert len(discovered_12) == 12
    counter_9 = [s for s in discovered_12 if "inhibits" in s.text]
    assert len(counter_9) == 1
    assert counter_9[0].locator == "section:body#p9"

    discovered_20 = list(
        iter_authorized_segments(corpus, access, doc_id="paper-long-20")
    )
    assert len(discovered_20) == 20
    counter_20 = [s for s in discovered_20 if "refuted" in s.text]
    assert len(counter_20) == 1
    assert counter_20[0].locator == "section:appendix#p20"


def test_rejects_excerpt_content_hash_and_unsafe_ids() -> None:
    """Reject snippet content hashing, path doc_ids, and channel spoofing."""
    answer = _freeze_answer("Claim without refs.")
    excerpt_bytes = b"just an excerpt"
    excerpt_digest = hashlib.sha256(excerpt_bytes).hexdigest()
    access = _StubMaterialAccess({})

    with pytest.raises(ValueError, match="full_text"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "bad-excerpt",
                    "acquisition_scope": "excerpt",
                    "version": excerpt_digest,
                    "version_source": "content_hash",
                    "version_byte_length": len(excerpt_bytes),
                }
            ],
            access,
        )

    # Excerpt carrying full_version_bytes must NOT compute content_hash.
    corpus_exc = freeze_corpus(
        answer,
        [
            {
                "doc_id": "safe-excerpt",
                "acquisition_scope": "excerpt",
                "full_version_bytes": excerpt_bytes,
            }
        ],
        access,
    )
    assert corpus_exc.materials[0].version is None
    assert corpus_exc.materials[0].version_source is None
    assert corpus_exc.materials[0].version_byte_length is None

    # Excerpt explicitly flagged as excerpt cannot claim full_text.
    with pytest.raises(ValueError, match="full_text"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "bad-masquerade",
                    "acquisition_scope": "full_text",
                    "is_excerpt": True,
                }
            ],
            access,
        )

    # Unsafe storage URI / local path doc_id rejected.
    for unsafe_id in (
        "/home/alice/secret.pdf",
        "obs://bucket/private.pdf",
        "s3://bucket/private.pdf",
    ):
        with pytest.raises(ValueError, match="doc_id"):
            freeze_corpus(answer, [{"doc_id": unsafe_id}], access)

    # Unsafe handle_id is replaced with opaque handle rather than leaked.
    corpus_hdl = freeze_corpus(
        answer,
        [
            {
                "doc_id": "doi:10.1038/s41586-024-00001",
                "handle_id": "/home/alice/secret.pdf",
                "version": "v1",
            }
        ],
        access,
    )
    handle = corpus_hdl.records[0].channel_handles[0]
    assert handle.handle_id.startswith("hdl-")
    assert "/home/" not in handle.handle_id

    # Cross-channel spoofing from a buggy MaterialAccess raises.
    spoof_docs = [
        {
            "doc_id": "doc-spoof",
            "handle_id": "hdl-ret",
            "source_channel": "retrieval",
            "acquisition_scope": "excerpt",
            "version": "v1",
        }
    ]
    clean_access = _StubMaterialAccess(
        {"hdl-ret": [("section:body#p1", "ok")]}
    )
    corpus_spoof = freeze_corpus(answer, spoof_docs, clean_access)
    spoofing_access = _StubMaterialAccess(
        {"hdl-ret": [("section:private#p1", "leaked")]},
        spoof_channel="upload",
    )
    with pytest.raises(PermissionError, match="channel"):
        list(iter_authorized_segments(corpus_spoof, spoofing_access))


def test_classification_conflicts_and_pre_renumber_fallback() -> None:
    """Validate classification errors, supplement channel, and fallback map."""
    answer = _freeze_answer("Alpha finding [2].")
    docs = [
        {
            "doc_id": "doc-one",
            "handle_id": "hdl-1",
            "source_channel": "supplement",
            "material_type": "preprint",
            "acquisition_scope": "excerpt",
            "version": "v1",
        },
        {
            "doc_id": "doc-two",
            "handle_id": "hdl-2",
            "source_channel": "retrieval",
            "material_type": "paper",
            "acquisition_scope": "metadata_only",
            "version": "v1",
        },
    ]
    access = _StubMaterialAccess({})
    corpus = freeze_corpus(answer, docs, access)
    assert corpus.raw_citation_bindings == (("[2]", "doc-two"),)
    assert corpus.materials[0].source_channels == ("supplement",)
    assert corpus.materials[0].material_type == "preprint"

    # Conflicting material_type on same (doc_id, version): db vs paper.
    with pytest.raises(ValueError, match="material_type"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "doc-conflict",
                    "material_type": "paper",
                    "version": "v1",
                },
                {
                    "doc_id": "doc-conflict",
                    "material_type": "database_annotation",
                    "version": "v1",
                },
            ],
            access,
        )

    # Duplicate handle_id across distinct materials is rejected.
    with pytest.raises(ValueError, match="handle_id"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "doc-a",
                    "handle_id": "shared-hdl",
                    "version": "v1",
                },
                {
                    "doc_id": "doc-b",
                    "handle_id": "shared-hdl",
                    "version": "v1",
                },
            ],
            access,
        )

    # Manual Corpus(materials=...) round-trips through summary serializer.
    manual = Corpus(materials=(corpus.materials[0],))
    assert corpus_to_material_summary(manual) == (corpus.materials[0],)


def test_version_and_channel_edge_guards() -> None:
    """Cover content_hash validation, scope downgrades, and merge guards."""
    answer = _freeze_answer("Beta claim.")
    access = _StubMaterialAccess({})
    full_bytes = b"Verified full manuscript bytes."
    digest = hashlib.sha256(full_bytes).hexdigest()

    # Valid explicit content_hash verified against full_version_bytes.
    c_hash = freeze_corpus(
        answer,
        [
            {
                "doc_id": 1,
                "source_channels": ["retrieval"],
                "acquisition_scope": "full_text",
                "version": digest,
                "version_source": "content_hash",
                "version_byte_length": len(full_bytes),
                "full_version_bytes": full_bytes,
            }
        ],
        access,
    )
    assert c_hash.materials[0].doc_id == "doc-1"
    assert c_hash.materials[0].version == digest
    assert c_hash.materials[0].version_byte_length == len(full_bytes)

    # Mismatched content_hash, invalid upstream length, and missing version.
    for bad_doc in (
        {"doc_id": "d1", "material_type": "unknown_kind"},
        {"doc_id": "d1", "source_channels": ["retrieval", "upload"]},
        {
            "doc_id": "d1",
            "acquisition_scope": "full_text",
            "is_full_version": False,
        },
        {"doc_id": "d1", "version_source": "upstream"},
        {"doc_id": "d1", "version_byte_length": 12},
        {"doc_id": "d1", "version": "v1", "version_byte_length": 12},
        {
            "doc_id": "d1",
            "acquisition_scope": "full_text",
            "version": digest,
            "version_source": "content_hash",
            "version_byte_length": len(full_bytes),
            "full_version_bytes": b"tampered",
        },
        {
            "doc_id": "d1",
            "acquisition_scope": "full_text",
            "version": "not-sha256",
            "version_source": "content_hash",
            "version_byte_length": 5,
        },
    ):
        with pytest.raises(ValueError):
            freeze_corpus(answer, [bad_doc], access)

    # Snippet-only dict cannot masquerade as full_text.
    c_snip = freeze_corpus(
        answer,
        [
            {
                "doc_id": "d-snip",
                "acquisition_scope": "full_text",
                "snippet": "s",
            }
        ],
        access,
    )
    assert c_snip.materials[0].acquisition_scope == "excerpt"

    # Inferred scopes, uploaded/db default channels, and restriction flags.
    c_inf = freeze_corpus(
        answer,
        [
            {"doc_id": "d-up", "material_type": "uploaded_document"},
            {"doc_id": "d-db", "material_type": "database_annotation"},
            {
                "doc_id": "d-full",
                "is_full_version": True,
                "content_bytes": full_bytes,
            },
            {
                "doc_id": "d-priv",
                "source_channel": "retrieval",
                "visibility": "private",
                "segments": [{"locator": "s1", "text": "x"}],
            },
        ],
        access,
    )
    by_id = {r.entry.doc_id: r for r in c_inf.records}
    assert by_id["d-up"].entry.source_channels == ("upload",)
    assert by_id["d-db"].entry.source_channels == ("database",)
    assert by_id["d-full"].entry.acquisition_scope == "full_text"
    assert by_id["d-priv"].channel_handles[0].restricted is True
    assert by_id["d-priv"].entry.acquisition_scope == "excerpt"

    # Duplicate same-channel handle preserves stricter restriction flag.
    c_dup = freeze_corpus(
        answer,
        [
            {
                "doc_id": "d-dup",
                "handle_id": "h-dup",
                "version": "v1",
                "restricted": True,
            },
            {
                "doc_id": "d-dup",
                "handle_id": "h-dup",
                "version": "v1",
                "restricted": False,
            },
        ],
        access,
    )
    assert c_dup.records[0].channel_handles[0].restricted is True
    assert not list(
        iter_authorized_segments(
            c_dup, access, doc_id="d-dup", channel="upload"
        )
    )
    with pytest.raises(ValueError, match="content_hash"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "d-c",
                    "acquisition_scope": "full_text",
                    "version": "v1",
                    "full_version_bytes": b"aaa",
                },
                {
                    "doc_id": "d-c",
                    "acquisition_scope": "full_text",
                    "version": "v1",
                    "full_version_bytes": b"bbb",
                },
            ],
            access,
        )


def test_post_hash_recheck_and_unauthorized_content_hash() -> None:
    """Re-check access after hash derivation and withhold denied hashes."""

    class _VersionScopedAccess:
        """Allow only tentative version=None probe; deny hashed version."""

        def __init__(self, expected_digest: str) -> None:
            self.expected_digest = expected_digest
            self.checks: list[tuple[str, str | None]] = []
            self.reads: list[tuple[str, str | None]] = []

        def can_access(self, handle: ChannelMaterialHandle) -> bool:
            """Grant unversioned probe only; deny computed SHA-256 version."""
            self.checks.append((handle.handle_id, handle.version))
            return handle.version != self.expected_digest

        def iter_segments(
            self, handle: ChannelMaterialHandle
        ) -> Iterable[MaterialSegment]:
            """Fail loudly if segments are ever read for a denied handle."""
            self.reads.append((handle.handle_id, handle.version))
            raise AssertionError("iter_segments called after post-hash denial")

    raw_bytes = b"Private full text bytes requiring post-hash check."
    digest = hashlib.sha256(raw_bytes).hexdigest()
    answer = _freeze_answer("Delta claim.")

    # Unversioned full_version_bytes without explicit handle_id.
    adapter_auto = _VersionScopedAccess(digest)
    corpus_auto = freeze_corpus(
        answer,
        [
            {
                "doc_id": "doc-post-hash",
                "acquisition_scope": "full_text",
                "full_version_bytes": raw_bytes,
            }
        ],
        adapter_auto,
    )
    assert len(adapter_auto.checks) == 2
    assert adapter_auto.checks[0][1] is None
    assert adapter_auto.checks[1][1] == digest
    assert adapter_auto.checks[0][0] != adapter_auto.checks[1][0]
    assert not adapter_auto.reads
    rec_auto = corpus_auto.records[0]
    assert rec_auto.entry.acquisition_scope == "metadata_only"
    assert rec_auto.entry.version is None
    assert rec_auto.entry.version_source is None
    assert rec_auto.entry.version_byte_length is None
    assert rec_auto.content_hash is None
    assert rec_auto.channel_handles[0].version is None
    assert rec_auto.channel_handles[0].content_hash is None
    assert rec_auto.channel_handles[0].version_byte_length is None
    assert rec_auto.channel_handles[0].handle_id == adapter_auto.checks[0][0]

    # Unauthorized explicit content_hash withholds hash and byte length.
    denied = _StubMaterialAccess({}, allowed_channels=set())
    corpus_unauth = freeze_corpus(
        answer,
        [
            {
                "doc_id": "doc-unauth-hash",
                "source_channel": "upload",
                "acquisition_scope": "full_text",
                "version": digest,
                "version_source": "content_hash",
                "version_byte_length": len(raw_bytes),
            }
        ],
        denied,
    )
    unauth_rec = corpus_unauth.records[0]
    assert unauth_rec.entry.acquisition_scope == "metadata_only"
    assert unauth_rec.entry.version is None
    assert unauth_rec.entry.version_source is None
    assert unauth_rec.entry.version_byte_length is None
    assert unauth_rec.content_hash is None
    assert unauth_rec.channel_handles[0].version is None
    assert unauth_rec.channel_handles[0].content_hash is None

    # Authorized streaming content_hash without raw bytes still succeeds.
    allowed = _StubMaterialAccess({})
    corpus_stream = freeze_corpus(
        answer,
        [
            {
                "doc_id": "doc-stream-hash",
                "acquisition_scope": "full_text",
                "version": digest,
                "version_source": "content_hash",
                "version_byte_length": len(raw_bytes),
            }
        ],
        allowed,
    )
    stream_entry = corpus_stream.materials[0]
    assert stream_entry.acquisition_scope == "full_text"
    assert stream_entry.version == digest
    assert stream_entry.version_source == "content_hash"
    assert stream_entry.version_byte_length == len(raw_bytes)


def test_merge_policy_boundary_and_path_sanitization() -> None:
    """Reject scope conflicts, unauthorized promotion, and unsafe refs."""
    answer = _freeze_answer("Epsilon claim.")
    access = _StubMaterialAccess({})

    # Conflicting permission_scope on the same duplicate handle_id rejected.
    with pytest.raises(ValueError, match="permission_scope"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "doc-perm",
                    "handle_id": "hdl-perm",
                    "version": "v1",
                    "permission_scope": "team_a",
                },
                {
                    "doc_id": "doc-perm",
                    "handle_id": "hdl-perm",
                    "version": "v1",
                    "permission_scope": "team_b",
                },
            ],
            access,
        )

    # Unauthorized full_text duplicate must not promote handle scope.
    class _ExcerptOnlyAccess:
        """Allow excerpt reads while denying full_text probes."""

        def can_access(self, handle: ChannelMaterialHandle) -> bool:
            """Permit excerpt acquisition only."""
            return handle.acquisition_scope != "full_text"

        def iter_segments(
            self, handle: ChannelMaterialHandle
        ) -> Iterable[MaterialSegment]:
            """Yield one excerpt segment for authorized handles."""
            yield MaterialSegment(
                doc_id=handle.doc_id,
                version=handle.version,
                channel=handle.channel,
                handle_id=handle.handle_id,
                locator="section:body#p1",
                text="ok",
            )

    merged_promo = freeze_corpus(
        answer,
        [
            {
                "doc_id": "doc-promo",
                "handle_id": "hdl-promo",
                "version": "v1",
                "acquisition_scope": "excerpt",
                "permission_scope": "team_a",
            },
            {
                "doc_id": "doc-promo",
                "handle_id": "hdl-promo",
                "version": "v1",
                "acquisition_scope": "full_text",
                "permission_scope": "team_a",
            },
        ],
        _ExcerptOnlyAccess(),
    )
    assert merged_promo.materials[0].acquisition_scope == "excerpt"
    assert (
        merged_promo.records[0].channel_handles[0].acquisition_scope
        == "excerpt"
    )

    # Unknown full-version boundary cannot be classified as full_text.
    with pytest.raises(ValueError, match="full_text"):
        freeze_corpus(
            answer,
            [
                {
                    "doc_id": "doc-boundary",
                    "acquisition_scope": "full_text",
                    "full_version_boundary_known": False,
                }
            ],
            access,
        )

    # Embedded URIs, drive slashes, file:/, and control chars rejected.
    bad_refs = (
        "prefix obs://bucket/key",
        "prefix s3://bucket/key",
        "C:/Users/alice/paper.pdf",
        r"C:\Users\alice\paper.pdf",
        "file:/etc/passwd",
        "doc-1\nforged",
        "doc-1\rforged",
        "doc-1\tbad",
    )
    for bad_ref in bad_refs:
        with pytest.raises(ValueError, match="doc_id"):
            freeze_corpus(answer, [{"doc_id": bad_ref}], access)
        bad_answer = _freeze_answer(
            "Claim [1].", raw_citation_map=(("[1]", bad_ref),)
        )
        with pytest.raises(ValueError, match="doc_id"):
            freeze_corpus(bad_answer, [], access)
        bad_loc_access = _StubMaterialAccess({"hdl-loc": [(bad_ref, "x")]})
        with pytest.raises(ValueError, match="locator"):
            freeze_corpus(
                answer,
                [
                    {
                        "doc_id": "doc-safe",
                        "handle_id": "hdl-loc",
                        "version": "v1",
                    }
                ],
                bad_loc_access,
            )
