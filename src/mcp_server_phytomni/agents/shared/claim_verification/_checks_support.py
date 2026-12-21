# Copyright (c) Biotechnology Research Institute,
# Chinese Academy of Agricultural Sciences. 2024-2026. All rights reserved.
# Author: xieshang (xieshang0608@gmail.com)
#         guxiaofeng (guxiaofeng@caas.cn)
"""Pure screening, D07 ordering, default judging, and verdict validation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from ....contracts.claim_evidence import (
    MAX_SNIPPET_CODE_POINTS,
    ClaimInventoryItem,
)
from ._check_types import (
    CheckExecutionOptions,
    PassageContext,
    VerificationTaskInput,
    VerificationVerdict,
    VerifierRelation,
)
from ._inventory_semantics import numeric_tokens, polarity_direction_hedge
from .materials import MaterialAccess
from .types import ChannelMaterialHandle, MaterialSegment

_CONTROL_CHAR_RE: Final[re.Pattern[str]] = re.compile(r"[\x00-\x1f\x7f]")
_ROOT_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^[/\\]")
_PATH_SCHEME_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:[A-Za-z]:[\\/]|(?:obs|s3|gs|az|hdfs|https?|ftp)://|file:/+)",
    re.IGNORECASE,
)
_TRAVERSAL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|[/\\])\.\.(?:$|[/\\])"
)
_MAX_LOCATOR_LEN: Final[int] = 512

_VALID_VERIFIER_RELATIONS: Final[frozenset[str]] = frozenset(
    {"supports", "contradicts", "related_only", "none"}
)
_RELATION_PRECEDENCE: Final[dict[VerifierRelation, int]] = {
    "contradicts": 3,
    "related_only": 2,
    "supports": 1,
    "none": 0,
}
_CONCLUSION_SECTIONS: Final[frozenset[str]] = frozenset(
    {"conclusion", "conclusions", "summary", "abstract"}
)
_CONCLUSION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in\s+conclusion|therefore|thus|overall|recommend\w*"
    r"|conclud\w*|key\s+finding)\b"
    r"|(?:结论|因此|综上|建议|推荐|总体)",
    re.IGNORECASE,
)
_QUANT_CAUSAL_RE: Final[re.Pattern[str]] = re.compile(
    r"\bp\s*[<>≤≥=]\s*\d+(?:\.\d+)?(?![A-Za-z])"
    r"|\d+(?:\.\d+)?\s*(?:%|°c|℃|-fold|fold)"
    r"|\b(?:compared\s+(?:with|to)|higher|lower|significant\w*"
    r"|caus\w*|leads?\s+to|results?\s+in|driv\w*|requir\w*\s+for"
    r"|promot\w*|inhibit\w*|repress\w*|suppress\w*|regulat\w*"
    r"|enhanc\w*|increas\w*|decreas\w*|reduc\w*|activat\w*)\b"
    r"|(?:显著|高于|低于|提高|降低|增加|减少|促进|抑制|调控|导致|增强)",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(
    r"(?<=[.!?。！？；;\n])\s*"
)
_TOKEN_RE: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9_%°℃.-]*|[\u4e00-\u9fff]+"
)
_EN_STOP: Final[frozenset[str]] = (
    frozenset({"a", "an", "the", "is", "are", "was", "were", "be", "been"})
    | frozenset({"being", "in", "on", "at", "of", "to", "for", "with", "by"})
    | frozenset({"from", "as", "and", "or", "but", "however", "although"})
    | frozenset({"whereas", "that", "this", "these", "those", "it", "its"})
    | frozenset({"under", "into", "than", "not", "no", "nor", "neither"})
    | frozenset({"never", "do", "does", "did", "can", "cannot", "may"})
    | frozenset({"might", "could", "would", "should", "will", "very", "also"})
    | frozenset({"only", "such", "condition", "conditions", "compared"})
    | frozenset({"trial", "trials", "study", "studies", "report", "reports"})
    | frozenset({"effect", "effects", "showed", "shows", "observed", "found"})
)
_CN_STOP: Final[frozenset[str]] = frozenset(
    "的了是在和与及为对将把被而并也但不未无非中于到等"
)
_NEG_CUE_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:not|no|never|neither|nor|cannot|can't|don't|doesn't|didn't"
    r"|isn't|aren't|wasn't|weren't|won't|without|fails?\s+to|failed\s+to"
    r"|refut\w*|contradict\w*|contrary|false|no\s+significant|no\s+effect"
    r"|not\s+observed|ineffective|absent)\b"
    r"|(?:并非|并不|没有|不能|无法|尚未|难以|未能|未发现|未观察到"
    r"|没有显著|相反|反驳|无效|不|未|无)",
    re.IGNORECASE,
)
_CONTRAST_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:however|contrary|whereas|in\s+contrast|conversely|nevertheless"
    r"|nonetheless|yet)\b|(?:然而|但是|相反|不过|反而)",
    re.IGNORECASE,
)
_RESTRICTION_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:only\s+(?:in|at|under|when|after|for|during)|solely\s+(?:in|at"
    r"|under)|limited\s+to|restricted\s+to|except\s+(?:in|at|under|when"
    r"|that))\b|(?:仅在|仅于|只在|只于|限于|仅限|除外)",
    re.IGNORECASE,
)
_HEDGE_WORDS_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:may|might|could|possibly|likely|potentially|probably"
    r"|suggests?|appears?\s+to|related\s+to|associated\s+with)\b"
    r"|(?:可能|或许|似乎|提示|倾向于|相关)",
    re.IGNORECASE,
)


class SegmentIntegrityError(RuntimeError):
    """Raised when yielded segment metadata violates handle isolation."""


@dataclass(frozen=True, slots=True)
class ValidatedVerdictData:
    """Validated verdict payload projected after server-side checks."""

    doc_id: str
    version: str | None
    locator: str
    relation: VerifierRelation
    snippet: str | None
    doc_title: str | None
    comparable: bool


@dataclass(frozen=True, slots=True)
class _ClauseScore:
    start: int
    end: int
    text: str
    overlap: int


@dataclass(frozen=True, slots=True)
class _ClaimProfile:
    text: str
    tokens: frozenset[str]
    entities: frozenset[str]
    numbers: frozenset[str]
    negated: bool
    directions: frozenset[str]
    hedged: bool


def _is_unsafe_locator_text(locator: str) -> bool:
    bad_shape = (
        locator.strip() != locator
        or len(locator) > _MAX_LOCATOR_LEN
        or bool(_CONTROL_CHAR_RE.search(locator))
    )
    bad_path = bool(
        _ROOT_PATH_RE.search(locator)
        or _PATH_SCHEME_RE.search(locator)
        or _TRAVERSAL_RE.search(locator)
    )
    return bad_shape or bad_path


def _validate_locator(locator: object) -> str:
    if (
        not isinstance(locator, str)
        or not locator
        or _is_unsafe_locator_text(locator)
    ):
        raise SegmentIntegrityError("invalid_locator")
    return locator


def read_handle_segments(
    handle: ChannelMaterialHandle,
    access: MaterialAccess,
) -> tuple[MaterialSegment, ...]:
    """Read and isolate-check all authorized segments without a count cap.

    Raises ``SegmentIntegrityError`` (never ``PermissionError``) on spoofed
    metadata so integrity failures cannot qualify as D32 access denials.
    """
    segments: list[MaterialSegment] = []
    expected = (
        handle.channel,
        handle.handle_id,
        handle.doc_id,
        handle.version,
    )
    for segment in access.iter_segments(handle):
        actual = (
            segment.channel,
            segment.handle_id,
            segment.doc_id,
            segment.version,
        )
        if actual != expected:
            raise SegmentIntegrityError("handle_isolation_violation")
        _validate_locator(segment.locator)
        segments.append(segment)
    return tuple(segments)


def _claim_priority_tier(claim: ClaimInventoryItem) -> int:
    if any(
        occ.section_id in _CONCLUSION_SECTIONS for occ in claim.occurrences
    ) or _CONCLUSION_RE.search(claim.text):
        return 0
    if _QUANT_CAUSAL_RE.search(claim.text) or numeric_tokens(claim.text):
        return 1
    return 2


def order_claims_by_priority(
    claims: Sequence[ClaimInventoryItem],
) -> tuple[ClaimInventoryItem, ...]:
    """Sort claims per D07 for execution order without dropping any item."""
    indexed = list(enumerate(claims))
    indexed.sort(key=lambda pair: (_claim_priority_tier(pair[1]), pair[0]))
    return tuple(item for _, item in indexed)


def _stem_token(token: str) -> str:
    lowered = token.casefold().rstrip(".")
    if len(lowered) < 5 or not lowered.isalpha() or not lowered.isascii():
        return lowered
    if lowered.endswith(("sses", "shes", "ches", "xes", "zes")):
        lowered = lowered[:-2]
    elif lowered.endswith("ies"):
        lowered = lowered[:-3] + "y"
    elif lowered.endswith("s") and not lowered.endswith("ss"):
        lowered = lowered[:-1]
    if lowered.endswith("ing") and len(lowered) >= 6:
        lowered = lowered[:-3]
    elif lowered.endswith("ed"):
        lowered = lowered[:-2]
    if lowered.endswith("e") and len(lowered) >= 6:
        lowered = lowered[:-1]
    return lowered


def _cjk_tokens(chunk: str) -> list[str]:
    filtered = "".join(ch for ch in chunk if ch not in _CN_STOP)
    if not filtered:
        return []
    if len(filtered) == 1:
        return [filtered]
    return [filtered[slice(i, i + 2)] for i in range(len(filtered) - 1)]


def content_tokens(text: str) -> frozenset[str]:
    """Extract normalized English stems, identifiers, numbers, and CJK."""
    tokens: set[str] = set()
    for raw in _TOKEN_RE.findall(text):
        if "\u4e00" <= raw[0] <= "\u9fff":
            tokens.update(_cjk_tokens(raw))
            continue
        norm = raw.casefold().rstrip(".")
        if norm in _EN_STOP or (len(norm) < 2 and not norm.isdigit()):
            continue
        tokens.add(_stem_token(norm))
    return frozenset(tokens)


def _is_entity_token(token: str) -> bool:
    return any(ch.isdigit() for ch in token) and len(token) >= 2


def screen_passages_for_claim(
    claim_text: str,
    qualifiers: tuple[str, ...],
    passages: Sequence[PassageContext],
) -> tuple[PassageContext, ...]:
    """Screen all passages in full for supporting and contradicting cues."""
    combined = (
        " ; ".join((claim_text, *qualifiers)) if qualifiers else claim_text
    )
    c_tokens = content_tokens(combined)
    if not c_tokens:
        return ()
    c_entities = {tok for tok in c_tokens if _is_entity_token(tok)}
    min_overlap = 1 if len(c_tokens) <= 2 else 2
    matched: list[PassageContext] = []
    for passage in passages:
        shared = c_tokens & content_tokens(passage.text)
        if len(shared) >= min_overlap or (shared & c_entities):
            matched.append(passage)
    return tuple(matched)


def slice_output_snippet(
    passage_text: str,
    *,
    anchor_start: int = 0,
    anchor_end: int | None = None,
) -> str | None:
    """Return a verbatim slice of ``passage_text`` up to 280 code points."""
    if not passage_text.strip():
        return None
    length = len(passage_text)
    if length <= MAX_SNIPPET_CODE_POINTS:
        cleaned = passage_text.strip()
        return cleaned if cleaned else None
    a_start = max(0, min(anchor_start, length - 1))
    a_end = (
        length
        if anchor_end is None
        else max(a_start + 1, min(anchor_end, length))
    )
    span_len = a_end - a_start
    pad = max(0, (MAX_SNIPPET_CODE_POINTS - span_len) // 2)
    win_start = max(0, a_start - pad)
    win_end = min(length, win_start + MAX_SNIPPET_CODE_POINTS)
    win_start = max(0, win_end - MAX_SNIPPET_CODE_POINTS)
    snippet = passage_text[win_start:win_end].strip()
    return snippet if snippet else None


def _split_clause_spans(text: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    cursor = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        raw = text[slice(cursor, match.start())]
        if raw.strip():
            spans.append((cursor, match.start(), raw))
        cursor = match.end()
    if cursor < len(text) and text[cursor:].strip():
        spans.append((cursor, len(text), text[cursor:]))
    return spans or [(0, len(text), text)]


def _has_negation(text: str) -> bool:
    neg, _, _ = polarity_direction_hedge(text)
    return bool(neg or _NEG_CUE_RE.search(text))


def _restriction_mismatches(claim_text: str, clause_text: str) -> bool:
    match = _RESTRICTION_RE.search(clause_text)
    if match is None:
        return False
    tail_tokens = content_tokens(
        clause_text[slice(match.start(), match.end() + 24)]
    )
    return bool(
        tail_tokens and not tail_tokens.issubset(content_tokens(claim_text))
    )


def _build_claim_profile(task: VerificationTaskInput) -> _ClaimProfile:
    combined = (
        " ; ".join((task.claim_text, *task.qualifiers))
        if task.qualifiers
        else task.claim_text
    )
    tokens = content_tokens(combined)
    _, dirs, hedge = polarity_direction_hedge(task.claim_text)
    return _ClaimProfile(
        text=task.claim_text,
        tokens=tokens,
        entities=frozenset(t for t in tokens if _is_entity_token(t)),
        numbers=numeric_tokens(combined),
        negated=_has_negation(task.claim_text),
        directions=dirs,
        hedged=bool(hedge),
    )


def _clause_relation(
    profile: _ClaimProfile, clause: _ClauseScore
) -> VerifierRelation:
    _, p_dirs, p_hedge = polarity_direction_hedge(clause.text)
    p_nums = numeric_tokens(clause.text)
    contradicts = (
        profile.negated != _has_negation(clause.text)
        or bool(
            profile.directions
            and p_dirs
            and profile.directions.isdisjoint(p_dirs)
            and not profile.negated
        )
        or bool(
            profile.numbers and p_nums and not profile.numbers.issubset(p_nums)
        )
    )
    if contradicts:
        return "contradicts"
    if _restriction_mismatches(profile.text, clause.text) or (
        not profile.hedged and (p_hedge or _HEDGE_WORDS_RE.search(clause.text))
    ):
        return "related_only"
    total = len(profile.tokens)
    min_support = total if total <= 2 else max(2, (total + 1) // 2)
    return "supports" if clause.overlap >= min_support else "related_only"


def _next_segment_contradicts(
    profile: _ClaimProfile, next_text: str | None
) -> bool:
    if not next_text or not _CONTRAST_RE.search(next_text):
        return False
    shared = profile.tokens & content_tokens(next_text)
    if not (shared & profile.entities or len(shared) >= 2):
        return False
    return profile.negated != _has_negation(next_text)


def default_judge_passage(
    task: VerificationTaskInput,
    passage: PassageContext,
) -> VerificationVerdict:
    """Judge one passage using its full text and adjacent context."""
    profile = _build_claim_profile(task)
    min_overlap = 1 if len(profile.tokens) <= 2 else 2
    scored = [
        _ClauseScore(start, end, raw, len(shared))
        for start, end, raw in _split_clause_spans(passage.text)
        if len(shared := profile.tokens & content_tokens(raw)) >= min_overlap
        or (shared & profile.entities)
    ]
    if not scored:
        return VerificationVerdict(
            task.task_id,
            passage.doc_id,
            passage.version,
            passage.locator,
            "none",
        )
    outcomes: list[tuple[VerifierRelation, _ClauseScore]] = [
        (_clause_relation(profile, clause), clause) for clause in scored
    ]
    best_rel, best_clause = max(
        outcomes,
        key=lambda pair: (_RELATION_PRECEDENCE[pair[0]], pair[1].overlap),
    )
    if best_rel == "supports" and _next_segment_contradicts(
        profile, passage.next_text
    ):
        best_rel = "contradicts"
    snippet = slice_output_snippet(
        passage.text,
        anchor_start=best_clause.start,
        anchor_end=best_clause.end,
    )
    return VerificationVerdict(
        task.task_id,
        passage.doc_id,
        passage.version,
        passage.locator,
        best_rel,
        snippet if best_rel != "none" else None,
    )


async def default_verify_batch(
    tasks: Sequence[VerificationTaskInput],
) -> Sequence[VerificationVerdict]:
    """Offline deterministic verifier judging full passage contexts."""
    return [
        default_judge_passage(task, passage)
        for task in tasks
        for passage in task.passages
    ]


def _sanitize_snippet(
    raw_snippet: str | None,
    passage: PassageContext,
    options: CheckExecutionOptions,
) -> tuple[str | None, str | None]:
    if raw_snippet is None:
        return None, None
    invalid = (
        not isinstance(raw_snippet, str)
        or "\x00" in raw_snippet
        or not raw_snippet.strip()
    )
    if invalid:
        return None, "invalid_snippet"
    if raw_snippet not in passage.text:
        return None, "forged_snippet"
    if passage.restricted and options.redact_restricted_snippets:
        return None, None
    bounded = raw_snippet[:MAX_SNIPPET_CODE_POINTS].rstrip()
    return (bounded, None) if bounded.strip() else (None, "invalid_snippet")


def _sanitize_doc_title(
    raw_title: str | None,
    passage: PassageContext,
    options: CheckExecutionOptions,
) -> tuple[str | None, str | None]:
    if (
        passage.restricted and options.redact_restricted_snippets
    ) or raw_title is None:
        return None, None
    bad = (
        not isinstance(raw_title, str)
        or not raw_title.strip()
        or bool(_CONTROL_CHAR_RE.search(raw_title))
    )
    return (None, "invalid_doc_title") if bad else (raw_title.strip(), None)


def _missing_passage_error(
    verdict: VerificationVerdict, task: VerificationTaskInput
) -> str:
    if verdict.doc_id != task.doc_id:
        return "unknown_doc_id"
    if verdict.version != task.version:
        return "version_mismatch"
    return "unknown_locator"


def _check_verdict_header(
    verdict: object,
    task: VerificationTaskInput,
    passage_index: Mapping[tuple[str, str | None, str], PassageContext],
) -> tuple[PassageContext | None, str | None]:
    if not isinstance(verdict, VerificationVerdict):
        return None, "invalid_verdict_type"
    if verdict.relation not in _VALID_VERIFIER_RELATIONS:
        return None, "invalid_relation"
    if verdict.verification_origin != "auto_suggested":
        return None, "invalid_verification_origin"
    passage = passage_index.get(
        (verdict.doc_id, verdict.version, verdict.locator)
    )
    if passage is not None:
        return passage, None
    return None, _missing_passage_error(verdict, task)


def validate_verdict_against_task(
    verdict: object,
    task: VerificationTaskInput,
    passage_index: Mapping[tuple[str, str | None, str], PassageContext],
    options: CheckExecutionOptions,
) -> tuple[ValidatedVerdictData | None, str | None]:
    """Validate one verifier verdict strictly against authorized inputs."""
    passage, header_err = _check_verdict_header(verdict, task, passage_index)
    if passage is None:
        return None, header_err
    assert isinstance(verdict, VerificationVerdict)
    if verdict.relation == "none" and verdict.snippet is not None:
        return None, "unexpected_snippet"
    snippet, snip_err = _sanitize_snippet(verdict.snippet, passage, options)
    doc_title, title_err = _sanitize_doc_title(
        verdict.doc_title, passage, options
    )
    err = (
        snip_err
        or title_err
        or (
            "invalid_comparable"
            if not isinstance(verdict.comparable, bool)
            else None
        )
    )
    if err is not None:
        return None, err
    return (
        ValidatedVerdictData(
            doc_id=passage.doc_id,
            version=passage.version,
            locator=passage.locator,
            relation=verdict.relation,
            snippet=snippet,
            doc_title=doc_title,
            comparable=verdict.comparable,
        ),
        None,
    )
